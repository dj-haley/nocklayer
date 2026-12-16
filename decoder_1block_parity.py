from __future__ import annotations

import argparse
import hashlib
import math
import time
from typing import Any
import numpy as np

from emit_q16_add_spv import SpirvQ16AddEmitter
from emit_q16_gelu_spv import SpirvQ16GeluEmitter
from emit_q16_matmul_spv import SpirvQ16MatmulEmitter
from emit_q16_mul_spv import SpirvQ16MulEmitter
from emit_q16_rmsnorm_spv import DEFAULT_EPS_Q32, SpirvQ16RmsNormEmitter
from emit_q16_rope_spv import SpirvQ16RopeEmitter, build_rope_tables_q24
from emit_q16_silu_spv import SpirvQ16SiluEmitter
from emit_q16_softmax_spv import SpirvQ16SoftmaxEmitter
from nock_add_jet import JET_TAG_ADD, make_add_jet
from nock_gelu_jet import JET_TAG_GELU, make_gelu_jet
from nock_matmul_jet import (
    JET_TAG_MATMUL,
    NockArena,
    NockEvaluator,
    _pack_i32_array,
    _unpack_i32_atom,
    make_matmul_jet,
)
from nock_mul_jet import JET_TAG_MUL, make_mul_jet
from nock_rmsnorm_jet import JET_TAG_RMSNORM, make_rmsnorm_jet
from nock_rope_jet import JET_TAG_ROPE, make_rope_jet
from nock_silu_jet import JET_TAG_SILU, make_silu_jet
from nock_softmax_jet import JET_TAG_SOFTMAX, make_softmax_jet
from vk_matmul_runner import enumerate_gpus

Q_SHIFT = 16
Q_ONE = 1 << Q_SHIFT  # 65536
Q16_MIN_INT = -0x80000000
Q16_MAX_INT = 0x7FFFFFFF
Q16_MIN_F64 = Q16_MIN_INT / float(Q_ONE)
Q16_MAX_F64 = Q16_MAX_INT / float(Q_ONE)
NEAR_SAT_THRESH = int(0.9 * 0x80000000)
# Causal mask value (-64.0 in Q16.16): well beyond softmax's -32.0 cutoff so exp(-64) == 0
CAUSAL_MASK_VAL_Q16 = -64 * Q_ONE
CAUSAL_MASK_VAL_F64 = -64.0


def quantize_q16(arr: np.ndarray) -> np.ndarray:
    scaled = np.round(np.asarray(arr, dtype=np.float64) * Q_ONE)
    return np.clip(scaled, Q16_MIN_INT, Q16_MAX_INT).astype(np.int64).astype("<i4")


def dequantize_q16(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype="<i4").astype(np.float64) / float(Q_ONE)


def _tensor_hash(arr: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(arr, dtype="<i4").tobytes()).hexdigest()


# =============================================================================
# Nock jet dispatch wrappers (using exact per-op noun layouts)
# =============================================================================


def _eval_jet(arena: NockArena, ev: NockEvaluator, tag: int, arg_noun_ref: int) -> int:
    formula_ref = arena.from_py([11, [tag, [0, 1]], [1, 0]])
    return ev.tar(arg_noun_ref, formula_ref)


def nock_matmul(
    arena: NockArena,
    ev: NockEvaluator,
    a: np.ndarray,
    b: np.ndarray | None = None,
    *,
    b_ref: int | None = None,
    b_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    a_i32 = np.asarray(a, dtype="<i4")
    m, k = a_i32.shape
    if b_ref is not None and b_shape is not None:
        k2, n = int(b_shape[0]), int(b_shape[1])
        b_atom_ref = b_ref
    else:
        if b is None:
            raise ValueError("Either b or both b_ref and b_shape must be provided")
        b_i32 = np.asarray(b, dtype="<i4")
        k2, n = b_i32.shape
        b_atom_ref = _pack_i32_array(arena, b_i32) if b_ref is None else b_ref
    if k != k2:
        raise ValueError(f"Inner dimensions mismatch: ({m}, {k}) vs ({k2}, {n})")
    arg_ref = arena.cell(
        arena.atom_from_int(m),
        arena.cell(
            arena.atom_from_int(k),
            arena.cell(
                arena.atom_from_int(n),
                arena.cell(_pack_i32_array(arena, a_i32), b_atom_ref),
            ),
        ),
    )
    out_ref = _eval_jet(arena, ev, JET_TAG_MATMUL, arg_ref)
    return _unpack_i32_atom(arena, out_ref, m * n).reshape((m, n))


def nock_rmsnorm(
    arena: NockArena,
    ev: NockEvaluator,
    x: np.ndarray,
    gamma: np.ndarray | None = None,
    eps_q32: int = DEFAULT_EPS_Q32,
    *,
    gamma_ref: int | None = None,
) -> np.ndarray:
    x_i32 = np.asarray(x, dtype="<i4")
    m, n = x_i32.shape
    x_ref = _pack_i32_array(arena, x_i32)
    if gamma_ref is not None:
        payload_ref = arena.cell(x_ref, gamma_ref)
    elif gamma is not None:
        payload_ref = arena.cell(x_ref, _pack_i32_array(arena, gamma))
    else:
        payload_ref = x_ref
    arg_ref = arena.cell(
        arena.atom_from_int(m),
        arena.cell(
            arena.atom_from_int(n),
            arena.cell(arena.atom_from_int(eps_q32), payload_ref),
        ),
    )
    out_ref = _eval_jet(arena, ev, JET_TAG_RMSNORM, arg_ref)
    return _unpack_i32_atom(arena, out_ref, m * n).reshape((m, n))


def nock_softmax(arena: NockArena, ev: NockEvaluator, x: np.ndarray) -> np.ndarray:
    x_i32 = np.asarray(x, dtype="<i4")
    m, n = x_i32.shape
    arg_ref = arena.cell(
        arena.atom_from_int(m),
        arena.cell(arena.atom_from_int(n), _pack_i32_array(arena, x_i32)),
    )
    out_ref = _eval_jet(arena, ev, JET_TAG_SOFTMAX, arg_ref)
    return _unpack_i32_atom(arena, out_ref, m * n).reshape((m, n))


def nock_add(
    arena: NockArena,
    ev: NockEvaluator,
    a: np.ndarray,
    b: np.ndarray,
    *,
    b_ref: int | None = None,
) -> np.ndarray:
    a_i32 = np.asarray(a, dtype="<i4")
    b_i32 = np.asarray(b, dtype="<i4")
    n = int(a_i32.size)
    b_atom_ref = _pack_i32_array(arena, b_i32) if b_ref is None else b_ref
    arg_ref = arena.cell(
        arena.atom_from_int(n),
        arena.cell(_pack_i32_array(arena, a_i32), b_atom_ref),
    )
    out_ref = _eval_jet(arena, ev, JET_TAG_ADD, arg_ref)
    return _unpack_i32_atom(arena, out_ref, n).reshape(a_i32.shape)


def nock_mul(arena: NockArena, ev: NockEvaluator, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_i32 = np.asarray(a, dtype="<i4")
    b_i32 = np.asarray(b, dtype="<i4")
    n = int(a_i32.size)
    arg_ref = arena.cell(
        arena.atom_from_int(n),
        arena.cell(_pack_i32_array(arena, a_i32), _pack_i32_array(arena, b_i32)),
    )
    out_ref = _eval_jet(arena, ev, JET_TAG_MUL, arg_ref)
    return _unpack_i32_atom(arena, out_ref, n).reshape(a_i32.shape)


def nock_activation(
    arena: NockArena, ev: NockEvaluator, x: np.ndarray, act: str
) -> np.ndarray:
    x_i32 = np.asarray(x, dtype="<i4")
    n = int(x_i32.size)
    tag = JET_TAG_SILU if act == "silu" else JET_TAG_GELU
    arg_ref = arena.cell(arena.atom_from_int(n), _pack_i32_array(arena, x_i32))
    out_ref = _eval_jet(arena, ev, tag, arg_ref)
    return _unpack_i32_atom(arena, out_ref, n).reshape(x_i32.shape)


def nock_rope(
    arena: NockArena,
    ev: NockEvaluator,
    x: np.ndarray,
    cos_q24: np.ndarray,
    sin_q24: np.ndarray,
    pos_offset: int = 0,
    *,
    cos_ref: int | None = None,
    sin_ref: int | None = None,
) -> np.ndarray:
    x_i32 = np.asarray(x, dtype="<i4")
    bh, sl, hd = x_i32.shape
    tl = int(cos_q24.shape[0])
    c_atom_ref = _pack_i32_array(arena, cos_q24) if cos_ref is None else cos_ref
    s_atom_ref = _pack_i32_array(arena, sin_q24) if sin_ref is None else sin_ref
    arg_ref = arena.cell(
        arena.atom_from_int(bh),
        arena.cell(
            arena.atom_from_int(sl),
            arena.cell(
                arena.atom_from_int(hd),
                arena.cell(
                    arena.atom_from_int(pos_offset),
                    arena.cell(
                        arena.atom_from_int(tl),
                        arena.cell(
                            _pack_i32_array(arena, x_i32),
                            arena.cell(c_atom_ref, s_atom_ref),
                        ),
                    ),
                ),
            ),
        ),
    )
    out_ref = _eval_jet(arena, ev, JET_TAG_ROPE, arg_ref)
    return _unpack_i32_atom(arena, out_ref, bh * sl * hd).reshape((bh, sl, hd))


# =============================================================================
# Weights & float64 reference decoder block
# =============================================================================


def build_decoder_weights(
    vocab_size: int = 32,
    d_model: int = 16,
    n_heads: int = 2,
    d_ff: int = 32,
    max_seq_len: int = 64,
    seed: int = 1337,
) -> dict[str, Any]:
    if d_model % n_heads != 0:
        raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
    head_dim = d_model // n_heads
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")

    rng = np.random.default_rng(seed)

    def rand_q16(shape: tuple[int, ...], std: float) -> np.ndarray:
        return quantize_q16(rng.normal(0.0, std, size=shape))

    cos_q24, sin_q24 = build_rope_tables_q24(max_seq_len, head_dim)
    proj_std = 1.0 / math.sqrt(d_model)
    ff_std = 1.0 / math.sqrt(d_ff)

    return {
        "n_heads": n_heads,
        "head_dim": head_dim,
        "eps_q32": DEFAULT_EPS_Q32,
        "tok_emb": rand_q16((vocab_size, d_model), std=0.5),
        "attn_norm_g": quantize_q16(rng.uniform(0.8, 1.2, size=(d_model,))),
        "wq": rand_q16((d_model, d_model), std=proj_std),
        "wk": rand_q16((d_model, d_model), std=proj_std),
        "wv": rand_q16((d_model, d_model), std=proj_std),
        "wo": rand_q16((d_model, d_model), std=proj_std),
        "mlp_norm_g": quantize_q16(rng.uniform(0.8, 1.2, size=(d_model,))),
        "w_gate": rand_q16((d_model, d_ff), std=proj_std),
        "w_up": rand_q16((d_model, d_ff), std=proj_std),
        "w_down": rand_q16((d_ff, d_model), std=ff_std),
        "final_norm_g": quantize_q16(rng.uniform(0.8, 1.2, size=(d_model,))),
        "w_vocab": rand_q16((d_model, vocab_size), std=proj_std),
        "cos_q24": cos_q24,
        "sin_q24": sin_q24,
    }


def _f64_rmsnorm(x: np.ndarray, gamma: np.ndarray, eps_q32: int) -> np.ndarray:
    eps = float(eps_q32) / float(1 << 32)
    rms = np.sqrt(np.mean(x * x, axis=1, keepdims=True) + eps)
    return (x / rms) * gamma


def _f64_rope(
    x3: np.ndarray,
    pos_offset: int = 0,
    base: float = 10000.0,
    layout: str = "adjacent",
) -> np.ndarray:
    _, sl, hd = x3.shape
    half_dim = hd // 2
    pos = (np.arange(sl, dtype=np.float64) + pos_offset)[:, None]
    inv_freq = 1.0 / (base ** (np.arange(0, hd, 2, dtype=np.float64) / float(hd)))
    angles = pos * inv_freq[None, :]
    c = np.cos(angles)[None, :, :]
    s = np.sin(angles)[None, :, :]
    out = np.empty_like(x3)
    if layout == "adjacent":
        xe, xo = x3[:, :, 0::2], x3[:, :, 1::2]
        out[:, :, 0::2] = xe * c - xo * s
        out[:, :, 1::2] = xe * s + xo * c
    elif layout == "half_split":
        xe, xo = x3[:, :, :half_dim], x3[:, :, half_dim:]
        out[:, :, :half_dim] = xe * c - xo * s
        out[:, :, half_dim:] = xe * s + xo * c
    else:
        raise ValueError(f"Unsupported RoPE layout: {layout!r}")
    return out


def _f64_softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def _f64_activation(x: np.ndarray, act: str) -> np.ndarray:
    if act == "silu":
        pos = x >= 0
        sig = np.empty_like(x)
        sig[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
        ez = np.exp(x[~pos])
        sig[~pos] = ez / (1.0 + ez)
        return x * sig
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    phi = np.vectorize(lambda v: 0.5 * (1.0 + math.erf(v * inv_sqrt2)), otypes=[np.float64])(x)
    return x * phi


def forward_1block_float64(
    tokens: list[int],
    weights: dict[str, Any],
    mlp_act: str = "silu",
) -> dict[str, np.ndarray]:
    """Float64 reference forward pass using the exact dequantized Q16.16 weights."""
    seq_len = len(tokens)
    n_heads = int(weights["n_heads"])
    head_dim = int(weights["head_dim"])
    d_model = n_heads * head_dim
    eps_q32 = int(weights["eps_q32"])

    w = {k: dequantize_q16(v) for k, v in weights.items() if isinstance(v, np.ndarray) and k not in ("cos_q24", "sin_q24")}
    tensors: dict[str, np.ndarray] = {}

    hidden = w["tok_emb"][tokens].copy()
    tensors["01_emb"] = hidden

    x_attn_norm = _f64_rmsnorm(hidden, w["attn_norm_g"], eps_q32)
    tensors["02_attn_norm"] = x_attn_norm

    q_flat = x_attn_norm @ w["wq"]
    k_flat = x_attn_norm @ w["wk"]
    v_flat = x_attn_norm @ w["wv"]
    tensors["03_q_proj"] = q_flat
    tensors["04_k_proj"] = k_flat
    tensors["05_v_proj"] = v_flat

    # (seq_len, d_model) -> (n_heads, seq_len, head_dim)
    q_mh = np.ascontiguousarray(q_flat.reshape(seq_len, n_heads, head_dim).transpose(1, 0, 2))
    k_mh = np.ascontiguousarray(k_flat.reshape(seq_len, n_heads, head_dim).transpose(1, 0, 2))
    v_mh = np.ascontiguousarray(v_flat.reshape(seq_len, n_heads, head_dim).transpose(1, 0, 2))

    q_rot = _f64_rope(q_mh, pos_offset=0)
    k_rot = _f64_rope(k_mh, pos_offset=0)
    tensors["06_q_rope"] = q_rot
    tensors["07_k_rope"] = k_rot

    inv_sqrt_d = 1.0 / math.sqrt(head_dim)
    scores = np.empty((n_heads, seq_len, seq_len), dtype=np.float64)
    for h in range(n_heads):
        scores[h] = (q_rot[h] @ k_rot[h].T) * inv_sqrt_d
    tensors["08_scores"] = scores

    causal_upper = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
    scores_masked = scores.copy()
    scores_masked[:, causal_upper] = CAUSAL_MASK_VAL_F64
    tensors["09_scores_masked"] = scores_masked

    probs = _f64_softmax(scores_masked.reshape(n_heads * seq_len, seq_len)).reshape(
        n_heads, seq_len, seq_len
    )
    tensors["10_attn_probs"] = probs

    ctx_mh = np.empty((n_heads, seq_len, head_dim), dtype=np.float64)
    for h in range(n_heads):
        ctx_mh[h] = probs[h] @ v_mh[h]
    ctx = np.ascontiguousarray(ctx_mh.transpose(1, 0, 2).reshape(seq_len, d_model))
    tensors["11_attn_ctx"] = ctx

    attn_out = ctx @ w["wo"]
    tensors["12_attn_out"] = attn_out

    hidden = hidden + attn_out
    tensors["13_hidden_post_attn"] = hidden

    x_mlp_norm = _f64_rmsnorm(hidden, w["mlp_norm_g"], eps_q32)
    tensors["14_mlp_norm"] = x_mlp_norm

    mlp_gate = x_mlp_norm @ w["w_gate"]
    mlp_up = x_mlp_norm @ w["w_up"]
    tensors["15_mlp_gate"] = mlp_gate
    tensors["16_mlp_up"] = mlp_up

    mlp_act_out = _f64_activation(mlp_gate, mlp_act)
    tensors["17_mlp_act"] = mlp_act_out

    mlp_gated = mlp_act_out * mlp_up
    tensors["18_mlp_gated"] = mlp_gated

    mlp_down = mlp_gated @ w["w_down"]
    tensors["19_mlp_down"] = mlp_down

    hidden = hidden + mlp_down
    tensors["20_hidden_post_mlp"] = hidden

    final_norm = _f64_rmsnorm(hidden, w["final_norm_g"], eps_q32)
    tensors["21_final_norm"] = final_norm

    logits = final_norm @ w["w_vocab"]
    tensors["22_logits"] = logits
    return tensors


# =============================================================================
# Q16.16 Nock-jetted decoder block (CPU or Vulkan GPU)
# =============================================================================


def emit_all_spv(rope_layout: str = "adjacent") -> dict[str, np.ndarray]:
    return {
        "matmul": SpirvQ16MatmulEmitter(local_size_x=8, local_size_y=8, q_shift=Q_SHIFT).emit(),
        "matmul_gemv": SpirvQ16MatmulEmitter(local_size_x=64, local_size_y=1, q_shift=Q_SHIFT).emit(),
        "softmax": SpirvQ16SoftmaxEmitter(local_size_x=64).emit(),
        "rmsnorm": SpirvQ16RmsNormEmitter(local_size_x=64).emit(),
        "add": SpirvQ16AddEmitter(local_size_x=64).emit(),
        "mul": SpirvQ16MulEmitter(local_size_x=64).emit(),
        "silu": SpirvQ16SiluEmitter(local_size_x=64).emit(),
        "gelu": SpirvQ16GeluEmitter(local_size_x=64).emit(),
        "rope": SpirvQ16RopeEmitter(local_size_x=64, layout=rope_layout).emit(),
    }


def forward_1block_q16_traced(
    tokens: list[int],
    weights: dict[str, Any],
    device_idx: int | None,
    spv_bundle: dict[str, np.ndarray] | None,
    mlp_act: str = "silu",
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    seq_len = len(tokens)
    n_heads = int(weights["n_heads"])
    head_dim = int(weights["head_dim"])
    d_model = n_heads * head_dim
    eps_q32 = int(weights["eps_q32"])
    tok_emb = weights["tok_emb"]
    cos_q24 = weights["cos_q24"]
    sin_q24 = weights["sin_q24"]

    if seq_len > cos_q24.shape[0]:
        raise ValueError(f"seq_len ({seq_len}) exceeds RoPE table length ({cos_q24.shape[0]})")

    arena = NockArena()
    ev = NockEvaluator(arena)
    jets: list[Any] = []

    try:
        spv = spv_bundle or {}
        j_mm = make_matmul_jet(device_idx=device_idx, spv_words=spv.get("matmul"))
        jets.append(j_mm)
        j_sm = make_softmax_jet(device_idx=device_idx, spv_words=spv.get("softmax"))
        jets.append(j_sm)
        j_rn = make_rmsnorm_jet(device_idx=device_idx, spv_words=spv.get("rmsnorm"))
        jets.append(j_rn)
        j_add = make_add_jet(device_idx=device_idx, spv_words=spv.get("add"))
        jets.append(j_add)
        j_mul = make_mul_jet(device_idx=device_idx, spv_words=spv.get("mul"))
        jets.append(j_mul)
        j_silu = make_silu_jet(device_idx=device_idx, spv_words=spv.get("silu"))
        jets.append(j_silu)
        j_gelu = make_gelu_jet(device_idx=device_idx, spv_words=spv.get("gelu"))
        jets.append(j_gelu)
        j_rope = make_rope_jet(device_idx=device_idx, spv_words=spv.get("rope"))
        jets.append(j_rope)

        ev.register_jet(JET_TAG_MATMUL, j_mm)
        ev.register_jet(JET_TAG_SOFTMAX, j_sm)
        ev.register_jet(JET_TAG_RMSNORM, j_rn)
        ev.register_jet(JET_TAG_ADD, j_add)
        ev.register_jet(JET_TAG_MUL, j_mul)
        ev.register_jet(JET_TAG_SILU, j_silu)
        ev.register_jet(JET_TAG_GELU, j_gelu)
        ev.register_jet(JET_TAG_ROPE, j_rope)

        step_tensors: dict[str, np.ndarray] = {}
        step_hashes: dict[str, str] = {}

        def record(name: str, arr: np.ndarray) -> np.ndarray:
            arr_c = np.ascontiguousarray(arr, dtype="<i4")
            step_tensors[name] = arr_c
            step_hashes[name] = _tensor_hash(arr_c)
            return arr_c

        # 01. Token embedding lookup
        hidden = np.zeros((seq_len, d_model), dtype="<i4")
        for pos, tid in enumerate(tokens):
            if tid < 0 or tid >= tok_emb.shape[0]:
                raise IndexError(f"Token id {tid} out of range for vocab {tok_emb.shape[0]}")
            hidden[pos] = tok_emb[tid]
        hidden = record("01_emb", hidden)

        # 02. Pre-attention RMSNorm
        x_attn_norm = record(
            "02_attn_norm",
            nock_rmsnorm(arena, ev, hidden, gamma=weights["attn_norm_g"], eps_q32=eps_q32),
        )

        # 03-05. Q, K, V projections
        q_flat = record("03_q_proj", nock_matmul(arena, ev, x_attn_norm, weights["wq"]))
        k_flat = record("04_k_proj", nock_matmul(arena, ev, x_attn_norm, weights["wk"]))
        v_flat = record("05_v_proj", nock_matmul(arena, ev, x_attn_norm, weights["wv"]))

        # Reshape to multi-head (n_heads, seq_len, head_dim)
        q_mh = np.ascontiguousarray(q_flat.reshape(seq_len, n_heads, head_dim).transpose(1, 0, 2))
        k_mh = np.ascontiguousarray(k_flat.reshape(seq_len, n_heads, head_dim).transpose(1, 0, 2))
        v_mh = np.ascontiguousarray(v_flat.reshape(seq_len, n_heads, head_dim).transpose(1, 0, 2))

        # 06-07. RoPE on Q and K
        q_rot = record("06_q_rope", nock_rope(arena, ev, q_mh, cos_q24, sin_q24, pos_offset=0))
        k_rot = record("07_k_rope", nock_rope(arena, ev, k_mh, cos_q24, sin_q24, pos_offset=0))

        # 08. Attention scores: (Q_h @ K_h^T) * (1 / sqrt(head_dim)) via %matmul + %mul
        inv_sqrt_q16 = int(round((1.0 / math.sqrt(head_dim)) * Q_ONE))
        scale_mat = np.full((seq_len, seq_len), inv_sqrt_q16, dtype="<i4")
        scores = np.empty((n_heads, seq_len, seq_len), dtype="<i4")
        for h in range(n_heads):
            raw_s = nock_matmul(arena, ev, q_rot[h], k_rot[h].T)
            scores[h] = nock_mul(arena, ev, raw_s, scale_mat)
        scores = record("08_scores", scores)

        # 09. Causal masking
        causal_upper = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
        scores_masked = scores.copy()
        scores_masked[:, causal_upper] = np.int32(CAUSAL_MASK_VAL_Q16)
        scores_masked = record("09_scores_masked", scores_masked)

        # 10. Attention softmax
        probs_2d = nock_softmax(arena, ev, scores_masked.reshape(n_heads * seq_len, seq_len))
        probs = record("10_attn_probs", probs_2d.reshape(n_heads, seq_len, seq_len))

        # 11. Weighted V aggregation
        ctx_mh = np.empty((n_heads, seq_len, head_dim), dtype="<i4")
        for h in range(n_heads):
            ctx_mh[h] = nock_matmul(arena, ev, probs[h], v_mh[h])
        ctx = record(
            "11_attn_ctx",
            np.ascontiguousarray(ctx_mh.transpose(1, 0, 2).reshape(seq_len, d_model)),
        )

        # 12. Output projection
        attn_out = record("12_attn_out", nock_matmul(arena, ev, ctx, weights["wo"]))

        # 13. Post-attention residual add
        hidden = record("13_hidden_post_attn", nock_add(arena, ev, hidden, attn_out))

        # 14. Pre-MLP RMSNorm
        x_mlp_norm = record(
            "14_mlp_norm",
            nock_rmsnorm(arena, ev, hidden, gamma=weights["mlp_norm_g"], eps_q32=eps_q32),
        )

        # 15-19. Gated MLP (SwiGLU or GeGLU): (act(x @ W_gate) * (x @ W_up)) @ W_down
        mlp_gate = record("15_mlp_gate", nock_matmul(arena, ev, x_mlp_norm, weights["w_gate"]))
        mlp_up = record("16_mlp_up", nock_matmul(arena, ev, x_mlp_norm, weights["w_up"]))
        mlp_act_out = record("17_mlp_act", nock_activation(arena, ev, mlp_gate, mlp_act))
        mlp_gated = record("18_mlp_gated", nock_mul(arena, ev, mlp_act_out, mlp_up))
        mlp_down = record("19_mlp_down", nock_matmul(arena, ev, mlp_gated, weights["w_down"]))

        # 20. Post-MLP residual add
        hidden = record("20_hidden_post_mlp", nock_add(arena, ev, hidden, mlp_down))

        # 21. Final RMSNorm
        final_norm = record(
            "21_final_norm",
            nock_rmsnorm(arena, ev, hidden, gamma=weights["final_norm_g"], eps_q32=eps_q32),
        )

        # 22. Vocabulary logits projection
        record("22_logits", nock_matmul(arena, ev, final_norm, weights["w_vocab"]))

        return step_tensors, step_hashes
    finally:
        for jet_fn in jets:
            vk_ctx = getattr(jet_fn, "vk_ctx", None)
            if vk_ctx is not None:
                vk_ctx.close()


def tensor_error_stats(q16_arr: np.ndarray, ref_f64: np.ndarray) -> dict[str, Any]:
    q_i32 = np.asarray(q16_arr, dtype="<i4")
    got = dequantize_q16(q_i32)
    diff = got - ref_f64
    abs_diff = np.abs(diff)
    return {
        "mse": float(np.mean(diff * diff)),
        "mae": float(np.mean(abs_diff)),
        "max_abs": float(np.max(abs_diff)),
        "max_ulp": float(np.max(abs_diff) * Q_ONE),
        "wrap": int(np.sum((ref_f64 < Q16_MIN_F64) | (ref_f64 > Q16_MAX_F64))),
        "near_sat": int(np.sum(np.abs(q_i32.astype(np.int64)) >= NEAR_SAT_THRESH)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify full Q16.16 single decoder block step-by-step parity across CPU and Vulkan GPUs."
    )
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=[1, 4, 2, 7, 11, 3],
        help="Input token IDs.",
    )
    parser.add_argument(
        "--mlp-act",
        choices=("silu", "gelu"),
        default="silu",
        help="Gated MLP activation operator ('silu' for SwiGLU, 'gelu' for GeGLU).",
    )
    args = parser.parse_args()

    gpus = enumerate_gpus()
    print("Detected Vulkan GPUs:", gpus)

    spv_bundle = emit_all_spv() if gpus else None
    max_seq = max(64, len(args.tokens) + 8)
    weights = build_decoder_weights(
        vocab_size=32,
        d_model=16,
        n_heads=2,
        d_ff=32,
        max_seq_len=max_seq,
        seed=1337,
    )

    f64_tensors = forward_1block_float64(args.tokens, weights, mlp_act=args.mlp_act)

    targets: list[tuple[str, int | None]] = [("CPU (Q16.16 ref)", None)] + [
        (f"GPU {int(g['index'])} ({g['name']})", int(g["index"])) for g in gpus
    ]

    all_traces: dict[str, dict[str, str]] = {}
    cpu_tensors: dict[str, np.ndarray] | None = None
    print(
        f"\n=== Tracing Full 1-Block Q16.16 Decoder (mlp_act={args.mlp_act}, tokens={args.tokens}) ==="
    )
    for name, dev_idx in targets:
        t0 = time.perf_counter()
        tensors, trace = forward_1block_q16_traced(
            tokens=args.tokens,
            weights=weights,
            device_idx=dev_idx,
            spv_bundle=spv_bundle,
            mlp_act=args.mlp_act,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        all_traces[name] = trace
        if dev_idx is None:
            cpu_tensors = tensors
        print(f"  Completed {name:<38} in {dt_ms:7.2f} ms")

    assert cpu_tensors is not None
    step_names = list(all_traces[targets[0][0]].keys())
    first_mismatch: str | None = None

    print("\n=== Step-by-Step SHA-256 Parity & Float64 Error ===")
    for step in step_names:
        step_map = {t_name: all_traces[t_name][step] for t_name, _ in targets}
        ok = len(set(step_map.values())) == 1
        status = "OK" if ok else "MISMATCH"
        st = tensor_error_stats(cpu_tensors[step], f64_tensors[step])
        print(
            f"  {step:<22} | {status:<8} | "
            f"MSE={st['mse']:.3e} | MAE={st['mae']:.3e} | "
            f"MaxAbs={st['max_abs']:.3e} | MaxULP={st['max_ulp']:6.2f} | "
            f"Wrap={st['wrap']} NearSat={st['near_sat']}"
        )
        if not ok and first_mismatch is None:
            first_mismatch = step
            for t_name, h in step_map.items():
                print(f"      {t_name:<38}: {h}")

    if first_mismatch is not None:
        raise AssertionError(f"First divergence occurred at step '{first_mismatch}'")

    # Final logit summary + top-1 token agreement vs float64
    q_logits = cpu_tensors["22_logits"]
    f_logits = f64_tensors["22_logits"]
    q_top1 = np.argmax(q_logits, axis=1)
    f_top1 = np.argmax(f_logits, axis=1)
    top1_match = int(np.sum(q_top1 == f_top1))
    logit_st = tensor_error_stats(q_logits, f_logits)
    print("\n=== Final Logits Summary (Q16.16 vs float64) ===")
    print(f"  Shape           : {q_logits.shape}")
    print(f"  SHA-256 (all)   : {all_traces[targets[0][0]]['22_logits']}")
    print(
        f"  MSE={logit_st['mse']:.3e} | MAE={logit_st['mae']:.3e} | "
        f"MaxAbs={logit_st['max_abs']:.3e} | MaxULP={logit_st['max_ulp']:.3f} | "
        f"Wrap={logit_st['wrap']} | NearSat={logit_st['near_sat']}"
    )
    print(f"  Top-1 agreement : {top1_match}/{len(args.tokens)} (Q16={q_top1.tolist()}, f64={f_top1.tolist()})")
    print("\nAll 22 decoder block steps matched bit-for-bit across all targets!")


if __name__ == "__main__":
    main()

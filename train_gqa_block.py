from __future__ import annotations

import math
from typing import Any
import numpy as np

from decoder_1block_parity import (
    CAUSAL_MASK_VAL_F64,
    CAUSAL_MASK_VAL_Q16,
    Q_ONE,
    _eval_jet,
    _f64_activation,
    _f64_rmsnorm,
    _f64_rope,
    _f64_softmax,
    _tensor_hash,
    dequantize_q16,
    emit_all_spv,
    nock_activation,
    nock_add,
    nock_matmul,
    nock_mul,
    nock_rmsnorm,
    nock_rope,
    nock_softmax,
)
from decoder_gqa_block import _add_bias_q16
from decoder_gqa_kv import _resolve_w_vocab_q16
from emit_q16_rmsnorm_bwd_spv import (
    SpirvQ16RmsNormBwdDgammaEmitter,
    SpirvQ16RmsNormBwdDxEmitter,
)
from emit_q16_silu_bwd_spv import SpirvQ16SiluBwdEmitter
from emit_q16_softmax_bwd_spv import SpirvQ16SoftmaxBwdEmitter
from kv_cache_gqa import (
    DecoderConfig,
    build_causal_mask,
    expand_kv_heads,
    reshape_from_heads,
    reshape_to_heads,
)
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
from nock_rmsnorm_bwd_jet import JET_TAG_RMSNORM_BWD, make_rmsnorm_bwd_jet
from nock_rmsnorm_jet import JET_TAG_RMSNORM, make_rmsnorm_jet
from nock_rope_jet import JET_TAG_ROPE, make_rope_jet
from nock_silu_bwd_jet import JET_TAG_SILU_BWD, make_silu_bwd_jet
from nock_silu_jet import JET_TAG_SILU, make_silu_jet
from nock_softmax_bwd_jet import JET_TAG_SOFTMAX_BWD, make_softmax_bwd_jet
from nock_softmax_jet import JET_TAG_SOFTMAX, make_softmax_jet


# =============================================================================
# Backward Nock jet dispatch wrappers
# =============================================================================


def emit_all_train_spv(rope_layout: str = "adjacent") -> dict[str, np.ndarray]:
    """Emit all 8 forward + 3 backward SPIR-V 1.3 modules (12 binaries total)."""
    spv = emit_all_spv(rope_layout=rope_layout)
    spv["silu_bwd"] = SpirvQ16SiluBwdEmitter(local_size_x=64).emit()
    spv["softmax_bwd"] = SpirvQ16SoftmaxBwdEmitter(local_size_x=64).emit()
    spv["rmsnorm_bwd_dx"] = SpirvQ16RmsNormBwdDxEmitter(local_size_x=64).emit()
    spv["rmsnorm_bwd_dgamma"] = SpirvQ16RmsNormBwdDgammaEmitter(local_size_x=64).emit()
    return spv


def nock_silu_bwd(
    arena: NockArena,
    ev: NockEvaluator,
    x: np.ndarray,
    dy: np.ndarray,
) -> np.ndarray:
    x_i32 = np.asarray(x, dtype="<i4")
    dy_i32 = np.asarray(dy, dtype="<i4")
    if x_i32.shape != dy_i32.shape:
        raise ValueError(f"Shape mismatch: {x_i32.shape} vs {dy_i32.shape}")
    n = int(x_i32.size)
    arg_ref = arena.cell(
        arena.atom_from_int(n),
        arena.cell(_pack_i32_array(arena, x_i32), _pack_i32_array(arena, dy_i32)),
    )
    out_ref = _eval_jet(arena, ev, JET_TAG_SILU_BWD, arg_ref)
    return _unpack_i32_atom(arena, out_ref, n).reshape(x_i32.shape)


def nock_softmax_bwd(
    arena: NockArena,
    ev: NockEvaluator,
    p: np.ndarray,
    dy: np.ndarray,
) -> np.ndarray:
    p_i32 = np.asarray(p, dtype="<i4")
    dy_i32 = np.asarray(dy, dtype="<i4")
    if p_i32.ndim != 2 or dy_i32.ndim != 2 or p_i32.shape != dy_i32.shape:
        raise ValueError(f"Expected matching 2D matrices, got {p_i32.shape} vs {dy_i32.shape}")
    m, n = p_i32.shape
    arg_ref = arena.cell(
        arena.atom_from_int(m),
        arena.cell(
            arena.atom_from_int(n),
            arena.cell(_pack_i32_array(arena, p_i32), _pack_i32_array(arena, dy_i32)),
        ),
    )
    out_ref = _eval_jet(arena, ev, JET_TAG_SOFTMAX_BWD, arg_ref)
    return _unpack_i32_atom(arena, out_ref, m * n).reshape((m, n))


def nock_rmsnorm_bwd(
    arena: NockArena,
    ev: NockEvaluator,
    x: np.ndarray,
    gamma: np.ndarray | None,
    dy: np.ndarray,
    eps_q32: int,
    *,
    gamma_ref: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    x_i32 = np.asarray(x, dtype="<i4")
    dy_i32 = np.asarray(dy, dtype="<i4")
    m, n = x_i32.shape
    x_ref = _pack_i32_array(arena, x_i32)
    dy_ref = _pack_i32_array(arena, dy_i32)
    if gamma_ref is not None:
        payload = arena.cell(x_ref, arena.cell(gamma_ref, dy_ref))
    elif gamma is not None:
        payload = arena.cell(x_ref, arena.cell(_pack_i32_array(arena, gamma), dy_ref))
    else:
        payload = arena.cell(x_ref, dy_ref)
    arg_ref = arena.cell(
        arena.atom_from_int(m),
        arena.cell(arena.atom_from_int(n), arena.cell(arena.atom_from_int(eps_q32), payload)),
    )
    out_cell = _eval_jet(arena, ev, JET_TAG_RMSNORM_BWD, arg_ref)
    dx_ref, dg_ref = arena.split_cell(out_cell)
    dx = _unpack_i32_atom(arena, dx_ref, m * n).reshape((m, n))
    dg = _unpack_i32_atom(arena, dg_ref, n)
    return dx, dg


def _sum_rows_q16(arena: NockArena, ev: NockEvaluator, mat: np.ndarray) -> np.ndarray:
    """Deterministically sums rows of a 2D (T, D) <i4 tensor in fixed order via nock_add."""
    t, d = mat.shape
    if t == 0:
        return np.zeros((d,), dtype="<i4")
    acc = np.ascontiguousarray(mat[0:1], dtype="<i4").copy()
    for row in range(1, t):
        acc = nock_add(arena, ev, acc, np.ascontiguousarray(mat[row : row + 1], dtype="<i4"))
    return acc.reshape((d,))


def _reduce_gqa_heads_q16(
    arena: NockArena, ev: NockEvaluator, d_kv_exp: np.ndarray, n_kv_heads: int
) -> np.ndarray:
    """Deterministically sums (n_heads, T, head_dim) -> (n_kv_heads, T, head_dim) via nock_add."""
    n_heads, seq_len, head_dim = d_kv_exp.shape
    group_size = n_heads // n_kv_heads
    if group_size == 1:
        return np.ascontiguousarray(d_kv_exp, dtype="<i4")
    out = np.empty((n_kv_heads, seq_len, head_dim), dtype="<i4")
    for kvh in range(n_kv_heads):
        base = kvh * group_size
        acc = np.ascontiguousarray(d_kv_exp[base], dtype="<i4").copy()
        for g in range(1, group_size):
            acc = nock_add(arena, ev, acc, np.ascontiguousarray(d_kv_exp[base + g], dtype="<i4"))
        out[kvh] = acc
    return out


# =============================================================================
# Cross-entropy loss & exact integer d_logits
# =============================================================================


def cross_entropy_dlogits_q16(
    arena: NockArena,
    ev: NockEvaluator,
    logits: np.ndarray,
    targets: list[int],
    *,
    grad_scale_shift: int = 4,
) -> tuple[float, float, np.ndarray]:
    """Computes float64 (loss, perplexity) for logging and exact integer Q16.16 d_logits.

    d_logits[t, v] = round_half_away(((probs[t, v] - 1_{v==targets[t]}) << grad_scale_shift) / T)
    where probs = nock_softmax(logits) in Q16.16.
    """
    t_len, vocab = logits.shape
    if len(targets) != t_len:
        raise ValueError(f"targets length ({len(targets)}) != seq_len ({t_len})")
    if grad_scale_shift < 0:
        raise ValueError(f"grad_scale_shift must be non-negative, got {grad_scale_shift}")

    # Deterministic integer softmax probabilities
    probs_q16 = nock_softmax(arena, ev, logits)

    # Exact integer scaled d_logits = round_half_away(((probs - one_hot) << shift) / T)
    diff_i64 = probs_q16.astype(np.int64)
    for t, tgt in enumerate(targets):
        if tgt < 0 or tgt >= vocab:
            raise IndexError(f"Target token {tgt} out of range for vocab {vocab}")
        diff_i64[t, tgt] -= Q_ONE

    num = diff_i64 << grad_scale_shift
    abs_num = np.abs(num)
    mag = (abs_num + (t_len >> 1)) // t_len
    signed = np.where(num < 0, -mag, mag)
    d_logits = (signed & 0xFFFFFFFF).astype(np.uint32).view("<i4")

    # Float64 scalar loss & perplexity for logging only
    logits_f = dequantize_q16(logits)
    shifted = logits_f - np.max(logits_f, axis=-1, keepdims=True)
    log_z = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    log_p = shifted - log_z
    nll = [-float(log_p[t, tgt]) for t, tgt in enumerate(targets)]
    loss_f64 = float(np.mean(nll))
    ppl_f64 = float(math.exp(min(loss_f64, 50.0)))
    return loss_f64, ppl_f64, np.ascontiguousarray(d_logits, dtype="<i4")


# =============================================================================
# Q16.16 Training Forward & Backward for One GQA Decoder Layer
# =============================================================================


def forward_gqa_layer_train_q16(
    arena: NockArena,
    ev: NockEvaluator,
    hidden: np.ndarray,
    lw: dict[str, np.ndarray],
    cfg: DecoderConfig,
    cos_q24: np.ndarray,
    sin_q24: np.ndarray,
    *,
    lw_refs: dict[str, int] | None = None,
    cos_ref: int | None = None,
    sin_ref: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Training-mode pre-norm GQA layer forward (pos_offset=0, full causal mask), caching activations."""
    seq_len = int(hidden.shape[0])
    inv_sqrt_q16 = int(round((1.0 / math.sqrt(cfg.head_dim)) * Q_ONE))
    refs = lw_refs or {}

    hidden_in = np.ascontiguousarray(hidden, dtype="<i4")

    # --- Attention sub-block ---
    x_norm = nock_rmsnorm(
        arena,
        ev,
        hidden_in,
        gamma=lw["attn_norm_g"],
        eps_q32=cfg.eps_q32,
        gamma_ref=refs.get("attn_norm_g"),
    )
    q_flat = nock_matmul(arena, ev, x_norm, lw["wq"], b_ref=refs.get("wq"))
    if "bq" in lw:
        q_flat = _add_bias_q16(arena, ev, q_flat, lw["bq"], refs.get("bq"))
    k_flat = nock_matmul(arena, ev, x_norm, lw["wk"], b_ref=refs.get("wk"))
    if "bk" in lw:
        k_flat = _add_bias_q16(arena, ev, k_flat, lw["bk"], refs.get("bk"))
    v_flat = nock_matmul(arena, ev, x_norm, lw["wv"], b_ref=refs.get("wv"))
    if "bv" in lw:
        v_flat = _add_bias_q16(arena, ev, v_flat, lw["bv"], refs.get("bv"))

    q_mh = reshape_to_heads(q_flat, seq_len, cfg.n_heads, cfg.head_dim)
    k_new = reshape_to_heads(k_flat, seq_len, cfg.n_kv_heads, cfg.head_dim)
    v_new = reshape_to_heads(v_flat, seq_len, cfg.n_kv_heads, cfg.head_dim)

    q_rot = nock_rope(
        arena, ev, q_mh, cos_q24, sin_q24, pos_offset=0, cos_ref=cos_ref, sin_ref=sin_ref
    )
    k_rot = nock_rope(
        arena, ev, k_new, cos_q24, sin_q24, pos_offset=0, cos_ref=cos_ref, sin_ref=sin_ref
    )

    k_exp = expand_kv_heads(k_rot, cfg.n_heads)
    v_exp = expand_kv_heads(v_new, cfg.n_heads)

    scale_mat = np.full((seq_len, seq_len), inv_sqrt_q16, dtype="<i4")
    mask = build_causal_mask(seq_len, seq_len, pos_offset=0)
    scores = np.empty((cfg.n_heads, seq_len, seq_len), dtype="<i4")
    for h in range(cfg.n_heads):
        raw_s = nock_matmul(arena, ev, q_rot[h], k_exp[h].T)
        scores[h] = nock_mul(arena, ev, raw_s, scale_mat)
    scores[:, mask] = np.int32(CAUSAL_MASK_VAL_Q16)

    probs = nock_softmax(arena, ev, scores.reshape(cfg.n_heads * seq_len, seq_len)).reshape(
        cfg.n_heads, seq_len, seq_len
    )

    ctx_mh = np.empty((cfg.n_heads, seq_len, cfg.head_dim), dtype="<i4")
    for h in range(cfg.n_heads):
        ctx_mh[h] = nock_matmul(arena, ev, probs[h], v_exp[h])
    ctx = reshape_from_heads(ctx_mh, seq_len)
    attn_out = nock_matmul(arena, ev, ctx, lw["wo"], b_ref=refs.get("wo"))
    hidden_mid = nock_add(arena, ev, hidden_in, attn_out)

    # --- Gated MLP sub-block ---
    mlp_in = nock_rmsnorm(
        arena,
        ev,
        hidden_mid,
        gamma=lw["mlp_norm_g"],
        eps_q32=cfg.eps_q32,
        gamma_ref=refs.get("mlp_norm_g"),
    )
    mlp_gate = nock_matmul(arena, ev, mlp_in, lw["w_gate"], b_ref=refs.get("w_gate"))
    mlp_up = nock_matmul(arena, ev, mlp_in, lw["w_up"], b_ref=refs.get("w_up"))
    mlp_act = nock_activation(arena, ev, mlp_gate, cfg.mlp_act)
    mlp_gated = nock_mul(arena, ev, mlp_act, mlp_up)
    mlp_down = nock_matmul(arena, ev, mlp_gated, lw["w_down"], b_ref=refs.get("w_down"))
    hidden_out = nock_add(arena, ev, hidden_mid, mlp_down)

    cache: dict[str, Any] = {
        "hidden_in": hidden_in,
        "x_norm": x_norm,
        "q_mh": q_mh,
        "k_new": k_new,
        "q_rot": q_rot,
        "k_rot": k_rot,
        "k_exp": k_exp,
        "v_exp": v_exp,
        "probs": probs,
        "ctx": ctx,
        "hidden_mid": hidden_mid,
        "mlp_in": mlp_in,
        "mlp_gate": mlp_gate,
        "mlp_up": mlp_up,
        "mlp_act": mlp_act,
        "mlp_gated": mlp_gated,
        "mask": mask,
    }
    return hidden_out, cache


def backward_gqa_layer_q16(
    arena: NockArena,
    ev: NockEvaluator,
    d_hidden_out: np.ndarray,
    cache: dict[str, Any],
    lw: dict[str, np.ndarray],
    cfg: DecoderConfig,
    cos_q24: np.ndarray,
    neg_sin_q24: np.ndarray,
    *,
    lw_refs: dict[str, int] | None = None,
    cos_ref: int | None = None,
    neg_sin_ref: int | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Full backward pass for one pre-norm GQA layer routed through Q16.16 Nock/Vulkan jets."""
    if cfg.mlp_act != "silu":
        raise NotImplementedError(f"Backward currently supports mlp_act='silu', got {cfg.mlp_act!r}")

    refs = lw_refs or {}
    seq_len = int(d_hidden_out.shape[0])
    inv_sqrt_q16 = int(round((1.0 / math.sqrt(cfg.head_dim)) * Q_ONE))
    d_hidden_out_c = np.ascontiguousarray(d_hidden_out, dtype="<i4")

    # --- MLP backward ---
    d_mlp_down = d_hidden_out_c
    d_mlp_gated = nock_matmul(arena, ev, d_mlp_down, np.ascontiguousarray(lw["w_down"].T))
    d_w_down = nock_matmul(arena, ev, np.ascontiguousarray(cache["mlp_gated"].T), d_mlp_down)

    d_mlp_act = nock_mul(arena, ev, d_mlp_gated, cache["mlp_up"])
    d_mlp_up = nock_mul(arena, ev, d_mlp_gated, cache["mlp_act"])
    d_mlp_gate = nock_silu_bwd(arena, ev, cache["mlp_gate"], d_mlp_act)

    mlp_in_t = np.ascontiguousarray(cache["mlp_in"].T)
    d_w_gate = nock_matmul(arena, ev, mlp_in_t, d_mlp_gate)
    d_w_up = nock_matmul(arena, ev, mlp_in_t, d_mlp_up)

    d_mlp_in_g = nock_matmul(arena, ev, d_mlp_gate, np.ascontiguousarray(lw["w_gate"].T))
    d_mlp_in_u = nock_matmul(arena, ev, d_mlp_up, np.ascontiguousarray(lw["w_up"].T))
    d_mlp_in = nock_add(arena, ev, d_mlp_in_g, d_mlp_in_u)

    d_hidden_mid_branch, d_mlp_norm_g = nock_rmsnorm_bwd(
        arena,
        ev,
        cache["hidden_mid"],
        lw["mlp_norm_g"],
        d_mlp_in,
        eps_q32=cfg.eps_q32,
        gamma_ref=refs.get("mlp_norm_g"),
    )
    d_hidden_mid = nock_add(arena, ev, d_hidden_out_c, d_hidden_mid_branch)

    # --- Attention backward ---
    d_wo = nock_matmul(arena, ev, np.ascontiguousarray(cache["ctx"].T), d_hidden_mid)
    d_ctx = nock_matmul(arena, ev, d_hidden_mid, np.ascontiguousarray(lw["wo"].T))
    d_ctx_mh = reshape_to_heads(d_ctx, seq_len, cfg.n_heads, cfg.head_dim)

    probs = cache["probs"]
    v_exp = cache["v_exp"]
    k_exp = cache["k_exp"]
    q_rot = cache["q_rot"]

    d_probs = np.empty((cfg.n_heads, seq_len, seq_len), dtype="<i4")
    d_v_exp = np.empty((cfg.n_heads, seq_len, cfg.head_dim), dtype="<i4")
    for h in range(cfg.n_heads):
        d_probs[h] = nock_matmul(arena, ev, d_ctx_mh[h], np.ascontiguousarray(v_exp[h].T))
        d_v_exp[h] = nock_matmul(arena, ev, np.ascontiguousarray(probs[h].T), d_ctx_mh[h])

    d_scores = nock_softmax_bwd(
        arena,
        ev,
        probs.reshape(cfg.n_heads * seq_len, seq_len),
        d_probs.reshape(cfg.n_heads * seq_len, seq_len),
    ).reshape(cfg.n_heads, seq_len, seq_len)
    d_scores[:, cache["mask"]] = np.int32(0)

    scale_mat = np.full((seq_len, seq_len), inv_sqrt_q16, dtype="<i4")
    d_q_rot = np.empty((cfg.n_heads, seq_len, cfg.head_dim), dtype="<i4")
    d_k_exp = np.empty((cfg.n_heads, seq_len, cfg.head_dim), dtype="<i4")
    for h in range(cfg.n_heads):
        d_s_scaled = nock_mul(arena, ev, d_scores[h], scale_mat)
        d_q_rot[h] = nock_matmul(arena, ev, d_s_scaled, k_exp[h])
        d_k_exp[h] = nock_matmul(arena, ev, np.ascontiguousarray(d_s_scaled.T), q_rot[h])

    # GQA head reduction back to n_kv_heads
    d_k_rot = _reduce_gqa_heads_q16(arena, ev, d_k_exp, cfg.n_kv_heads)
    d_v_new = _reduce_gqa_heads_q16(arena, ev, d_v_exp, cfg.n_kv_heads)

    # RoPE backward = exact rotation transpose via (cos_q24, -sin_q24)
    d_q_mh = nock_rope(
        arena,
        ev,
        d_q_rot,
        cos_q24,
        neg_sin_q24,
        pos_offset=0,
        cos_ref=cos_ref,
        sin_ref=neg_sin_ref,
    )
    d_k_new = nock_rope(
        arena,
        ev,
        d_k_rot,
        cos_q24,
        neg_sin_q24,
        pos_offset=0,
        cos_ref=cos_ref,
        sin_ref=neg_sin_ref,
    )

    # Q/K/V projection backward
    d_q_flat = reshape_from_heads(d_q_mh, seq_len)
    d_k_flat = reshape_from_heads(d_k_new, seq_len)
    d_v_flat = reshape_from_heads(d_v_new, seq_len)

    x_norm_t = np.ascontiguousarray(cache["x_norm"].T)
    d_wq = nock_matmul(arena, ev, x_norm_t, d_q_flat)
    d_wk = nock_matmul(arena, ev, x_norm_t, d_k_flat)
    d_wv = nock_matmul(arena, ev, x_norm_t, d_v_flat)

    d_x_q = nock_matmul(arena, ev, d_q_flat, np.ascontiguousarray(lw["wq"].T))
    d_x_k = nock_matmul(arena, ev, d_k_flat, np.ascontiguousarray(lw["wk"].T))
    d_x_v = nock_matmul(arena, ev, d_v_flat, np.ascontiguousarray(lw["wv"].T))
    d_x_norm = nock_add(arena, ev, nock_add(arena, ev, d_x_q, d_x_k), d_x_v)

    d_hidden_branch, d_attn_norm_g = nock_rmsnorm_bwd(
        arena,
        ev,
        cache["hidden_in"],
        lw["attn_norm_g"],
        d_x_norm,
        eps_q32=cfg.eps_q32,
        gamma_ref=refs.get("attn_norm_g"),
    )
    d_hidden_in = nock_add(arena, ev, d_hidden_mid, d_hidden_branch)

    layer_grads: dict[str, np.ndarray] = {
        "attn_norm_g": d_attn_norm_g,
        "wq": d_wq,
        "wk": d_wk,
        "wv": d_wv,
        "wo": d_wo,
        "mlp_norm_g": d_mlp_norm_g,
        "w_gate": d_w_gate,
        "w_up": d_w_up,
        "w_down": d_w_down,
    }
    if "bq" in lw:
        layer_grads["bq"] = _sum_rows_q16(arena, ev, d_q_flat)
    if "bk" in lw:
        layer_grads["bk"] = _sum_rows_q16(arena, ev, d_k_flat)
    if "bv" in lw:
        layer_grads["bv"] = _sum_rows_q16(arena, ev, d_v_flat)

    return d_hidden_in, layer_grads


# =============================================================================
# Full Multi-Layer Q16.16 Training Runtime
# =============================================================================


class Q16GQATrainRuntime:
    """Multi-layer Q16.16 GQA training runtime managing all 11 forward/backward Nock jets."""

    def __init__(
        self,
        cfg: DecoderConfig,
        weights: dict[str, Any],
        device_idx: int | None,
        spv_bundle: dict[str, np.ndarray] | None = None,
        *,
        cache_gpu_weights: bool = True,
    ) -> None:
        cfg.validate()
        self.cfg = cfg
        self.weights = weights
        self.device_idx = device_idx
        self.jets: list[Any] = []

        self._w_vocab = _resolve_w_vocab_q16(cfg, weights)
        self._neg_sin_q24 = np.ascontiguousarray(
            (-weights["sin_q24"].astype(np.int64)).astype("<i4")
        )

        weight_elems = (
            sum(int(v.size) for lw in weights["layers"] for v in lw.values())
            + int(weights["final_norm_g"].size)
            + int(self._w_vocab.size)
            + int(weights["cos_q24"].size)
            + int(weights["sin_q24"].size) * 2
        )
        weight_limbs = (weight_elems + 1) // 2 + 1024
        act_headroom = max(65536, cfg.max_seq_len * max(cfg.d_model, cfg.d_ff) * 4)
        self.arena = NockArena(
            initial_slots=max(4096, cfg.num_layers * 512),
            initial_limbs=weight_limbs + act_headroom,
        )
        self.ev = NockEvaluator(self.arena)

        self._layer_weight_refs: list[dict[str, int]] = []
        self._pack_weights_into_arena()

        spv = spv_bundle or {}
        cache_limit = self._weight_checkpoint[0] if cache_gpu_weights else None
        try:
            jet_specs = [
                (
                    JET_TAG_MATMUL,
                    make_matmul_jet(
                        device_idx=device_idx,
                        spv_words=spv.get("matmul"),
                        gemv_spv_words=spv.get("matmul_gemv"),
                        cache_b_below_ref=cache_limit,
                    ),
                ),
                (JET_TAG_SOFTMAX, make_softmax_jet(device_idx=device_idx, spv_words=spv.get("softmax"))),
                (JET_TAG_RMSNORM, make_rmsnorm_jet(device_idx=device_idx, spv_words=spv.get("rmsnorm"))),
                (JET_TAG_ADD, make_add_jet(device_idx=device_idx, spv_words=spv.get("add"))),
                (JET_TAG_MUL, make_mul_jet(device_idx=device_idx, spv_words=spv.get("mul"))),
                (JET_TAG_SILU, make_silu_jet(device_idx=device_idx, spv_words=spv.get("silu"))),
                (JET_TAG_GELU, make_gelu_jet(device_idx=device_idx, spv_words=spv.get("gelu"))),
                (
                    JET_TAG_ROPE,
                    make_rope_jet(
                        device_idx=device_idx,
                        spv_words=spv.get("rope"),
                        layout=cfg.rope_layout,
                    ),
                ),
                (JET_TAG_SILU_BWD, make_silu_bwd_jet(device_idx=device_idx, spv_words=spv.get("silu_bwd"))),
                (
                    JET_TAG_SOFTMAX_BWD,
                    make_softmax_bwd_jet(device_idx=device_idx, spv_words=spv.get("softmax_bwd")),
                ),
                (
                    JET_TAG_RMSNORM_BWD,
                    make_rmsnorm_bwd_jet(
                        device_idx=device_idx,
                        dx_spv_words=spv.get("rmsnorm_bwd_dx"),
                        dgamma_spv_words=spv.get("rmsnorm_bwd_dgamma"),
                    ),
                ),
            ]
            for tag, jet_fn in jet_specs:
                self.jets.append(jet_fn)
                self.ev.register_jet(tag, jet_fn)
        except Exception:
            self.close()
            raise

    def _pack_weights_into_arena(self) -> None:
        self.arena.restore((0, 0))
        self._w_vocab = _resolve_w_vocab_q16(self.cfg, self.weights)
        self._layer_weight_refs = [
            {k: self.arena.atom_from_i32_array(v) for k, v in lw.items()}
            for lw in self.weights["layers"]
        ]
        self._final_norm_g_ref = self.arena.atom_from_i32_array(self.weights["final_norm_g"])
        self._w_vocab_ref = self.arena.atom_from_i32_array(self._w_vocab)
        self._cos_ref = self.arena.atom_from_i32_array(self.weights["cos_q24"])
        self._sin_ref = self.arena.atom_from_i32_array(self.weights["sin_q24"])
        self._neg_sin_ref = self.arena.atom_from_i32_array(self._neg_sin_q24)
        self._weight_checkpoint = self.arena.checkpoint()

    def sync_weights(self) -> None:
        """Re-packs mutated Q16.16 weights into NockArena and clears cached GPU weight buffers."""
        self._pack_weights_into_arena()
        if self.jets:
            mm_ctx = getattr(self.jets[0], "vk_ctx", None)
            if mm_ctx is not None and hasattr(mm_ctx, "clear_b_cache"):
                mm_ctx.clear_b_cache()

    def close(self) -> None:
        for jet_fn in self.jets:
            vk_ctx = getattr(jet_fn, "vk_ctx", None)
            if vk_ctx is not None:
                vk_ctx.close()
        self.jets.clear()
        self.ev.jets.clear()

    def forward_backward(
        self,
        input_tokens: list[int],
        target_tokens: list[int],
        *,
        grad_scale_shift: int = 4,
    ) -> tuple[float, float, np.ndarray, dict[str, Any], dict[str, str]]:
        """Runs full forward + cross-entropy + backward pass.

        Returns (loss_f64, ppl_f64, logits_q16, grads_q16, grad_hashes).
        """
        cfg = self.cfg
        w = self.weights
        seq_len = len(input_tokens)
        if seq_len == 0 or len(target_tokens) != seq_len:
            raise ValueError("input_tokens and target_tokens must be non-empty and equal length")

        arena = self.arena
        ev = self.ev
        arena.restore(self._weight_checkpoint)

        try:
            # --- Forward ---
            tok_emb = w["tok_emb"]
            hidden = np.zeros((seq_len, cfg.d_model), dtype="<i4")
            for pos, tid in enumerate(input_tokens):
                if tid < 0 or tid >= cfg.vocab_size:
                    raise IndexError(f"Token id {tid} out of range for vocab {cfg.vocab_size}")
                hidden[pos] = tok_emb[tid]

            layer_caches: list[dict[str, Any]] = []
            for l_idx, lw in enumerate(w["layers"]):
                hidden, cache = forward_gqa_layer_train_q16(
                    arena=arena,
                    ev=ev,
                    hidden=hidden,
                    lw=lw,
                    cfg=cfg,
                    cos_q24=w["cos_q24"],
                    sin_q24=w["sin_q24"],
                    lw_refs=self._layer_weight_refs[l_idx],
                    cos_ref=self._cos_ref,
                    sin_ref=self._sin_ref,
                )
                layer_caches.append(cache)

            pre_final_norm = hidden
            final_norm = nock_rmsnorm(
                arena,
                ev,
                pre_final_norm,
                gamma=w["final_norm_g"],
                eps_q32=cfg.eps_q32,
                gamma_ref=self._final_norm_g_ref,
            )
            logits = nock_matmul(arena, ev, final_norm, self._w_vocab, b_ref=self._w_vocab_ref)

            # --- Loss & d_logits ---
            loss_f64, ppl_f64, d_logits = cross_entropy_dlogits_q16(
                arena, ev, logits, target_tokens, grad_scale_shift=grad_scale_shift
            )

            # --- Backward: vocab projection & final RMSNorm ---
            d_w_vocab = nock_matmul(arena, ev, np.ascontiguousarray(final_norm.T), d_logits)
            d_final_norm = nock_matmul(arena, ev, d_logits, np.ascontiguousarray(self._w_vocab.T))
            d_hidden, d_final_norm_g = nock_rmsnorm_bwd(
                arena,
                ev,
                pre_final_norm,
                w["final_norm_g"],
                d_final_norm,
                eps_q32=cfg.eps_q32,
                gamma_ref=self._final_norm_g_ref,
            )

            # --- Backward: transformer layers in reverse order ---
            layer_grads: list[dict[str, np.ndarray]] = [None] * cfg.num_layers  # type: ignore[list-item]
            for l_idx in range(cfg.num_layers - 1, -1, -1):
                d_hidden, lg = backward_gqa_layer_q16(
                    arena=arena,
                    ev=ev,
                    d_hidden_out=d_hidden,
                    cache=layer_caches[l_idx],
                    lw=w["layers"][l_idx],
                    cfg=cfg,
                    cos_q24=w["cos_q24"],
                    neg_sin_q24=self._neg_sin_q24,
                    lw_refs=self._layer_weight_refs[l_idx],
                    cos_ref=self._cos_ref,
                    neg_sin_ref=self._neg_sin_ref,
                )
                layer_grads[l_idx] = lg

            # --- Backward: deterministic embedding scatter-add (+ tied vocab grad) ---
            d_tok_emb = np.zeros((cfg.vocab_size, cfg.d_model), dtype="<i4")
            for pos, tid in enumerate(input_tokens):
                row_u32 = (
                    d_tok_emb[tid].view("<u4") + d_hidden[pos].view("<u4")
                ).astype("<u4")
                d_tok_emb[tid] = row_u32.view("<i4")
            if cfg.tie_word_embeddings:
                d_tok_emb = nock_add(
                    arena, ev, d_tok_emb, np.ascontiguousarray(d_w_vocab.T, dtype="<i4")
                )

            grads: dict[str, Any] = {
                "tok_emb": d_tok_emb,
                "layers": layer_grads,
                "final_norm_g": d_final_norm_g,
            }
            if not cfg.tie_word_embeddings:
                grads["w_vocab"] = d_w_vocab

            grad_hashes: dict[str, str] = {
                "logits": _tensor_hash(logits),
                "tok_emb": _tensor_hash(d_tok_emb),
                "final_norm_g": _tensor_hash(d_final_norm_g),
            }
            if not cfg.tie_word_embeddings:
                grad_hashes["w_vocab"] = _tensor_hash(d_w_vocab)
            for l_idx, lg in enumerate(layer_grads):
                for k, arr in lg.items():
                    grad_hashes[f"layer_{l_idx}.{k}"] = _tensor_hash(arr)

            return loss_f64, ppl_f64, logits, grads, grad_hashes
        finally:
            arena.restore(self._weight_checkpoint)

    def forward_eval_loss(
        self, input_tokens: list[int], target_tokens: list[int]
    ) -> float:
        """Forward-only cross-entropy loss in float64 from Q16.16 logits (no backward pass)."""
        cfg = self.cfg
        w = self.weights
        seq_len = len(input_tokens)
        arena = self.arena
        ev = self.ev
        arena.restore(self._weight_checkpoint)
        try:
            tok_emb = w["tok_emb"]
            hidden = np.zeros((seq_len, cfg.d_model), dtype="<i4")
            for pos, tid in enumerate(input_tokens):
                hidden[pos] = tok_emb[tid]
            for l_idx, lw in enumerate(w["layers"]):
                hidden, _ = forward_gqa_layer_train_q16(
                    arena=arena,
                    ev=ev,
                    hidden=hidden,
                    lw=lw,
                    cfg=cfg,
                    cos_q24=w["cos_q24"],
                    sin_q24=w["sin_q24"],
                    lw_refs=self._layer_weight_refs[l_idx],
                    cos_ref=self._cos_ref,
                    sin_ref=self._sin_ref,
                )
            final_norm = nock_rmsnorm(
                arena,
                ev,
                hidden,
                gamma=w["final_norm_g"],
                eps_q32=cfg.eps_q32,
                gamma_ref=self._final_norm_g_ref,
            )
            logits = nock_matmul(arena, ev, final_norm, self._w_vocab, b_ref=self._w_vocab_ref)
            logits_f = dequantize_q16(logits)
            shifted = logits_f - np.max(logits_f, axis=-1, keepdims=True)
            log_p = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
            return float(-np.mean([log_p[t, tgt] for t, tgt in enumerate(target_tokens)]))
        finally:
            arena.restore(self._weight_checkpoint)


# =============================================================================
# Float64 Analytical Reference Trainer (unscaled gradients, grad_scale_shift=0)
# =============================================================================


def _f64_rmsnorm_bwd(
    x: np.ndarray, gamma: np.ndarray, dy: np.ndarray, eps_q32: int
) -> tuple[np.ndarray, np.ndarray]:
    eps = eps_q32 / float(1 << 32)
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    xhat = x / rms
    u = dy * gamma
    c_mean = np.mean(u * xhat, axis=-1, keepdims=True)
    dx = (u - xhat * c_mean) / rms
    dgamma = np.sum(dy * xhat, axis=0)
    return dx, dgamma


def _f64_rope_bwd(
    dy: np.ndarray, *, base: float = 10000.0, layout: str = "adjacent"
) -> np.ndarray:
    """Exact transpose of _f64_rope (rotates by -theta)."""
    _, seq_len, head_dim = dy.shape
    half = head_dim // 2
    positions = np.arange(seq_len, dtype=np.float64)[:, None]
    inv_freq = 1.0 / (base ** (2.0 * np.arange(half, dtype=np.float64) / head_dim))
    angles = positions * inv_freq[None, :]
    cos = np.cos(angles)[None, :, :]
    sin = np.sin(angles)[None, :, :]
    out = np.empty_like(dy)
    if layout == "adjacent":
        y0 = dy[:, :, 0::2]
        y1 = dy[:, :, 1::2]
        out[:, :, 0::2] = y0 * cos + y1 * sin
        out[:, :, 1::2] = -y0 * sin + y1 * cos
    else:
        y0 = dy[:, :, :half]
        y1 = dy[:, :, half:]
        out[:, :, :half] = y0 * cos + y1 * sin
        out[:, :, half:] = -y0 * sin + y1 * cos
    return out


class Float64GQATrainer:
    """Exact float64 analytical forward + backward reference mirroring Q16GQATrainRuntime."""

    def __init__(self, cfg: DecoderConfig, weights: dict[str, Any]) -> None:
        cfg.validate()
        self.cfg = cfg
        self.tok_emb = dequantize_q16(weights["tok_emb"])
        self.final_norm_g = dequantize_q16(weights["final_norm_g"])
        self.w_vocab = dequantize_q16(_resolve_w_vocab_q16(cfg, weights))
        self.layers = [
            {k: dequantize_q16(v) for k, v in lw.items()} for lw in weights["layers"]
        ]

    def forward_loss(self, input_tokens: list[int], target_tokens: list[int]) -> float:
        loss, _, _ = self.forward_backward(input_tokens, target_tokens)
        return loss

    def forward_backward(
        self, input_tokens: list[int], target_tokens: list[int]
    ) -> tuple[float, np.ndarray, dict[str, Any]]:
        cfg = self.cfg
        seq_len = len(input_tokens)
        inv_sqrt_d = 1.0 / math.sqrt(cfg.head_dim)
        w_vocab = self.tok_emb.T if cfg.tie_word_embeddings else self.w_vocab

        # --- Forward ---
        hidden = self.tok_emb[input_tokens].copy()
        caches: list[dict[str, Any]] = []
        for lw in self.layers:
            hidden_in = hidden
            x_norm = _f64_rmsnorm(hidden_in, lw["attn_norm_g"], cfg.eps_q32)
            q_flat = x_norm @ lw["wq"]
            if "bq" in lw:
                q_flat = q_flat + lw["bq"]
            k_flat = x_norm @ lw["wk"]
            if "bk" in lw:
                k_flat = k_flat + lw["bk"]
            v_flat = x_norm @ lw["wv"]
            if "bv" in lw:
                v_flat = v_flat + lw["bv"]

            q_mh = reshape_to_heads(q_flat, seq_len, cfg.n_heads, cfg.head_dim)
            k_new = reshape_to_heads(k_flat, seq_len, cfg.n_kv_heads, cfg.head_dim)
            v_new = reshape_to_heads(v_flat, seq_len, cfg.n_kv_heads, cfg.head_dim)

            q_rot = _f64_rope(q_mh, pos_offset=0, base=cfg.rope_theta, layout=cfg.rope_layout)
            k_rot = _f64_rope(k_new, pos_offset=0, base=cfg.rope_theta, layout=cfg.rope_layout)
            k_exp = expand_kv_heads(k_rot, cfg.n_heads)
            v_exp = expand_kv_heads(v_new, cfg.n_heads)

            mask = build_causal_mask(seq_len, seq_len, pos_offset=0)
            scores = np.empty((cfg.n_heads, seq_len, seq_len), dtype=np.float64)
            for h in range(cfg.n_heads):
                scores[h] = (q_rot[h] @ k_exp[h].T) * inv_sqrt_d
            scores[:, mask] = CAUSAL_MASK_VAL_F64

            probs = _f64_softmax(scores.reshape(cfg.n_heads * seq_len, seq_len)).reshape(
                cfg.n_heads, seq_len, seq_len
            )
            ctx_mh = np.empty((cfg.n_heads, seq_len, cfg.head_dim), dtype=np.float64)
            for h in range(cfg.n_heads):
                ctx_mh[h] = probs[h] @ v_exp[h]
            ctx = reshape_from_heads(ctx_mh, seq_len)
            hidden_mid = hidden_in + (ctx @ lw["wo"])

            mlp_in = _f64_rmsnorm(hidden_mid, lw["mlp_norm_g"], cfg.eps_q32)
            mlp_gate = mlp_in @ lw["w_gate"]
            mlp_up = mlp_in @ lw["w_up"]
            mlp_act = _f64_activation(mlp_gate, cfg.mlp_act)
            mlp_gated = mlp_act * mlp_up
            hidden = hidden_mid + (mlp_gated @ lw["w_down"])

            caches.append(
                {
                    "hidden_in": hidden_in,
                    "x_norm": x_norm,
                    "q_rot": q_rot,
                    "k_exp": k_exp,
                    "v_exp": v_exp,
                    "probs": probs,
                    "ctx": ctx,
                    "hidden_mid": hidden_mid,
                    "mlp_in": mlp_in,
                    "mlp_gate": mlp_gate,
                    "mlp_up": mlp_up,
                    "mlp_act": mlp_act,
                    "mlp_gated": mlp_gated,
                    "mask": mask,
                }
            )

        pre_final = hidden
        final_norm = _f64_rmsnorm(pre_final, self.final_norm_g, cfg.eps_q32)
        logits = final_norm @ w_vocab

        # Cross-entropy loss + d_logits
        probs_v = _f64_softmax(logits)
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        log_p = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
        loss = float(-np.mean([log_p[t, tgt] for t, tgt in enumerate(target_tokens)]))

        d_logits = probs_v.copy()
        for t, tgt in enumerate(target_tokens):
            d_logits[t, tgt] -= 1.0
        d_logits /= float(seq_len)

        # --- Backward ---
        d_w_vocab = final_norm.T @ d_logits
        d_final_norm = d_logits @ w_vocab.T
        d_hidden, d_final_norm_g = _f64_rmsnorm_bwd(
            pre_final, self.final_norm_g, d_final_norm, cfg.eps_q32
        )

        layer_grads: list[dict[str, np.ndarray]] = [None] * cfg.num_layers  # type: ignore[list-item]
        for l_idx in range(cfg.num_layers - 1, -1, -1):
            lw = self.layers[l_idx]
            c = caches[l_idx]

            d_mlp_gated = d_hidden @ lw["w_down"].T
            d_w_down = c["mlp_gated"].T @ d_hidden
            d_mlp_act = d_mlp_gated * c["mlp_up"]
            d_mlp_up = d_mlp_gated * c["mlp_act"]

            s = 1.0 / (1.0 + np.exp(-np.clip(c["mlp_gate"], -60.0, 60.0)))
            d_mlp_gate = d_mlp_act * (s * (1.0 + c["mlp_gate"] * (1.0 - s)))

            d_w_gate = c["mlp_in"].T @ d_mlp_gate
            d_w_up = c["mlp_in"].T @ d_mlp_up
            d_mlp_in = (d_mlp_gate @ lw["w_gate"].T) + (d_mlp_up @ lw["w_up"].T)
            d_mid_br, d_mlp_norm_g = _f64_rmsnorm_bwd(
                c["hidden_mid"], lw["mlp_norm_g"], d_mlp_in, cfg.eps_q32
            )
            d_hidden_mid = d_hidden + d_mid_br

            d_wo = c["ctx"].T @ d_hidden_mid
            d_ctx = d_hidden_mid @ lw["wo"].T
            d_ctx_mh = reshape_to_heads(d_ctx, seq_len, cfg.n_heads, cfg.head_dim)

            d_probs = np.empty((cfg.n_heads, seq_len, seq_len), dtype=np.float64)
            d_v_exp = np.empty((cfg.n_heads, seq_len, cfg.head_dim), dtype=np.float64)
            for h in range(cfg.n_heads):
                d_probs[h] = d_ctx_mh[h] @ c["v_exp"][h].T
                d_v_exp[h] = c["probs"][h].T @ d_ctx_mh[h]

            dot = np.sum(c["probs"] * d_probs, axis=-1, keepdims=True)
            d_scores = c["probs"] * (d_probs - dot)
            d_scores[:, c["mask"]] = 0.0
            d_scores_scaled = d_scores * inv_sqrt_d

            d_q_rot = np.empty((cfg.n_heads, seq_len, cfg.head_dim), dtype=np.float64)
            d_k_exp = np.empty((cfg.n_heads, seq_len, cfg.head_dim), dtype=np.float64)
            for h in range(cfg.n_heads):
                d_q_rot[h] = d_scores_scaled[h] @ c["k_exp"][h]
                d_k_exp[h] = d_scores_scaled[h].T @ c["q_rot"][h]

            group_size = cfg.group_size
            d_k_rot = d_k_exp.reshape(cfg.n_kv_heads, group_size, seq_len, cfg.head_dim).sum(axis=1)
            d_v_new = d_v_exp.reshape(cfg.n_kv_heads, group_size, seq_len, cfg.head_dim).sum(axis=1)

            d_q_mh = _f64_rope_bwd(d_q_rot, base=cfg.rope_theta, layout=cfg.rope_layout)
            d_k_new = _f64_rope_bwd(d_k_rot, base=cfg.rope_theta, layout=cfg.rope_layout)

            d_q_flat = reshape_from_heads(d_q_mh, seq_len)
            d_k_flat = reshape_from_heads(d_k_new, seq_len)
            d_v_flat = reshape_from_heads(d_v_new, seq_len)

            d_wq = c["x_norm"].T @ d_q_flat
            d_wk = c["x_norm"].T @ d_k_flat
            d_wv = c["x_norm"].T @ d_v_flat
            d_x_norm = (d_q_flat @ lw["wq"].T) + (d_k_flat @ lw["wk"].T) + (d_v_flat @ lw["wv"].T)

            d_in_br, d_attn_norm_g = _f64_rmsnorm_bwd(
                c["hidden_in"], lw["attn_norm_g"], d_x_norm, cfg.eps_q32
            )
            d_hidden = d_hidden_mid + d_in_br

            lg: dict[str, np.ndarray] = {
                "attn_norm_g": d_attn_norm_g,
                "wq": d_wq,
                "wk": d_wk,
                "wv": d_wv,
                "wo": d_wo,
                "mlp_norm_g": d_mlp_norm_g,
                "w_gate": d_w_gate,
                "w_up": d_w_up,
                "w_down": d_w_down,
            }
            if "bq" in lw:
                lg["bq"] = np.sum(d_q_flat, axis=0)
            if "bk" in lw:
                lg["bk"] = np.sum(d_k_flat, axis=0)
            if "bv" in lw:
                lg["bv"] = np.sum(d_v_flat, axis=0)
            layer_grads[l_idx] = lg

        d_tok_emb = np.zeros_like(self.tok_emb)
        for pos, tid in enumerate(input_tokens):
            d_tok_emb[tid] += d_hidden[pos]
        if cfg.tie_word_embeddings:
            d_tok_emb += d_w_vocab.T

        grads: dict[str, Any] = {
            "tok_emb": d_tok_emb,
            "layers": layer_grads,
            "final_norm_g": d_final_norm_g,
        }
        if not cfg.tie_word_embeddings:
            grads["w_vocab"] = d_w_vocab
        return loss, logits, grads


__all__ = [
    "Float64GQATrainer",
    "Q16GQATrainRuntime",
    "backward_gqa_layer_q16",
    "cross_entropy_dlogits_q16",
    "emit_all_train_spv",
    "forward_gqa_layer_train_q16",
    "nock_rmsnorm_bwd",
    "nock_silu_bwd",
    "nock_softmax_bwd",
]

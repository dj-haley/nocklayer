from __future__ import annotations

import math
import numpy as np

from decoder_1block_parity import (
    CAUSAL_MASK_VAL_F64,
    CAUSAL_MASK_VAL_Q16,
    Q_ONE,
    _f64_activation,
    _f64_rmsnorm,
    _f64_rope,
    _f64_softmax,
    nock_activation,
    nock_add,
    nock_matmul,
    nock_mul,
    nock_rmsnorm,
    nock_rope,
    nock_softmax,
)
from kv_cache_gqa import (
    DecoderConfig,
    KVCache,
    build_causal_mask,
    expand_kv_heads,
    reshape_from_heads,
    reshape_to_heads,
)
from nock_matmul_jet import NockArena, NockEvaluator


def _add_bias_q16(
    arena: NockArena,
    ev: NockEvaluator,
    x_2d: np.ndarray,
    bias_1d: np.ndarray,
    bias_ref: int | None,
) -> np.ndarray:
    """Adds a 1D Q16.16 bias to a 2D (q_len, dim) tensor via nock_add.

    Reuses the pre-packed arena ref directly when q_len == 1 (decode), or broadcasts across rows.
    """
    if x_2d.shape[0] == 1 and bias_ref is not None:
        return nock_add(arena, ev, x_2d, bias_1d.reshape(1, -1), b_ref=bias_ref)
    b_2d = np.ascontiguousarray(np.broadcast_to(bias_1d[None, :], x_2d.shape), dtype="<i4")
    return nock_add(arena, ev, x_2d, b_2d)


def forward_gqa_layer_q16(
    arena: NockArena,
    ev: NockEvaluator,
    hidden: np.ndarray,
    lw: dict[str, np.ndarray],
    kv_cache: KVCache,
    layer_idx: int,
    cfg: DecoderConfig,
    cos_q24: np.ndarray,
    sin_q24: np.ndarray,
    pos_offset: int,
    *,
    lw_refs: dict[str, int] | None = None,
    cos_ref: int | None = None,
    sin_ref: int | None = None,
) -> np.ndarray:
    """Single pre-norm GQA decoder layer routed through verified Q16.16 Nock/Vulkan jets."""
    q_len = int(hidden.shape[0])
    inv_sqrt_q16 = int(round((1.0 / math.sqrt(cfg.head_dim)) * Q_ONE))
    refs = lw_refs or {}

    # --- Attention sub-block ---
    x_norm = nock_rmsnorm(
        arena,
        ev,
        hidden,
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

    q_mh = reshape_to_heads(q_flat, q_len, cfg.n_heads, cfg.head_dim)
    k_new = reshape_to_heads(k_flat, q_len, cfg.n_kv_heads, cfg.head_dim)
    v_new = reshape_to_heads(v_flat, q_len, cfg.n_kv_heads, cfg.head_dim)

    q_rot = nock_rope(
        arena, ev, q_mh, cos_q24, sin_q24, pos_offset=pos_offset, cos_ref=cos_ref, sin_ref=sin_ref
    )
    k_rot = nock_rope(
        arena, ev, k_new, cos_q24, sin_q24, pos_offset=pos_offset, cos_ref=cos_ref, sin_ref=sin_ref
    )
    k_full, v_full = kv_cache.append(layer_idx, k_rot, v_new)
    kv_len = int(k_full.shape[1])

    k_exp = expand_kv_heads(k_full, cfg.n_heads)
    v_exp = expand_kv_heads(v_full, cfg.n_heads)

    scale_mat = np.full((q_len, kv_len), inv_sqrt_q16, dtype="<i4")
    mask = build_causal_mask(q_len, kv_len, pos_offset)
    scores = np.empty((cfg.n_heads, q_len, kv_len), dtype="<i4")
    for h in range(cfg.n_heads):
        raw_s = nock_matmul(arena, ev, q_rot[h], k_exp[h].T)
        scores[h] = nock_mul(arena, ev, raw_s, scale_mat)
    scores[:, mask] = np.int32(CAUSAL_MASK_VAL_Q16)

    probs = nock_softmax(arena, ev, scores.reshape(cfg.n_heads * q_len, kv_len)).reshape(
        cfg.n_heads, q_len, kv_len
    )

    ctx_mh = np.empty((cfg.n_heads, q_len, cfg.head_dim), dtype="<i4")
    for h in range(cfg.n_heads):
        ctx_mh[h] = nock_matmul(arena, ev, probs[h], v_exp[h])
    ctx = reshape_from_heads(ctx_mh, q_len)
    attn_out = nock_matmul(arena, ev, ctx, lw["wo"], b_ref=refs.get("wo"))
    hidden = nock_add(arena, ev, hidden, attn_out)

    # --- Gated MLP sub-block (SwiGLU / GeGLU) ---
    mlp_in = nock_rmsnorm(
        arena,
        ev,
        hidden,
        gamma=lw["mlp_norm_g"],
        eps_q32=cfg.eps_q32,
        gamma_ref=refs.get("mlp_norm_g"),
    )
    mlp_gate = nock_matmul(arena, ev, mlp_in, lw["w_gate"], b_ref=refs.get("w_gate"))
    mlp_up = nock_matmul(arena, ev, mlp_in, lw["w_up"], b_ref=refs.get("w_up"))
    mlp_act = nock_activation(arena, ev, mlp_gate, cfg.mlp_act)
    mlp_gated = nock_mul(arena, ev, mlp_act, mlp_up)
    mlp_down = nock_matmul(arena, ev, mlp_gated, lw["w_down"], b_ref=refs.get("w_down"))
    return nock_add(arena, ev, hidden, mlp_down)


def forward_gqa_layer_f64(
    hidden: np.ndarray,
    lw: dict[str, np.ndarray],
    kv_cache: KVCache,
    layer_idx: int,
    cfg: DecoderConfig,
    pos_offset: int,
) -> np.ndarray:
    """Single pre-norm GQA decoder layer in float64 (reference for error telemetry)."""
    q_len = int(hidden.shape[0])
    inv_sqrt_d = 1.0 / math.sqrt(cfg.head_dim)

    x_norm = _f64_rmsnorm(hidden, lw["attn_norm_g"], cfg.eps_q32)
    q_flat = x_norm @ lw["wq"]
    if "bq" in lw:
        q_flat = q_flat + lw["bq"]
    k_flat = x_norm @ lw["wk"]
    if "bk" in lw:
        k_flat = k_flat + lw["bk"]
    v_flat = x_norm @ lw["wv"]
    if "bv" in lw:
        v_flat = v_flat + lw["bv"]

    q_mh = reshape_to_heads(q_flat, q_len, cfg.n_heads, cfg.head_dim)
    k_new = reshape_to_heads(k_flat, q_len, cfg.n_kv_heads, cfg.head_dim)
    v_new = reshape_to_heads(v_flat, q_len, cfg.n_kv_heads, cfg.head_dim)

    q_rot = _f64_rope(q_mh, pos_offset=pos_offset, base=cfg.rope_theta, layout=cfg.rope_layout)
    k_rot = _f64_rope(k_new, pos_offset=pos_offset, base=cfg.rope_theta, layout=cfg.rope_layout)
    k_full, v_full = kv_cache.append(layer_idx, k_rot, v_new)
    kv_len = int(k_full.shape[1])

    k_exp = expand_kv_heads(k_full, cfg.n_heads)
    v_exp = expand_kv_heads(v_full, cfg.n_heads)

    mask = build_causal_mask(q_len, kv_len, pos_offset)
    scores = np.empty((cfg.n_heads, q_len, kv_len), dtype=np.float64)
    for h in range(cfg.n_heads):
        scores[h] = (q_rot[h] @ k_exp[h].T) * inv_sqrt_d
    scores[:, mask] = CAUSAL_MASK_VAL_F64

    probs = _f64_softmax(scores.reshape(cfg.n_heads * q_len, kv_len)).reshape(
        cfg.n_heads, q_len, kv_len
    )
    ctx_mh = np.empty((cfg.n_heads, q_len, cfg.head_dim), dtype=np.float64)
    for h in range(cfg.n_heads):
        ctx_mh[h] = probs[h] @ v_exp[h]
    ctx = reshape_from_heads(ctx_mh, q_len)
    hidden = hidden + (ctx @ lw["wo"])

    mlp_in = _f64_rmsnorm(hidden, lw["mlp_norm_g"], cfg.eps_q32)
    gate = _f64_activation(mlp_in @ lw["w_gate"], cfg.mlp_act)
    up = mlp_in @ lw["w_up"]
    return hidden + ((gate * up) @ lw["w_down"])


__all__ = [
    "forward_gqa_layer_f64",
    "forward_gqa_layer_q16",
]

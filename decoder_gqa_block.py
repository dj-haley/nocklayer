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
) -> np.ndarray:
    """Single pre-norm GQA decoder layer routed through verified Q16.16 Nock/Vulkan jets."""
    q_len = int(hidden.shape[0])
    inv_sqrt_q16 = int(round((1.0 / math.sqrt(cfg.head_dim)) * Q_ONE))

    # --- Attention sub-block ---
    x_norm = nock_rmsnorm(arena, ev, hidden, gamma=lw["attn_norm_g"], eps_q32=cfg.eps_q32)
    q_flat = nock_matmul(arena, ev, x_norm, lw["wq"])
    k_flat = nock_matmul(arena, ev, x_norm, lw["wk"])
    v_flat = nock_matmul(arena, ev, x_norm, lw["wv"])

    q_mh = reshape_to_heads(q_flat, q_len, cfg.n_heads, cfg.head_dim)
    k_new = reshape_to_heads(k_flat, q_len, cfg.n_kv_heads, cfg.head_dim)
    v_new = reshape_to_heads(v_flat, q_len, cfg.n_kv_heads, cfg.head_dim)

    q_rot = nock_rope(arena, ev, q_mh, cos_q24, sin_q24, pos_offset=pos_offset)
    k_rot = nock_rope(arena, ev, k_new, cos_q24, sin_q24, pos_offset=pos_offset)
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
    attn_out = nock_matmul(arena, ev, ctx, lw["wo"])
    hidden = nock_add(arena, ev, hidden, attn_out)

    # --- Gated MLP sub-block (SwiGLU / GeGLU) ---
    mlp_in = nock_rmsnorm(arena, ev, hidden, gamma=lw["mlp_norm_g"], eps_q32=cfg.eps_q32)
    mlp_gate = nock_matmul(arena, ev, mlp_in, lw["w_gate"])
    mlp_up = nock_matmul(arena, ev, mlp_in, lw["w_up"])
    mlp_act = nock_activation(arena, ev, mlp_gate, cfg.mlp_act)
    mlp_gated = nock_mul(arena, ev, mlp_act, mlp_up)
    mlp_down = nock_matmul(arena, ev, mlp_gated, lw["w_down"])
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
    k_flat = x_norm @ lw["wk"]
    v_flat = x_norm @ lw["wv"]

    q_mh = reshape_to_heads(q_flat, q_len, cfg.n_heads, cfg.head_dim)
    k_new = reshape_to_heads(k_flat, q_len, cfg.n_kv_heads, cfg.head_dim)
    v_new = reshape_to_heads(v_flat, q_len, cfg.n_kv_heads, cfg.head_dim)

    q_rot = _f64_rope(q_mh, pos_offset=pos_offset)
    k_rot = _f64_rope(k_new, pos_offset=pos_offset)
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

from __future__ import annotations

from collections.abc import Callable
import numpy as np

from emit_q16_softmax_spv import (
    DELTA_CUTOFF_Q16,
    EXP2_NEG_LUT_Q24,
    EXP_MAX_K,
    LOG2E_Q30,
    Q_ONE,
    SpirvQ16SoftmaxEmitter,
)
from nock_matmul_jet import (
    NockArena,
    NockEvaluator,
    _pack_i32_array,
    _unpack_i32_atom,
)
from vk_softmax_runner import VulkanSoftmaxContext

JET_TAG_SOFTMAX: int = 0x534F4654  # "SOFT"
SoftmaxJetFn = Callable[[NockArena, int], int]

_LUT_U32 = np.asarray(EXP2_NEG_LUT_Q24, dtype=np.uint32)


def _approx_exp_neg_q24_u32(delta_u32: np.ndarray) -> np.ndarray:
    """Bit-exact integer contract for exp(-delta / 2^16) in Q0.24 (uint32)."""
    delta = np.asarray(delta_u32, dtype=np.uint32)
    out = np.zeros(delta.shape, dtype=np.uint32)
    active = delta < np.uint32(DELTA_CUTOFF_Q16)
    if not np.any(active):
        return out

    d_act = delta[active].astype(np.uint64)
    p = d_act * np.uint64(LOG2E_Q30)  # scale 2^46
    k = (p >> np.uint64(46)).astype(np.uint32)
    valid = k < np.uint32(EXP_MAX_K)
    if not np.any(valid):
        return out

    p_v = p[valid]
    k_v = k[valid]
    frac16 = ((p_v >> np.uint64(30)) & np.uint64(0xFFFF)).astype(np.uint32)
    lut_idx = frac16 >> np.uint32(8)
    sub_t = frac16 & np.uint32(0xFF)

    y0 = _LUT_U32[lut_idx]
    y1 = _LUT_U32[lut_idx + np.uint32(1)]
    y_diff = y0 - y1
    delta_y = (y_diff * sub_t + np.uint32(128)) >> np.uint32(8)
    interp = y0 - delta_y

    shifted = np.where(
        k_v == np.uint32(0),
        interp,
        (interp + (np.uint32(1) << (np.maximum(k_v, np.uint32(1)) - np.uint32(1)))) >> k_v,
    ).astype(np.uint32)

    act_vals = np.zeros(d_act.shape, dtype=np.uint32)
    act_vals[valid] = shifted
    out[active] = act_vals
    return out


def _compute_q16_softmax_cpu(x: np.ndarray) -> np.ndarray:
    """Deterministic row-wise Q16.16 softmax matching the SPIR-V compute shader bit-for-bit."""
    x_i32 = np.asarray(x, dtype="<i4")
    if x_i32.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {x_i32.shape}")
    m, n = x_i32.shape
    if m == 0 or n == 0:
        return np.zeros((m, n), dtype="<i4")

    row_max = np.max(x_i32, axis=1, keepdims=True)
    # Exact unsigned difference in [0, 2^32 - 1] without signed int32 overflow
    delta_u32 = row_max.view("<u4") - x_i32.view("<u4")
    exp_q24 = _approx_exp_neg_q24_u32(delta_u32)

    # 64-bit unsigned row sum
    sum_q24 = np.sum(exp_q24.astype(np.uint64), axis=1, keepdims=True, dtype=np.uint64)

    # Exact half-up rounded division: floor((exp_q24 * 2^16 + floor(sum_q24 / 2)) / sum_q24)
    # Note: for rows up to 2^39 elements, sum_q24 < 2^63 so (exp_q24 << 16) + (sum_q24 >> 1) < 2^64.
    num_u64 = (exp_q24.astype(np.uint64) << np.uint64(16)) + (sum_q24 >> np.uint64(1))
    quot_u32 = (num_u64 // sum_q24).astype("<u4")
    return quot_u32.view("<i4").copy()


def q16_softmax_jet(arena: NockArena, arg_ref: int) -> int:
    m_ref, r1 = arena.split_cell(arg_ref)
    n_ref, x_ref = arena.split_cell(r1)

    m = arena.atom_to_int(m_ref)
    n = arena.atom_to_int(n_ref)

    x = _unpack_i32_atom(arena, x_ref, m * n).reshape((m, n))
    out = _compute_q16_softmax_cpu(x)
    return _pack_i32_array(arena, out)


def make_softmax_jet(
    device_idx: int | None = None,
    spv_words: np.ndarray | None = None,
    local_size_x: int = 64,
) -> SoftmaxJetFn:
    """Returns a %softmax jet reusing a persistent VulkanSoftmaxContext when device_idx is set."""
    vk_ctx: VulkanSoftmaxContext | None = None
    if device_idx is not None:
        compiled_spv = (
            spv_words
            if spv_words is not None
            else SpirvQ16SoftmaxEmitter(local_size_x=local_size_x).emit()
        )
        vk_ctx = VulkanSoftmaxContext(
            spv_words=compiled_spv,
            device_idx=device_idx,
            local_size_x=local_size_x,
        )

    def _jet(arena: NockArena, arg_ref: int) -> int:
        m_ref, r1 = arena.split_cell(arg_ref)
        n_ref, x_ref = arena.split_cell(r1)

        m = arena.atom_to_int(m_ref)
        n = arena.atom_to_int(n_ref)

        x = _unpack_i32_atom(arena, x_ref, m * n).reshape((m, n))
        if vk_ctx is None:
            y = _compute_q16_softmax_cpu(x)
        else:
            y = vk_ctx.run(x)
        return _pack_i32_array(arena, y)

    _jet.vk_ctx = vk_ctx  # type: ignore[attr-defined]
    return _jet


__all__ = [
    "JET_TAG_SOFTMAX",
    "NockArena",
    "NockEvaluator",
    "Q_ONE",
    "SoftmaxJetFn",
    "_approx_exp_neg_q24_u32",
    "_compute_q16_softmax_cpu",
    "make_softmax_jet",
    "q16_softmax_jet",
]

from __future__ import annotations

from collections.abc import Callable
import numpy as np

from emit_q16_silu_bwd_spv import (
    GATE_FRAC_BITS,
    GATE_HALF,
    GATE_ONE,
    Q_HALF,
    Q_ONE,
    Q_SHIFT,
    SILU_CUTOFF_Q16,
    SILU_SIGMOID_LUT_Q24,
    SILU_SUB_BITS,
    SILU_SUB_HALF,
    SILU_SUB_MASK,
    SpirvQ16SiluBwdEmitter,
)
from nock_matmul_jet import (
    NockArena,
    NockEvaluator,
    _pack_i32_array,
    _unpack_i32_atom,
)
from vk_silu_bwd_runner import VulkanSiluBwdContext

JET_TAG_SILU_BWD: int = 0x534C4257  # "SLBW"
SiluBwdJetFn = Callable[[NockArena, int], int]

_SILU_LUT_U32 = np.asarray(SILU_SIGMOID_LUT_Q24, dtype=np.uint32)


def _compute_q16_silu_bwd_cpu(x: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Deterministic Q16.16 SiLU backward dx = dy * silu'(x) matching q16_silu_bwd.spv bit-for-bit."""
    x_i32 = np.asarray(x, dtype="<i4")
    dy_i32 = np.asarray(dy, dtype="<i4")
    if x_i32.shape != dy_i32.shape:
        raise ValueError(f"Shape mismatch: {x_i32.shape} vs {dy_i32.shape}")
    if x_i32.size == 0:
        return np.zeros(x_i32.shape, dtype="<i4")

    x_u32 = x_i32.view("<u4")
    is_neg = x_i32 < 0
    abs_x = np.where(is_neg, (np.uint32(0) - x_u32).astype(np.uint32), x_u32).astype(np.uint32)

    out = np.where(is_neg, np.int32(0), dy_i32).astype("<i4")
    in_lut = abs_x < np.uint32(SILU_CUTOFF_Q16)
    if not np.any(in_lut):
        return out

    ax = abs_x[in_lut]
    neg_m = is_neg[in_lut]
    dy_m = dy_i32[in_lut]

    idx = ax >> np.uint32(SILU_SUB_BITS)
    sub_t = ax & np.uint32(SILU_SUB_MASK)
    y0 = _SILU_LUT_U32[idx]
    y1 = _SILU_LUT_U32[idx + np.uint32(1)]
    s_pos = y0 + (((y1 - y0) * sub_t + np.uint32(SILU_SUB_HALF)) >> np.uint32(SILU_SUB_BITS))
    s_q24 = np.where(neg_m, np.uint32(GATE_ONE) - s_pos, s_pos).astype(np.uint32)
    one_minus_s = (np.uint32(GATE_ONE) - s_q24).astype(np.uint32)

    # x1ms_q16 = sign(x) * round_half_up((|x| * (1 - s)) >> 24)
    p1 = ax.astype(np.uint64) * one_minus_s.astype(np.uint64) + np.uint64(GATE_HALF)
    mag_x1ms = ((p1 >> np.uint64(GATE_FRAC_BITS)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    x1ms_u32 = np.where(neg_m, (np.uint32(0) - mag_x1ms).astype(np.uint32), mag_x1ms).astype(np.uint32)

    # term_q16 = Q_ONE + x1ms_q16
    term_u32 = (np.uint32(Q_ONE) + x1ms_u32).astype("<u4")
    term_i32 = term_u32.view("<i4")
    term_neg = term_i32 < 0
    abs_term = np.where(term_neg, (np.uint32(0) - term_u32).astype(np.uint32), term_u32).astype(np.uint32)

    # deriv_q16 = sign(term) * round_half_up((|term| * s_q24) >> 24)
    p2 = abs_term.astype(np.uint64) * s_q24.astype(np.uint64) + np.uint64(GATE_HALF)
    mag_deriv = ((p2 >> np.uint64(GATE_FRAC_BITS)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    deriv_u32 = np.where(
        term_neg, (np.uint32(0) - mag_deriv).astype(np.uint32), mag_deriv
    ).astype("<u4")
    deriv_i32 = deriv_u32.view("<i4")

    # dx = i32(((i64(dy) * i64(deriv_q16) + 0x8000) >> 16) & 0xFFFFFFFF)
    prod_u64 = (
        dy_m.astype("<i8").view("<u8") * deriv_i32.astype("<i8").view("<u8")
        + np.uint64(Q_HALF)
    )
    shifted_i64 = prod_u64.view("<i8") >> np.int64(Q_SHIFT)
    dx_u32 = (shifted_i64.view("<u8") & np.uint64(0xFFFFFFFF)).astype("<u4")
    out[in_lut] = dx_u32.view("<i4")
    return out


def q16_silu_bwd_jet(arena: NockArena, arg_ref: int) -> int:
    """Nock jet for %silu_bwd; noun layout: [n [x_atom dy_atom]]."""
    n_ref, pair_ref = arena.split_cell(arg_ref)
    x_ref, dy_ref = arena.split_cell(pair_ref)
    n = arena.atom_to_int(n_ref)
    x = _unpack_i32_atom(arena, x_ref, n)
    dy = _unpack_i32_atom(arena, dy_ref, n)
    return _pack_i32_array(arena, _compute_q16_silu_bwd_cpu(x, dy))


def make_silu_bwd_jet(
    device_idx: int | None = None,
    spv_words: np.ndarray | None = None,
    local_size_x: int = 64,
) -> SiluBwdJetFn:
    """Returns a %silu_bwd jet reusing a persistent VulkanSiluBwdContext when device_idx is set."""
    vk_ctx: VulkanSiluBwdContext | None = None
    if device_idx is not None:
        compiled_spv = (
            spv_words
            if spv_words is not None
            else SpirvQ16SiluBwdEmitter(local_size_x=local_size_x).emit()
        )
        vk_ctx = VulkanSiluBwdContext(
            spv_words=compiled_spv, device_idx=device_idx, local_size_x=local_size_x
        )

    def _jet(arena: NockArena, arg_ref: int) -> int:
        n_ref, pair_ref = arena.split_cell(arg_ref)
        x_ref, dy_ref = arena.split_cell(pair_ref)
        n = arena.atom_to_int(n_ref)
        x = _unpack_i32_atom(arena, x_ref, n)
        dy = _unpack_i32_atom(arena, dy_ref, n)
        dx = _compute_q16_silu_bwd_cpu(x, dy) if vk_ctx is None else vk_ctx.run(x, dy)
        return _pack_i32_array(arena, dx)

    _jet.vk_ctx = vk_ctx  # type: ignore[attr-defined]
    return _jet


__all__ = [
    "JET_TAG_SILU_BWD",
    "NockArena",
    "NockEvaluator",
    "Q_ONE",
    "SiluBwdJetFn",
    "_compute_q16_silu_bwd_cpu",
    "make_silu_bwd_jet",
    "q16_silu_bwd_jet",
]

from __future__ import annotations

from collections.abc import Callable
import numpy as np

from emit_q16_silu_spv import (
    GATE_FRAC_BITS,
    GATE_HALF,
    GATE_ONE,
    Q_ONE,
    SILU_CUTOFF_Q16,
    SILU_SIGMOID_LUT_Q24,
    SILU_SUB_BITS,
    SILU_SUB_HALF,
    SILU_SUB_MASK,
    SpirvQ16SiluEmitter,
)
from nock_matmul_jet import (
    NockArena,
    NockEvaluator,
    _pack_i32_array,
    _unpack_i32_atom,
)
from vk_silu_runner import VulkanSiluContext

JET_TAG_SILU: int = 0x53494C55  # "SILU"
SiluJetFn = Callable[[NockArena, int], int]

_SILU_LUT_U32 = np.asarray(SILU_SIGMOID_LUT_Q24, dtype=np.uint32)


def _compute_gated_activation_cpu(
    x: np.ndarray,
    lut_u32: np.ndarray,
    cutoff_q16: int,
    sub_bits: int,
    sub_mask: int,
    sub_half: int,
) -> np.ndarray:
    x_i32 = np.asarray(x, dtype="<i4")
    if x_i32.size == 0:
        return np.zeros(x_i32.shape, dtype="<i4")

    x_u32 = x_i32.view("<u4")
    is_neg = x_i32 < 0
    abs_x = np.where(is_neg, (np.uint32(0) - x_u32).astype(np.uint32), x_u32).astype(np.uint32)

    out = np.where(is_neg, np.int32(0), x_i32).astype("<i4")
    in_lut = abs_x < np.uint32(cutoff_q16)
    if not np.any(in_lut):
        return out

    ax = abs_x[in_lut]
    neg_m = is_neg[in_lut]
    idx = ax >> np.uint32(sub_bits)
    sub_t = ax & np.uint32(sub_mask)
    y0 = lut_u32[idx]
    y1 = lut_u32[idx + np.uint32(1)]
    gate_pos = y0 + (((y1 - y0) * sub_t + np.uint32(sub_half)) >> np.uint32(sub_bits))
    gate_q24 = np.where(neg_m, np.uint32(GATE_ONE) - gate_pos, gate_pos).astype(np.uint32)

    prod_u64 = ax.astype(np.uint64) * gate_q24.astype(np.uint64) + np.uint64(GATE_HALF)
    mag_u32 = ((prod_u64 >> np.uint64(GATE_FRAC_BITS)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    res_u32 = np.where(neg_m, (np.uint32(0) - mag_u32).astype(np.uint32), mag_u32).astype("<u4")
    out[in_lut] = res_u32.view("<i4")
    return out


def _compute_q16_silu_cpu(x: np.ndarray) -> np.ndarray:
    """Deterministic Q16.16 SiLU(x) = x * sigmoid(x) matching q16_silu.spv bit-for-bit."""
    return _compute_gated_activation_cpu(
        x=x,
        lut_u32=_SILU_LUT_U32,
        cutoff_q16=SILU_CUTOFF_Q16,
        sub_bits=SILU_SUB_BITS,
        sub_mask=SILU_SUB_MASK,
        sub_half=SILU_SUB_HALF,
    )


def q16_silu_jet(arena: NockArena, arg_ref: int) -> int:
    """Nock jet for %silu; noun layout: [n x_atom]."""
    n_ref, x_ref = arena.split_cell(arg_ref)
    n = arena.atom_to_int(n_ref)
    x = _unpack_i32_atom(arena, x_ref, n)
    return _pack_i32_array(arena, _compute_q16_silu_cpu(x))


def make_silu_jet(
    device_idx: int | None = None,
    spv_words: np.ndarray | None = None,
    local_size_x: int = 64,
) -> SiluJetFn:
    """Returns a %silu jet reusing a persistent VulkanSiluContext when device_idx is set."""
    vk_ctx: VulkanSiluContext | None = None
    if device_idx is not None:
        compiled_spv = (
            spv_words
            if spv_words is not None
            else SpirvQ16SiluEmitter(local_size_x=local_size_x).emit()
        )
        vk_ctx = VulkanSiluContext(
            spv_words=compiled_spv, device_idx=device_idx, local_size_x=local_size_x
        )

    def _jet(arena: NockArena, arg_ref: int) -> int:
        n_ref, x_ref = arena.split_cell(arg_ref)
        n = arena.atom_to_int(n_ref)
        x = _unpack_i32_atom(arena, x_ref, n)
        y = _compute_q16_silu_cpu(x) if vk_ctx is None else vk_ctx.run(x)
        return _pack_i32_array(arena, y)

    _jet.vk_ctx = vk_ctx  # type: ignore[attr-defined]
    return _jet


__all__ = [
    "JET_TAG_SILU",
    "NockArena",
    "NockEvaluator",
    "Q_ONE",
    "SiluJetFn",
    "_compute_gated_activation_cpu",
    "_compute_q16_silu_cpu",
    "make_silu_jet",
    "q16_silu_jet",
]

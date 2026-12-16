from __future__ import annotations

from collections.abc import Callable
import numpy as np

from emit_q16_gelu_spv import (
    GELU_CDF_LUT_Q24,
    GELU_CUTOFF_Q16,
    GELU_SUB_BITS,
    GELU_SUB_HALF,
    GELU_SUB_MASK,
    Q_ONE,
    SpirvQ16GeluEmitter,
)
from nock_matmul_jet import (
    NockArena,
    NockEvaluator,
    _pack_i32_array,
    _unpack_i32_atom,
)
from nock_silu_jet import _compute_gated_activation_cpu
from vk_gelu_runner import VulkanGeluContext

JET_TAG_GELU: int = 0x47454C55  # "GELU"
GeluJetFn = Callable[[NockArena, int], int]

_GELU_LUT_U32 = np.asarray(GELU_CDF_LUT_Q24, dtype=np.uint32)


def _compute_q16_gelu_cpu(x: np.ndarray) -> np.ndarray:
    """Deterministic Q16.16 GELU(x) = x * Phi(x) matching q16_gelu.spv bit-for-bit."""
    return _compute_gated_activation_cpu(
        x=x,
        lut_u32=_GELU_LUT_U32,
        cutoff_q16=GELU_CUTOFF_Q16,
        sub_bits=GELU_SUB_BITS,
        sub_mask=GELU_SUB_MASK,
        sub_half=GELU_SUB_HALF,
    )


def q16_gelu_jet(arena: NockArena, arg_ref: int) -> int:
    """Nock jet for %gelu; noun layout: [n x_atom]."""
    n_ref, x_ref = arena.split_cell(arg_ref)
    n = arena.atom_to_int(n_ref)
    x = _unpack_i32_atom(arena, x_ref, n)
    return _pack_i32_array(arena, _compute_q16_gelu_cpu(x))


def make_gelu_jet(
    device_idx: int | None = None,
    spv_words: np.ndarray | None = None,
    local_size_x: int = 64,
) -> GeluJetFn:
    """Returns a %gelu jet reusing a persistent VulkanGeluContext when device_idx is set."""
    vk_ctx: VulkanGeluContext | None = None
    if device_idx is not None:
        compiled_spv = (
            spv_words
            if spv_words is not None
            else SpirvQ16GeluEmitter(local_size_x=local_size_x).emit()
        )
        vk_ctx = VulkanGeluContext(
            spv_words=compiled_spv, device_idx=device_idx, local_size_x=local_size_x
        )

    def _jet(arena: NockArena, arg_ref: int) -> int:
        n_ref, x_ref = arena.split_cell(arg_ref)
        n = arena.atom_to_int(n_ref)
        x = _unpack_i32_atom(arena, x_ref, n)
        y = _compute_q16_gelu_cpu(x) if vk_ctx is None else vk_ctx.run(x)
        return _pack_i32_array(arena, y)

    _jet.vk_ctx = vk_ctx  # type: ignore[attr-defined]
    return _jet


__all__ = [
    "GeluJetFn",
    "JET_TAG_GELU",
    "NockArena",
    "NockEvaluator",
    "Q_ONE",
    "_compute_q16_gelu_cpu",
    "make_gelu_jet",
    "q16_gelu_jet",
]

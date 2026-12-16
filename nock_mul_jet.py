from __future__ import annotations

from collections.abc import Callable
import numpy as np

from emit_q16_mul_spv import Q_HALF, Q_ONE, Q_SHIFT, SpirvQ16MulEmitter
from nock_matmul_jet import (
    NockArena,
    NockEvaluator,
    _pack_i32_array,
    _unpack_i32_atom,
)
from vk_mul_runner import VulkanMulContext

JET_TAG_MUL: int = 0x4D554C51  # "MULQ"
MulJetFn = Callable[[NockArena, int], int]


def _compute_q16_mul_cpu(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Deterministic element-wise Q16.16 multiply: round-half-up (+0x8000 >> 16), wrap mod 2^32."""
    a_i32 = np.asarray(a, dtype="<i4")
    b_i32 = np.asarray(b, dtype="<i4")
    if a_i32.shape != b_i32.shape:
        raise ValueError(f"Shape mismatch: {a_i32.shape} vs {b_i32.shape}")
    if a_i32.size == 0:
        return np.zeros(a_i32.shape, dtype="<i4")
    a_u64 = a_i32.astype("<i8").view("<u8")
    b_u64 = b_i32.astype("<i8").view("<u8")
    prod_u64 = a_u64 * b_u64 + np.uint64(Q_HALF)
    shifted_i64 = prod_u64.view("<i8") >> np.int64(Q_SHIFT)
    low_u32 = (shifted_i64.view("<u8") & np.uint64(0xFFFFFFFF)).astype("<u4")
    return low_u32.view("<i4").copy()


def q16_mul_jet(arena: NockArena, arg_ref: int) -> int:
    """Nock jet for %mul; noun layout: [n [a_atom b_atom]]."""
    n_ref, ab_cell = arena.split_cell(arg_ref)
    a_ref, b_ref = arena.split_cell(ab_cell)
    n = arena.atom_to_int(n_ref)
    a = _unpack_i32_atom(arena, a_ref, n)
    b = _unpack_i32_atom(arena, b_ref, n)
    return _pack_i32_array(arena, _compute_q16_mul_cpu(a, b))


def make_mul_jet(
    device_idx: int | None = None,
    spv_words: np.ndarray | None = None,
    local_size_x: int = 64,
) -> MulJetFn:
    """Returns a %mul jet reusing a persistent VulkanMulContext when device_idx is set."""
    vk_ctx: VulkanMulContext | None = None
    if device_idx is not None:
        compiled_spv = (
            spv_words
            if spv_words is not None
            else SpirvQ16MulEmitter(local_size_x=local_size_x).emit()
        )
        vk_ctx = VulkanMulContext(
            spv_words=compiled_spv, device_idx=device_idx, local_size_x=local_size_x
        )

    def _jet(arena: NockArena, arg_ref: int) -> int:
        n_ref, ab_cell = arena.split_cell(arg_ref)
        a_ref, b_ref = arena.split_cell(ab_cell)
        n = arena.atom_to_int(n_ref)
        a = _unpack_i32_atom(arena, a_ref, n)
        b = _unpack_i32_atom(arena, b_ref, n)
        y = _compute_q16_mul_cpu(a, b) if vk_ctx is None else vk_ctx.run(a, b)
        return _pack_i32_array(arena, y)

    _jet.vk_ctx = vk_ctx  # type: ignore[attr-defined]
    return _jet


__all__ = [
    "JET_TAG_MUL",
    "MulJetFn",
    "NockArena",
    "NockEvaluator",
    "Q_ONE",
    "_compute_q16_mul_cpu",
    "make_mul_jet",
    "q16_mul_jet",
]

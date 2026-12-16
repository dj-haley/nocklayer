from __future__ import annotations

from collections.abc import Callable
import numpy as np

from emit_q16_add_spv import Q_ONE, SpirvQ16AddEmitter
from nock_matmul_jet import (
    NockArena,
    NockEvaluator,
    _pack_i32_array,
    _unpack_i32_atom,
)
from vk_add_runner import VulkanAddContext

JET_TAG_ADD: int = 0x41444451  # "ADDQ"
AddJetFn = Callable[[NockArena, int], int]


def _compute_q16_add_cpu(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Deterministic element-wise Q16.16 add with two's-complement wrap mod 2^32."""
    a_i32 = np.asarray(a, dtype="<i4")
    b_i32 = np.asarray(b, dtype="<i4")
    if a_i32.shape != b_i32.shape:
        raise ValueError(f"Shape mismatch: {a_i32.shape} vs {b_i32.shape}")
    if a_i32.size == 0:
        return np.zeros(a_i32.shape, dtype="<i4")
    sum_u32 = (a_i32.view("<u4").astype(np.uint64) + b_i32.view("<u4").astype(np.uint64)) & np.uint64(0xFFFFFFFF)
    return sum_u32.astype("<u4").view("<i4").copy()


def q16_add_jet(arena: NockArena, arg_ref: int) -> int:
    """Nock jet for %add; noun layout: [n [a_atom b_atom]]."""
    n_ref, ab_cell = arena.split_cell(arg_ref)
    a_ref, b_ref = arena.split_cell(ab_cell)
    n = arena.atom_to_int(n_ref)
    a = _unpack_i32_atom(arena, a_ref, n)
    b = _unpack_i32_atom(arena, b_ref, n)
    return _pack_i32_array(arena, _compute_q16_add_cpu(a, b))


def make_add_jet(
    device_idx: int | None = None,
    spv_words: np.ndarray | None = None,
    local_size_x: int = 64,
) -> AddJetFn:
    """Returns an %add jet reusing a persistent VulkanAddContext when device_idx is set."""
    vk_ctx: VulkanAddContext | None = None
    if device_idx is not None:
        compiled_spv = (
            spv_words
            if spv_words is not None
            else SpirvQ16AddEmitter(local_size_x=local_size_x).emit()
        )
        vk_ctx = VulkanAddContext(
            spv_words=compiled_spv, device_idx=device_idx, local_size_x=local_size_x
        )

    def _jet(arena: NockArena, arg_ref: int) -> int:
        n_ref, ab_cell = arena.split_cell(arg_ref)
        a_ref, b_ref = arena.split_cell(ab_cell)
        n = arena.atom_to_int(n_ref)
        a = _unpack_i32_atom(arena, a_ref, n)
        b = _unpack_i32_atom(arena, b_ref, n)
        y = _compute_q16_add_cpu(a, b) if vk_ctx is None else vk_ctx.run(a, b)
        return _pack_i32_array(arena, y)

    _jet.vk_ctx = vk_ctx  # type: ignore[attr-defined]
    return _jet


__all__ = [
    "AddJetFn",
    "JET_TAG_ADD",
    "NockArena",
    "NockEvaluator",
    "Q_ONE",
    "_compute_q16_add_cpu",
    "make_add_jet",
    "q16_add_jet",
]

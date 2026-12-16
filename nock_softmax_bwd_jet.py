from __future__ import annotations

from collections.abc import Callable
import numpy as np

from emit_q16_softmax_bwd_spv import (
    Q_HALF,
    Q_ONE,
    Q_SHIFT,
    SpirvQ16SoftmaxBwdEmitter,
)
from nock_matmul_jet import (
    NockArena,
    NockEvaluator,
    _pack_i32_array,
    _unpack_i32_atom,
)
from vk_softmax_bwd_runner import VulkanSoftmaxBwdContext

JET_TAG_SOFTMAX_BWD: int = 0x534D4257  # "SMBW"
SoftmaxBwdJetFn = Callable[[NockArena, int], int]


def _compute_q16_softmax_bwd_cpu(p: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Deterministic row-wise Q16.16 softmax backward matching q16_softmax_bwd.spv bit-for-bit."""
    p_i32 = np.asarray(p, dtype="<i4")
    dy_i32 = np.asarray(dy, dtype="<i4")
    if p_i32.ndim != 2 or dy_i32.ndim != 2 or p_i32.shape != dy_i32.shape:
        raise ValueError(
            f"Expected matching 2D matrices, got {p_i32.shape} vs {dy_i32.shape}"
        )
    m, n = p_i32.shape
    if m == 0 or n == 0:
        return np.zeros((m, n), dtype="<i4")

    # Pass 1: dot = sum_c i64(p[r, c]) * i64(dy[r, c]) in wrapping 64-bit Q32.32
    p_u64 = p_i32.astype("<i8").view("<u8")
    dy_u64 = dy_i32.astype("<i8").view("<u8")
    dot_u64 = np.sum(p_u64 * dy_u64, axis=1, dtype=np.uint64) + np.uint64(Q_HALF)
    dot_shifted = dot_u64.view("<i8") >> np.int64(Q_SHIFT)
    dot_q16 = (dot_shifted.view("<u8") & np.uint64(0xFFFFFFFF)).astype("<u4").view("<i4")

    # Pass 2: diff = i32(dy - dot_q16), dx = i32(((i64(p) * i64(diff) + 0x8000) >> 16))
    diff_u32 = (dy_i32.view("<u4") - dot_q16[:, None].view("<u4")).astype("<u4")
    diff_i32 = diff_u32.view("<i4")

    prod_u64 = (
        p_u64 * diff_i32.astype("<i8").view("<u8") + np.uint64(Q_HALF)
    )
    shifted = prod_u64.view("<i8") >> np.int64(Q_SHIFT)
    dx_u32 = (shifted.view("<u8") & np.uint64(0xFFFFFFFF)).astype("<u4")
    return dx_u32.view("<i4").copy()


def q16_softmax_bwd_jet(arena: NockArena, arg_ref: int) -> int:
    """Nock jet for %softmax_bwd; noun layout: [m [n [p_atom dy_atom]]]."""
    m_ref, r1 = arena.split_cell(arg_ref)
    n_ref, pair_ref = arena.split_cell(r1)
    p_ref, dy_ref = arena.split_cell(pair_ref)

    m = arena.atom_to_int(m_ref)
    n = arena.atom_to_int(n_ref)
    p = _unpack_i32_atom(arena, p_ref, m * n).reshape((m, n))
    dy = _unpack_i32_atom(arena, dy_ref, m * n).reshape((m, n))
    return _pack_i32_array(arena, _compute_q16_softmax_bwd_cpu(p, dy))


def make_softmax_bwd_jet(
    device_idx: int | None = None,
    spv_words: np.ndarray | None = None,
    local_size_x: int = 64,
) -> SoftmaxBwdJetFn:
    """Returns a %softmax_bwd jet reusing a persistent VulkanSoftmaxBwdContext when device_idx is set."""
    vk_ctx: VulkanSoftmaxBwdContext | None = None
    if device_idx is not None:
        compiled_spv = (
            spv_words
            if spv_words is not None
            else SpirvQ16SoftmaxBwdEmitter(local_size_x=local_size_x).emit()
        )
        vk_ctx = VulkanSoftmaxBwdContext(
            spv_words=compiled_spv, device_idx=device_idx, local_size_x=local_size_x
        )

    def _jet(arena: NockArena, arg_ref: int) -> int:
        m_ref, r1 = arena.split_cell(arg_ref)
        n_ref, pair_ref = arena.split_cell(r1)
        p_ref, dy_ref = arena.split_cell(pair_ref)

        m = arena.atom_to_int(m_ref)
        n = arena.atom_to_int(n_ref)
        p = _unpack_i32_atom(arena, p_ref, m * n).reshape((m, n))
        dy = _unpack_i32_atom(arena, dy_ref, m * n).reshape((m, n))
        dx = _compute_q16_softmax_bwd_cpu(p, dy) if vk_ctx is None else vk_ctx.run(p, dy)
        return _pack_i32_array(arena, dx)

    _jet.vk_ctx = vk_ctx  # type: ignore[attr-defined]
    return _jet


__all__ = [
    "JET_TAG_SOFTMAX_BWD",
    "NockArena",
    "NockEvaluator",
    "Q_ONE",
    "SoftmaxBwdJetFn",
    "_compute_q16_softmax_bwd_cpu",
    "make_softmax_bwd_jet",
    "q16_softmax_bwd_jet",
]

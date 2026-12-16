from __future__ import annotations

from collections.abc import Callable
import numpy as np

from emit_q16_rope_spv import (
    Q_ONE,
    ROPE_TRIG_HALF,
    ROPE_TRIG_ONE,
    ROPE_TRIG_SHIFT,
    SpirvQ16RopeEmitter,
    build_rope_tables_q24,
)
from nock_matmul_jet import (
    NockArena,
    NockEvaluator,
    _pack_i32_array,
    _unpack_i32_atom,
)
from vk_rope_runner import VulkanRopeContext

JET_TAG_ROPE: int = 0x524F5045  # "ROPE"
RopeJetFn = Callable[[NockArena, int], int]


def _compute_q16_rope_cpu(
    x: np.ndarray,
    cos_q24: np.ndarray,
    sin_q24: np.ndarray,
    pos_offset: int = 0,
    layout: str = "adjacent",
) -> np.ndarray:
    """Deterministic Q16.16 RoPE ('adjacent' or 'half_split') matching q16_rope.spv bit-for-bit."""
    if layout not in ("adjacent", "half_split"):
        raise ValueError(f"Unsupported RoPE layout: {layout!r}")
    x_i32 = np.asarray(x, dtype="<i4")
    if x_i32.ndim not in (2, 3):
        raise ValueError(
            f"Expected 2D (seq_len, head_dim) or 3D (batch_heads, seq_len, head_dim), got {x_i32.shape}"
        )
    orig_shape = x_i32.shape
    if x_i32.ndim == 2:
        x3 = x_i32[None, :, :]
    else:
        x3 = x_i32
    batch_heads, seq_len, head_dim = x3.shape
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    if pos_offset < 0:
        raise ValueError(f"pos_offset must be non-negative, got {pos_offset}")

    half_dim = head_dim // 2
    cos_i32 = np.asarray(cos_q24, dtype="<i4")
    sin_i32 = np.asarray(sin_q24, dtype="<i4")
    if cos_i32.shape != sin_i32.shape or cos_i32.ndim != 2 or cos_i32.shape[1] != half_dim:
        raise ValueError(f"Invalid trig table shapes: {cos_i32.shape}, {sin_i32.shape}")
    if pos_offset + seq_len > cos_i32.shape[0]:
        raise ValueError(
            f"pos_offset + seq_len ({pos_offset + seq_len}) exceeds table length ({cos_i32.shape[0]})"
        )
    if x_i32.size == 0:
        return np.zeros(orig_shape, dtype="<i4")

    if layout == "adjacent":
        x_even = x3[:, :, 0::2].astype("<i8").view("<u8")
        x_odd = x3[:, :, 1::2].astype("<i8").view("<u8")
    else:
        x_even = x3[:, :, :half_dim].astype("<i8").view("<u8")
        x_odd = x3[:, :, half_dim:].astype("<i8").view("<u8")
    c_u64 = cos_i32[pos_offset : pos_offset + seq_len, :][None, :, :].astype("<i8").view("<u8")
    s_u64 = sin_i32[pos_offset : pos_offset + seq_len, :][None, :, :].astype("<i8").view("<u8")

    # Exact mod 2^64 arithmetic + round-half-up (>> 24)
    even_acc = x_even * c_u64 - x_odd * s_u64 + np.uint64(ROPE_TRIG_HALF)
    odd_acc = x_even * s_u64 + x_odd * c_u64 + np.uint64(ROPE_TRIG_HALF)

    even_out = ((even_acc.view("<i8") >> np.int64(ROPE_TRIG_SHIFT)).view("<u8") & np.uint64(0xFFFFFFFF)).astype("<u4").view("<i4")
    odd_out = ((odd_acc.view("<i8") >> np.int64(ROPE_TRIG_SHIFT)).view("<u8") & np.uint64(0xFFFFFFFF)).astype("<u4").view("<i4")

    out = np.empty((batch_heads, seq_len, head_dim), dtype="<i4")
    if layout == "adjacent":
        out[:, :, 0::2] = even_out
        out[:, :, 1::2] = odd_out
    else:
        out[:, :, :half_dim] = even_out
        out[:, :, half_dim:] = odd_out
    return out.reshape(orig_shape).copy()


def _unpack_rope_arg(
    arena: NockArena, arg_ref: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Unpacks [batch_heads [seq_len [head_dim [pos_offset [table_len [x_atom [cos_atom sin_atom]]]]]]]."""
    bh_ref, r1 = arena.split_cell(arg_ref)
    sl_ref, r2 = arena.split_cell(r1)
    hd_ref, r3 = arena.split_cell(r2)
    po_ref, r4 = arena.split_cell(r3)
    tl_ref, r5 = arena.split_cell(r4)
    x_ref, cs_cell = arena.split_cell(r5)
    cos_ref, sin_ref = arena.split_cell(cs_cell)

    bh = arena.atom_to_int(bh_ref)
    sl = arena.atom_to_int(sl_ref)
    hd = arena.atom_to_int(hd_ref)
    po = arena.atom_to_int(po_ref)
    tl = arena.atom_to_int(tl_ref)
    half_dim = hd // 2

    x = _unpack_i32_atom(arena, x_ref, bh * sl * hd).reshape((bh, sl, hd))
    cos_q24 = _unpack_i32_atom(arena, cos_ref, tl * half_dim).reshape((tl, half_dim))
    sin_q24 = _unpack_i32_atom(arena, sin_ref, tl * half_dim).reshape((tl, half_dim))
    return x, cos_q24, sin_q24, po


def q16_rope_jet(arena: NockArena, arg_ref: int) -> int:
    x, cos_q24, sin_q24, po = _unpack_rope_arg(arena, arg_ref)
    out = _compute_q16_rope_cpu(x, cos_q24, sin_q24, pos_offset=po)
    return _pack_i32_array(arena, out)


def make_rope_jet(
    device_idx: int | None = None,
    spv_words: np.ndarray | None = None,
    local_size_x: int = 64,
    layout: str = "adjacent",
) -> RopeJetFn:
    """Returns a %rope jet reusing a persistent VulkanRopeContext when device_idx is set."""
    if layout not in ("adjacent", "half_split"):
        raise ValueError(f"Unsupported RoPE layout: {layout!r}")
    vk_ctx: VulkanRopeContext | None = None
    if device_idx is not None:
        compiled_spv = (
            spv_words
            if spv_words is not None
            else SpirvQ16RopeEmitter(local_size_x=local_size_x, layout=layout).emit()
        )
        vk_ctx = VulkanRopeContext(
            spv_words=compiled_spv, device_idx=device_idx, local_size_x=local_size_x
        )

    def _jet(arena: NockArena, arg_ref: int) -> int:
        x, cos_q24, sin_q24, po = _unpack_rope_arg(arena, arg_ref)
        if vk_ctx is None:
            y = _compute_q16_rope_cpu(x, cos_q24, sin_q24, pos_offset=po, layout=layout)
        else:
            y = vk_ctx.run(x, cos_q24, sin_q24, pos_offset=po)
        return _pack_i32_array(arena, y)

    _jet.vk_ctx = vk_ctx  # type: ignore[attr-defined]
    return _jet


__all__ = [
    "JET_TAG_ROPE",
    "NockArena",
    "NockEvaluator",
    "Q_ONE",
    "ROPE_TRIG_ONE",
    "ROPE_TRIG_SHIFT",
    "RopeJetFn",
    "_compute_q16_rope_cpu",
    "build_rope_tables_q24",
    "make_rope_jet",
    "q16_rope_jet",
]

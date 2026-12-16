from __future__ import annotations

from collections.abc import Callable
import math
import numpy as np

from emit_q16_rmsnorm_spv import (
    DEFAULT_EPS_Q32,
    Q_ONE,
    SpirvQ16RmsNormEmitter,
)
from nock_matmul_jet import (
    NockArena,
    NockEvaluator,
    _pack_i32_array,
    _unpack_i32_atom,
)
from vk_rmsnorm_runner import VulkanRmsNormContext

JET_TAG_RMSNORM: int = 0x524D534E  # "RMSN"
RmsNormJetFn = Callable[[NockArena, int], int]


def _compute_q16_rmsnorm_cpu(
    x: np.ndarray,
    gamma: np.ndarray | None = None,
    eps_q32: int = DEFAULT_EPS_Q32,
) -> np.ndarray:
    """Deterministic row-wise Q16.16 RMSNorm matching the SPIR-V compute shader bit-for-bit."""
    x_i32 = np.asarray(x, dtype="<i4")
    if x_i32.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {x_i32.shape}")
    eps_u32 = int(eps_q32)
    if eps_u32 < 1 or eps_u32 > 0xFFFFFFFF:
        raise ValueError(f"eps_q32 must be in [1, 2^32 - 1], got {eps_u32}")

    m, n = x_i32.shape
    if gamma is None:
        g_i32 = np.full((n,), Q_ONE, dtype="<i4")
    else:
        g_i32 = np.asarray(gamma, dtype="<i4").ravel()
        if g_i32.shape != (n,):
            raise ValueError(f"Expected gamma of length {n}, got shape {g_i32.shape}")

    if m == 0 or n == 0:
        return np.zeros((m, n), dtype="<i4")

    out = np.zeros((m, n), dtype="<i4")
    g_list = [int(v) for v in g_i32]

    for row in range(m):
        # Exact 96-bit-equivalent unsigned sum of squares
        sum_sq = 0
        row_vals = [int(v) for v in x_i32[row]]
        for xv in row_vals:
            sum_sq += xv * xv

        # Half-up rounded mean_sq in Q32.32 + eps_q32
        mean_sq = (sum_sq + (n >> 1)) // n
        ms_eps = mean_sq + eps_u32

        # Bit-shift range reduction into [2^62, 2^64 - 1]
        s = 0
        ms_norm = ms_eps
        while (ms_norm >> 62) == 0:
            ms_norm <<= 2
            s += 1

        # Exact 32-bit integer square root (r in [2^31, 2^32 - 1])
        r = math.isqrt(ms_norm)

        for col in range(n):
            xv = row_vals[col]
            gv = g_list[col]
            is_neg = (xv < 0) != (gv < 0)
            num = (abs(xv) * abs(gv)) << s
            q = (num + (r >> 1)) // r
            y_u32 = (-q if is_neg else q) & 0xFFFFFFFF
            out[row, col] = np.uint32(y_u32).view("<i4")

    return out


def _unpack_rmsnorm_arg(
    arena: NockArena, arg_ref: int
) -> tuple[np.ndarray, np.ndarray | None, int]:
    """Unpacks [m [n [eps_q32 x_atom]]] or [m [n [eps_q32 [x_atom gamma_atom]]]]."""
    m_ref, r1 = arena.split_cell(arg_ref)
    n_ref, r2 = arena.split_cell(r1)
    eps_ref, payload_ref = arena.split_cell(r2)

    m = arena.atom_to_int(m_ref)
    n = arena.atom_to_int(n_ref)
    eps_q32 = arena.atom_to_int(eps_ref)

    if arena.is_cell(payload_ref):
        x_ref, g_ref = arena.split_cell(payload_ref)
        x = _unpack_i32_atom(arena, x_ref, m * n).reshape((m, n))
        gamma: np.ndarray | None = _unpack_i32_atom(arena, g_ref, n)
    else:
        x = _unpack_i32_atom(arena, payload_ref, m * n).reshape((m, n))
        gamma = None

    return x, gamma, eps_q32


def q16_rmsnorm_jet(arena: NockArena, arg_ref: int) -> int:
    x, gamma, eps_q32 = _unpack_rmsnorm_arg(arena, arg_ref)
    out = _compute_q16_rmsnorm_cpu(x, gamma=gamma, eps_q32=eps_q32)
    return _pack_i32_array(arena, out)


def make_rmsnorm_jet(
    device_idx: int | None = None,
    spv_words: np.ndarray | None = None,
    local_size_x: int = 64,
) -> RmsNormJetFn:
    """Returns a %rmsnorm jet reusing a persistent VulkanRmsNormContext when device_idx is set."""
    vk_ctx: VulkanRmsNormContext | None = None
    if device_idx is not None:
        compiled_spv = (
            spv_words
            if spv_words is not None
            else SpirvQ16RmsNormEmitter(local_size_x=local_size_x).emit()
        )
        vk_ctx = VulkanRmsNormContext(
            spv_words=compiled_spv,
            device_idx=device_idx,
            local_size_x=local_size_x,
        )

    def _jet(arena: NockArena, arg_ref: int) -> int:
        x, gamma, eps_q32 = _unpack_rmsnorm_arg(arena, arg_ref)
        if vk_ctx is None:
            y = _compute_q16_rmsnorm_cpu(x, gamma=gamma, eps_q32=eps_q32)
        else:
            y = vk_ctx.run(x, gamma=gamma, eps_q32=eps_q32)
        return _pack_i32_array(arena, y)

    _jet.vk_ctx = vk_ctx  # type: ignore[attr-defined]
    return _jet


__all__ = [
    "DEFAULT_EPS_Q32",
    "JET_TAG_RMSNORM",
    "NockArena",
    "NockEvaluator",
    "Q_ONE",
    "RmsNormJetFn",
    "_compute_q16_rmsnorm_cpu",
    "make_rmsnorm_jet",
    "q16_rmsnorm_jet",
]

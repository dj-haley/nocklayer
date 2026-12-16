from __future__ import annotations

from collections.abc import Callable
import math
import numpy as np

from emit_q16_rmsnorm_bwd_spv import (
    DEFAULT_EPS_Q32,
    Q_HALF,
    Q_ONE,
    Q_SHIFT,
    SpirvQ16RmsNormBwdDgammaEmitter,
    SpirvQ16RmsNormBwdDxEmitter,
)
from nock_matmul_jet import (
    NockArena,
    NockEvaluator,
    _pack_i32_array,
    _unpack_i32_atom,
)
from vk_rmsnorm_bwd_runner import VulkanRmsNormBwdContext

JET_TAG_RMSNORM_BWD: int = 0x524D4257  # "RMBW"
RmsNormBwdJetFn = Callable[[NockArena, int], int]


def _to_i32(val: int) -> int:
    u = val & 0xFFFFFFFF
    return u - 0x100000000 if (u & 0x80000000) else u


def _q16_mul_i32(a: int, b: int) -> int:
    return _to_i32((a * b + Q_HALF) >> Q_SHIFT)


def _compute_q16_rmsnorm_bwd_cpu(
    x: np.ndarray,
    gamma: np.ndarray | None,
    dy: np.ndarray,
    eps_q32: int = DEFAULT_EPS_Q32,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic Q16.16 RMSNorm backward matching q16_rmsnorm_bwd_{dx,dgamma}.spv bit-for-bit."""
    x_i32 = np.asarray(x, dtype="<i4")
    dy_i32 = np.asarray(dy, dtype="<i4")
    if x_i32.ndim != 2 or dy_i32.ndim != 2 or x_i32.shape != dy_i32.shape:
        raise ValueError(
            f"Expected matching 2D matrices, got {x_i32.shape} vs {dy_i32.shape}"
        )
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
        return np.zeros((m, n), dtype="<i4"), np.zeros((n,), dtype="<i4")

    dx_out = np.zeros((m, n), dtype="<i4")
    xhat_mat = np.zeros((m, n), dtype="<i4")
    g_list = [int(v) for v in g_i32]

    for row in range(m):
        row_x = [int(v) for v in x_i32[row]]
        row_dy = [int(v) for v in dy_i32[row]]

        # Steps 1-4: identical to forward RMSNorm
        sum_sq = 0
        for xv in row_x:
            sum_sq += xv * xv
        mean_sq = (sum_sq + (n >> 1)) // n
        ms_eps = mean_sq + eps_u32

        s = 0
        ms_norm = ms_eps
        while (ms_norm >> 62) == 0:
            ms_norm <<= 2
            s += 1
        r = math.isqrt(ms_norm)

        # Step 5: xhat and c_dot (wrapping signed 64-bit Q32.32)
        c_dot_u64 = 0
        xhat_row: list[int] = [0] * n
        u_row: list[int] = [0] * n
        for col in range(n):
            xv = row_x[col]
            num = (abs(xv) * Q_ONE) << s
            q = (num + (r >> 1)) // r
            xh = _to_i32(-q if xv < 0 else q)
            xhat_row[col] = xh
            xhat_mat[row, col] = np.int32(xh)

            u_c = _q16_mul_i32(row_dy[col], g_list[col])
            u_row[col] = u_c
            c_dot_u64 = (c_dot_u64 + (u_c * xh)) & 0xFFFFFFFFFFFFFFFF

        c_dot_i64 = c_dot_u64 - 0x10000000000000000 if (c_dot_u64 & 0x8000000000000000) else c_dot_u64

        # Step 6: c_mean_q16 = sign(c_dot) * ((round_half_up(|c_dot| / N) + 0x8000) >> 16)
        abs_cdot = (-c_dot_i64) & 0xFFFFFFFFFFFFFFFF if c_dot_i64 < 0 else c_dot_i64
        mean_q32 = (abs_cdot + (n >> 1)) // n
        cm_mag = ((mean_q32 + Q_HALF) >> Q_SHIFT) & 0xFFFFFFFF
        c_mean_q16 = _to_i32(-cm_mag if c_dot_i64 < 0 else cm_mag)

        # Step 7: dx[r, c] = (u_c - xhat_c * c_mean_q16) / rms
        for col in range(n):
            proj_c = _q16_mul_i32(xhat_row[col], c_mean_q16)
            diff_c = _to_i32(u_row[col] - proj_c)
            num_dx = (abs(diff_c) * Q_ONE) << s
            q_dx = (num_dx + (r >> 1)) // r
            dx_val = _to_i32(-q_dx if diff_c < 0 else q_dx)
            dx_out[row, col] = np.int32(dx_val)

    # Pass 2: dgamma[c] = round_half_up(sum_{r=0}^{M-1} i64(dy[r, c]) * i64(xhat[r, c]) >> 16)
    dy_u64 = dy_i32.astype("<i8").view("<u8")
    xh_u64 = xhat_mat.astype("<i8").view("<u8")
    dg_u64 = np.sum(dy_u64 * xh_u64, axis=0, dtype=np.uint64) + np.uint64(Q_HALF)
    dg_shifted = dg_u64.view("<i8") >> np.int64(Q_SHIFT)
    dg_out = (dg_shifted.view("<u8") & np.uint64(0xFFFFFFFF)).astype("<u4").view("<i4").copy()

    return dx_out, dg_out


def _unpack_rmsnorm_bwd_arg(
    arena: NockArena, arg_ref: int
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, int]:
    """Unpacks [m [n [eps_q32 [x_atom [gamma_atom dy_atom]]]]] or [m [n [eps_q32 [x_atom dy_atom]]]]."""
    m_ref, r1 = arena.split_cell(arg_ref)
    n_ref, r2 = arena.split_cell(r1)
    eps_ref, payload_ref = arena.split_cell(r2)

    m = arena.atom_to_int(m_ref)
    n = arena.atom_to_int(n_ref)
    eps_q32 = arena.atom_to_int(eps_ref)

    x_ref, rest_ref = arena.split_cell(payload_ref)
    x = _unpack_i32_atom(arena, x_ref, m * n).reshape((m, n))
    if arena.is_cell(rest_ref):
        g_ref, dy_ref = arena.split_cell(rest_ref)
        gamma: np.ndarray | None = _unpack_i32_atom(arena, g_ref, n)
        dy = _unpack_i32_atom(arena, dy_ref, m * n).reshape((m, n))
    else:
        gamma = None
        dy = _unpack_i32_atom(arena, rest_ref, m * n).reshape((m, n))
    return x, gamma, dy, eps_q32


def q16_rmsnorm_bwd_jet(arena: NockArena, arg_ref: int) -> int:
    """Nock jet for %rmsnorm_bwd; returns cell [dx_atom dgamma_atom]."""
    x, gamma, dy, eps_q32 = _unpack_rmsnorm_bwd_arg(arena, arg_ref)
    dx, dg = _compute_q16_rmsnorm_bwd_cpu(x, gamma, dy, eps_q32=eps_q32)
    return arena.cell(_pack_i32_array(arena, dx), _pack_i32_array(arena, dg))


def make_rmsnorm_bwd_jet(
    device_idx: int | None = None,
    dx_spv_words: np.ndarray | None = None,
    dgamma_spv_words: np.ndarray | None = None,
    local_size_x: int = 64,
) -> RmsNormBwdJetFn:
    """Returns a %rmsnorm_bwd jet reusing a persistent VulkanRmsNormBwdContext when device_idx is set."""
    vk_ctx: VulkanRmsNormBwdContext | None = None
    if device_idx is not None:
        dx_spv = (
            dx_spv_words
            if dx_spv_words is not None
            else SpirvQ16RmsNormBwdDxEmitter(local_size_x=local_size_x).emit()
        )
        dg_spv = (
            dgamma_spv_words
            if dgamma_spv_words is not None
            else SpirvQ16RmsNormBwdDgammaEmitter(local_size_x=local_size_x).emit()
        )
        vk_ctx = VulkanRmsNormBwdContext(
            dx_spv_words=dx_spv,
            dgamma_spv_words=dg_spv,
            device_idx=device_idx,
            local_size_x=local_size_x,
        )

    def _jet(arena: NockArena, arg_ref: int) -> int:
        x, gamma, dy, eps_q32 = _unpack_rmsnorm_bwd_arg(arena, arg_ref)
        if vk_ctx is None:
            dx, dg = _compute_q16_rmsnorm_bwd_cpu(x, gamma, dy, eps_q32=eps_q32)
        else:
            dx, dg = vk_ctx.run(x, gamma, dy, eps_q32=eps_q32)
        return arena.cell(_pack_i32_array(arena, dx), _pack_i32_array(arena, dg))

    _jet.vk_ctx = vk_ctx  # type: ignore[attr-defined]
    return _jet


__all__ = [
    "DEFAULT_EPS_Q32",
    "JET_TAG_RMSNORM_BWD",
    "NockArena",
    "NockEvaluator",
    "Q_ONE",
    "RmsNormBwdJetFn",
    "_compute_q16_rmsnorm_bwd_cpu",
    "make_rmsnorm_bwd_jet",
    "q16_rmsnorm_bwd_jet",
]

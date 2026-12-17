from __future__ import annotations

import hashlib
import numpy as np

from emit_q16_rmsnorm_bwd_spv import (
    DEFAULT_EPS_Q32,
    Q_ONE,
    SpirvQ16RmsNormBwdDgammaEmitter,
    SpirvQ16RmsNormBwdDxEmitter,
)
from emit_q16_silu_bwd_spv import SpirvQ16SiluBwdEmitter
from emit_q16_softmax_bwd_spv import SpirvQ16SoftmaxBwdEmitter
from nock_matmul_jet import NockArena, NockEvaluator, _pack_i32_array, _unpack_i32_atom
from nock_rmsnorm_bwd_jet import JET_TAG_RMSNORM_BWD, make_rmsnorm_bwd_jet
from nock_silu_bwd_jet import JET_TAG_SILU_BWD, make_silu_bwd_jet
from nock_softmax_bwd_jet import JET_TAG_SOFTMAX_BWD, make_softmax_bwd_jet
from nock_softmax_jet import _compute_q16_softmax_cpu
from vk_matmul_runner import enumerate_gpus

Q16_MIN = -0x80000000
Q16_MAX = 0x7FFFFFFF
NEAR_SAT_THRESH = int(0.9 * 0x80000000)


def quantize_q16(arr: np.ndarray) -> np.ndarray:
    scaled = np.round(np.asarray(arr, dtype=np.float64) * Q_ONE)
    return np.clip(scaled, Q16_MIN, Q16_MAX).astype(np.int64).astype("<i4")


def dequantize_q16(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype="<i4").astype(np.float64) / float(Q_ONE)


def sha256_i32(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype="<i4").tobytes()).hexdigest()


def error_stats(q16_arr: np.ndarray, f64_ref: np.ndarray) -> dict[str, float | int]:
    q_f = dequantize_q16(q16_arr)
    ref = np.asarray(f64_ref, dtype=np.float64)
    if q_f.size == 0:
        return {"mse": 0.0, "mae": 0.0, "max_abs": 0.0, "max_ulp": 0.0, "wrap": 0, "near_sat": 0}
    diff = np.abs(q_f - ref)
    abs_i64 = np.abs(np.asarray(q16_arr, dtype="<i4").astype(np.int64))
    ref_scaled = np.round(ref * Q_ONE)
    wrap = int(np.sum((ref_scaled < Q16_MIN) | (ref_scaled > Q16_MAX)))
    near_sat = int(np.sum(abs_i64 >= NEAR_SAT_THRESH))
    return {
        "mse": float(np.mean(diff**2)),
        "mae": float(np.mean(diff)),
        "max_abs": float(np.max(diff)),
        "max_ulp": float(np.max(diff) * Q_ONE),
        "wrap": wrap,
        "near_sat": near_sat,
    }


def _eval_jet(arena: NockArena, ev: NockEvaluator, tag: int, arg_ref: int) -> int:
    formula_ref = arena.from_py([11, [tag, [0, 1]], [1, 0]])
    return ev.tar(arg_ref, formula_ref)


def run_silu_bwd_jet(
    jet_fn, x: np.ndarray, dy: np.ndarray
) -> np.ndarray:
    arena = NockArena()
    ev = NockEvaluator(arena)
    ev.register_jet(JET_TAG_SILU_BWD, jet_fn)
    n = int(x.size)
    arg_ref = arena.cell(
        arena.atom_from_int(n),
        arena.cell(_pack_i32_array(arena, x), _pack_i32_array(arena, dy)),
    )
    out_ref = _eval_jet(arena, ev, JET_TAG_SILU_BWD, arg_ref)
    return _unpack_i32_atom(arena, out_ref, n).reshape(x.shape)


def run_softmax_bwd_jet(
    jet_fn, p: np.ndarray, dy: np.ndarray
) -> np.ndarray:
    arena = NockArena()
    ev = NockEvaluator(arena)
    ev.register_jet(JET_TAG_SOFTMAX_BWD, jet_fn)
    m, n = p.shape
    arg_ref = arena.cell(
        arena.atom_from_int(m),
        arena.cell(
            arena.atom_from_int(n),
            arena.cell(_pack_i32_array(arena, p), _pack_i32_array(arena, dy)),
        ),
    )
    out_ref = _eval_jet(arena, ev, JET_TAG_SOFTMAX_BWD, arg_ref)
    return _unpack_i32_atom(arena, out_ref, m * n).reshape((m, n))


def run_rmsnorm_bwd_jet(
    jet_fn,
    x: np.ndarray,
    gamma: np.ndarray | None,
    dy: np.ndarray,
    eps_q32: int = DEFAULT_EPS_Q32,
) -> tuple[np.ndarray, np.ndarray]:
    arena = NockArena()
    ev = NockEvaluator(arena)
    ev.register_jet(JET_TAG_RMSNORM_BWD, jet_fn)
    m, n = x.shape
    x_ref = _pack_i32_array(arena, x)
    dy_ref = _pack_i32_array(arena, dy)
    if gamma is not None:
        payload = arena.cell(x_ref, arena.cell(_pack_i32_array(arena, gamma), dy_ref))
    else:
        payload = arena.cell(x_ref, dy_ref)
    arg_ref = arena.cell(
        arena.atom_from_int(m),
        arena.cell(arena.atom_from_int(n), arena.cell(arena.atom_from_int(eps_q32), payload)),
    )
    out_cell = _eval_jet(arena, ev, JET_TAG_RMSNORM_BWD, arg_ref)
    dx_ref, dg_ref = arena.split_cell(out_cell)
    dx = _unpack_i32_atom(arena, dx_ref, m * n).reshape((m, n))
    dg = _unpack_i32_atom(arena, dg_ref, n)
    return dx, dg


# =============================================================================
# Float64 analytical backward references & finite-difference checks
# =============================================================================


def f64_silu_fwd(x: np.ndarray) -> np.ndarray:
    s = 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
    return x * s


def f64_silu_bwd(x: np.ndarray, dy: np.ndarray) -> np.ndarray:
    s = 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
    return dy * (s * (1.0 + x * (1.0 - s)))


def f64_softmax_fwd(z: np.ndarray) -> np.ndarray:
    z_shift = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z_shift)
    return e / np.sum(e, axis=-1, keepdims=True)


def f64_softmax_bwd(p: np.ndarray, dy: np.ndarray) -> np.ndarray:
    dot = np.sum(p * dy, axis=-1, keepdims=True)
    return p * (dy - dot)


def f64_rmsnorm_fwd(x: np.ndarray, gamma: np.ndarray, eps: float) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * gamma


def f64_rmsnorm_bwd(
    x: np.ndarray, gamma: np.ndarray, dy: np.ndarray, eps: float
) -> tuple[np.ndarray, np.ndarray]:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    xhat = x / rms
    u = dy * gamma
    c_mean = np.mean(u * xhat, axis=-1, keepdims=True)
    dx = (u - xhat * c_mean) / rms
    dgamma = np.sum(dy * xhat, axis=0)
    return dx, dgamma


def run_finite_diff_sanity() -> None:
    rng = np.random.default_rng(7)
    h = 1e-6

    # 1. SiLU finite difference
    x = rng.normal(0.0, 1.5, size=(4, 8))
    dy = rng.normal(0.0, 1.0, size=(4, 8))
    dx_ana = f64_silu_bwd(x, dy)
    dx_fd = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        xp = x.copy(); xp[idx] += h
        xm = x.copy(); xm[idx] -= h
        dx_fd[idx] = np.sum((f64_silu_fwd(xp) - f64_silu_fwd(xm)) * dy) / (2 * h)
    err_silu = float(np.max(np.abs(dx_ana - dx_fd)))
    assert err_silu < 1e-7, f"SiLU finite-diff mismatch: {err_silu}"

    # 2. Softmax finite difference
    z = rng.normal(0.0, 1.5, size=(4, 8))
    p = f64_softmax_fwd(z)
    dz_ana = f64_softmax_bwd(p, dy)
    dz_fd = np.zeros_like(z)
    for idx in np.ndindex(z.shape):
        zp = z.copy(); zp[idx] += h
        zm = z.copy(); zm[idx] -= h
        dz_fd[idx] = np.sum((f64_softmax_fwd(zp) - f64_softmax_fwd(zm)) * dy) / (2 * h)
    err_sm = float(np.max(np.abs(dz_ana - dz_fd)))
    assert err_sm < 1e-7, f"Softmax finite-diff mismatch: {err_sm}"

    # 3. RMSNorm finite difference (dx and dgamma)
    g = rng.normal(1.0, 0.3, size=(8,))
    eps = DEFAULT_EPS_Q32 / float(1 << 32)
    dx_rm_ana, dg_rm_ana = f64_rmsnorm_bwd(x, g, dy, eps)
    dx_rm_fd = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        xp = x.copy(); xp[idx] += h
        xm = x.copy(); xm[idx] -= h
        dx_rm_fd[idx] = np.sum((f64_rmsnorm_fwd(xp, g, eps) - f64_rmsnorm_fwd(xm, g, eps)) * dy) / (2 * h)
    dg_rm_fd = np.zeros_like(g)
    for c in range(g.size):
        gp = g.copy(); gp[c] += h
        gm = g.copy(); gm[c] -= h
        dg_rm_fd[c] = np.sum((f64_rmsnorm_fwd(x, gp, eps) - f64_rmsnorm_fwd(x, gm, eps)) * dy) / (2 * h)
    err_rm_dx = float(np.max(np.abs(dx_rm_ana - dx_rm_fd)))
    err_rm_dg = float(np.max(np.abs(dg_rm_ana - dg_rm_fd)))
    assert err_rm_dx < 1e-7 and err_rm_dg < 1e-7, f"RMSNorm FD mismatch: {err_rm_dx}, {err_rm_dg}"

    print(
        f"Finite-difference sanity (f64): "
        f"silu={err_silu:.2e}, softmax={err_sm:.2e}, "
        f"rmsnorm_dx={err_rm_dx:.2e}, rmsnorm_dg={err_rm_dg:.2e} -> OK"
    )


def main() -> None:
    gpus = enumerate_gpus()
    print("Detected Vulkan GPUs:", gpus)
    run_finite_diff_sanity()

    silu_spv = SpirvQ16SiluBwdEmitter(local_size_x=64).emit()
    sm_spv = SpirvQ16SoftmaxBwdEmitter(local_size_x=64).emit()
    rm_dx_spv = SpirvQ16RmsNormBwdDxEmitter(local_size_x=64).emit()
    rm_dg_spv = SpirvQ16RmsNormBwdDgammaEmitter(local_size_x=64).emit()

    targets: list[tuple[str, int | None]] = [("CPU", None)] + [
        (f"GPU {int(g['index'])} ({g['name']})", int(g["index"])) for g in gpus
    ]
    parity_tag = "CPU=GPU OK" if gpus else "CPU only (no Vulkan GPUs detected)"

    silu_jets = [
        (name, make_silu_bwd_jet(device_idx=idx, spv_words=silu_spv))
        for name, idx in targets
    ]
    sm_jets = [
        (name, make_softmax_bwd_jet(device_idx=idx, spv_words=sm_spv))
        for name, idx in targets
    ]
    rm_jets = [
        (
            name,
            make_rmsnorm_bwd_jet(
                device_idx=idx, dx_spv_words=rm_dx_spv, dgamma_spv_words=rm_dg_spv
            ),
        )
        for name, idx in targets
    ]

    rng = np.random.default_rng(2026)
    shapes = [(16, 64), (32, 128), (8, 256)]
    grad_scales = [("small_1e-3", 1e-3), ("normal_1.0", 1.0), ("large_10.0", 10.0)]

    try:
        # ---------------------------------------------------------------------
        # 1. SiLU Backward
        # ---------------------------------------------------------------------
        print("\n=== SiLU Backward (JET_TAG_SILU_BWD) ===")
        for shape in shapes:
            for sname, gscale in grad_scales:
                x_f = rng.normal(0.0, 2.5, size=shape)
                dy_f = rng.normal(0.0, gscale, size=shape)
                x_q = quantize_q16(x_f)
                dy_q = quantize_q16(dy_f)
                ref = f64_silu_bwd(dequantize_q16(x_q), dequantize_q16(dy_q))

                outs = {name: run_silu_bwd_jet(jet, x_q, dy_q) for name, jet in silu_jets}
                hashes = {name: sha256_i32(arr) for name, arr in outs.items()}
                if len(set(hashes.values())) != 1:
                    raise AssertionError(f"silu_bwd parity failed on {shape} {sname}: {hashes}")
                st = error_stats(outs["CPU"], ref)
                print(
                    f"  shape={str(shape):<10} scale={sname:<10} | {parity_tag} ({hashes['CPU'][:10]}...) | "
                    f"MSE={st['mse']:.2e} MAE={st['mae']:.2e} MaxAbs={st['max_abs']:.2e} "
                    f"MaxULP={st['max_ulp']:6.2f} Wrap={st['wrap']} NearSat={st['near_sat']}"
                )

        # Edge cases for silu_bwd: empty, non-contiguous, cutoff/INT32 extremes
        x_ext = np.array(
            [Q16_MIN, -20 * Q_ONE, -16 * Q_ONE, -Q_ONE, 0, Q_ONE, 16 * Q_ONE, Q16_MAX],
            dtype="<i4",
        )
        dy_ext = quantize_q16(np.array([1.5, -2.0, 0.5, 3.0, -1.0, 2.5, -4.0, 1.25]))
        for label, xa, dya in [
            ("empty_(0,16)", np.zeros((0, 16), dtype="<i4"), np.zeros((0, 16), dtype="<i4")),
            ("noncontig_T", quantize_q16(rng.normal(0, 2, (8, 12))).T, quantize_q16(rng.normal(0, 1, (8, 12))).T),
            ("extremes", x_ext, dy_ext),
        ]:
            outs = {name: run_silu_bwd_jet(jet, xa, dya) for name, jet in silu_jets}
            hashes = {name: sha256_i32(arr) for name, arr in outs.items()}
            assert len(set(hashes.values())) == 1, f"silu_bwd edge {label} failed: {hashes}"
        print(f"  Edge cases (empty, non-contiguous, INT32 extremes): {parity_tag}")

        # ---------------------------------------------------------------------
        # 2. Softmax Backward
        # ---------------------------------------------------------------------
        print("\n=== Softmax Backward (JET_TAG_SOFTMAX_BWD) ===")
        for shape in shapes:
            for sname, gscale in grad_scales:
                z_q = quantize_q16(rng.normal(0.0, 2.0, size=shape))
                p_q = _compute_q16_softmax_cpu(z_q)
                dy_q = quantize_q16(rng.normal(0.0, gscale, size=shape))
                ref = f64_softmax_bwd(dequantize_q16(p_q), dequantize_q16(dy_q))

                outs = {name: run_softmax_bwd_jet(jet, p_q, dy_q) for name, jet in sm_jets}
                hashes = {name: sha256_i32(arr) for name, arr in outs.items()}
                if len(set(hashes.values())) != 1:
                    raise AssertionError(f"softmax_bwd parity failed on {shape} {sname}: {hashes}")
                st = error_stats(outs["CPU"], ref)
                print(
                    f"  shape={str(shape):<10} scale={sname:<10} | {parity_tag} ({hashes['CPU'][:10]}...) | "
                    f"MSE={st['mse']:.2e} MAE={st['mae']:.2e} MaxAbs={st['max_abs']:.2e} "
                    f"MaxULP={st['max_ulp']:6.2f} Wrap={st['wrap']} NearSat={st['near_sat']}"
                )

        for label, pa, dya in [
            ("empty_(0,16)", np.zeros((0, 16), dtype="<i4"), np.zeros((0, 16), dtype="<i4")),
            ("noncontig_T", _compute_q16_softmax_cpu(quantize_q16(rng.normal(0, 1, (8, 12)))).T, quantize_q16(rng.normal(0, 1, (8, 12))).T),
        ]:
            outs = {name: run_softmax_bwd_jet(jet, pa, dya) for name, jet in sm_jets}
            hashes = {name: sha256_i32(arr) for name, arr in outs.items()}
            assert len(set(hashes.values())) == 1, f"softmax_bwd edge {label} failed: {hashes}"
        print(f"  Edge cases (empty, non-contiguous): {parity_tag}")

        # ---------------------------------------------------------------------
        # 3. RMSNorm Backward
        # ---------------------------------------------------------------------
        print("\n=== RMSNorm Backward (JET_TAG_RMSNORM_BWD) ===")
        eps_f = DEFAULT_EPS_Q32 / float(1 << 32)
        for shape in shapes:
            m, n = shape
            for sname, gscale in grad_scales:
                x_q = quantize_q16(rng.normal(0.0, 2.0, size=shape))
                g_q = quantize_q16(rng.normal(1.0, 0.25, size=(n,)))
                dy_q = quantize_q16(rng.normal(0.0, gscale, size=shape))
                ref_dx, ref_dg = f64_rmsnorm_bwd(
                    dequantize_q16(x_q), dequantize_q16(g_q), dequantize_q16(dy_q), eps_f
                )

                outs = {
                    name: run_rmsnorm_bwd_jet(jet, x_q, g_q, dy_q, eps_q32=DEFAULT_EPS_Q32)
                    for name, jet in rm_jets
                }
                dx_hashes = {name: sha256_i32(pair[0]) for name, pair in outs.items()}
                dg_hashes = {name: sha256_i32(pair[1]) for name, pair in outs.items()}
                if len(set(dx_hashes.values())) != 1:
                    raise AssertionError(f"rmsnorm_bwd dx parity failed on {shape} {sname}: {dx_hashes}")
                if len(set(dg_hashes.values())) != 1:
                    raise AssertionError(f"rmsnorm_bwd dg parity failed on {shape} {sname}: {dg_hashes}")

                st_dx = error_stats(outs["CPU"][0], ref_dx)
                st_dg = error_stats(outs["CPU"][1], ref_dg)
                print(
                    f"  shape={str(shape):<10} scale={sname:<10} | {parity_tag} "
                    f"(dx={dx_hashes['CPU'][:8]}.., dg={dg_hashes['CPU'][:8]}..)\n"
                    f"    dx    : MSE={st_dx['mse']:.2e} MAE={st_dx['mae']:.2e} "
                    f"MaxAbs={st_dx['max_abs']:.2e} MaxULP={st_dx['max_ulp']:6.2f} "
                    f"Wrap={st_dx['wrap']} NearSat={st_dx['near_sat']}\n"
                    f"    dgamma: MSE={st_dg['mse']:.2e} MAE={st_dg['mae']:.2e} "
                    f"MaxAbs={st_dg['max_abs']:.2e} MaxULP={st_dg['max_ulp']:6.2f} "
                    f"Wrap={st_dg['wrap']} NearSat={st_dg['near_sat']}"
                )

        # Edge cases for rmsnorm_bwd: empty, gamma=None, all-zero row, non-contiguous
        for label, xa, ga, dya in [
            ("empty_(0,16)", np.zeros((0, 16), dtype="<i4"), np.ones((16,), dtype="<i4") * Q_ONE, np.zeros((0, 16), dtype="<i4")),
            ("gamma_none", quantize_q16(rng.normal(0, 1, (4, 16))), None, quantize_q16(rng.normal(0, 1, (4, 16)))),
            ("zero_row", np.zeros((4, 16), dtype="<i4"), quantize_q16(np.ones(16)), quantize_q16(rng.normal(0, 1, (4, 16)))),
            ("noncontig_T", quantize_q16(rng.normal(0, 1, (8, 12))).T, quantize_q16(np.ones(8)), quantize_q16(rng.normal(0, 1, (8, 12))).T),
        ]:
            outs = {name: run_rmsnorm_bwd_jet(jet, xa, ga, dya) for name, jet in rm_jets}
            dx_h = {name: sha256_i32(pair[0]) for name, pair in outs.items()}
            dg_h = {name: sha256_i32(pair[1]) for name, pair in outs.items()}
            assert len(set(dx_h.values())) == 1, f"rmsnorm_bwd dx edge {label} failed: {dx_h}"
            assert len(set(dg_h.values())) == 1, f"rmsnorm_bwd dg edge {label} failed: {dg_h}"
        print(f"  Edge cases (empty, gamma=None, zero_row, non-contiguous): {parity_tag}")

        if gpus:
            print("\nALL 3 BACKWARD KERNELS PASSED: 100% CPU <-> GPU SHA-256 BIT-FOR-BIT PARITY!")
        else:
            print("\nALL 3 BACKWARD KERNELS RAN ON CPU ONLY (no Vulkan GPUs detected).")
    finally:
        for group in (silu_jets, sm_jets, rm_jets):
            for _, jet in group:
                vk_ctx = getattr(jet, "vk_ctx", None)
                if vk_ctx is not None:
                    vk_ctx.close()


if __name__ == "__main__":
    main()

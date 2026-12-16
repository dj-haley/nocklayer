from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any
import numpy as np

from emit_q16_matmul_spv import SpirvQ16MatmulEmitter
from emit_q16_rmsnorm_spv import DEFAULT_EPS_Q32, SpirvQ16RmsNormEmitter
from emit_q16_softmax_spv import SpirvQ16SoftmaxEmitter
from nock_matmul_jet import _compute_q16_matmul_cpu
from nock_rmsnorm_jet import _compute_q16_rmsnorm_cpu
from nock_softmax_jet import _compute_q16_softmax_cpu
from vk_matmul_runner import VulkanMatmulContext, enumerate_gpus
from vk_rmsnorm_runner import VulkanRmsNormContext
from vk_softmax_runner import VulkanSoftmaxContext

Q_ONE = 1 << 16  # 65536
Q16_MIN_INT = -0x80000000
Q16_MAX_INT = 0x7FFFFFFF
Q16_MIN_F64 = Q16_MIN_INT / float(Q_ONE)  # -32768.0
Q16_MAX_F64 = Q16_MAX_INT / float(Q_ONE)  # 32767.99998474121
NEAR_SAT_THRESH = int(0.9 * 0x80000000)


def quantize_q16(arr: np.ndarray) -> np.ndarray:
    scaled = np.round(np.asarray(arr, dtype=np.float64) * Q_ONE)
    return np.clip(scaled, Q16_MIN_INT, Q16_MAX_INT).astype(np.int64).astype("<i4")


def dequantize_q16(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype="<i4").astype(np.float64) / float(Q_ONE)


def sha256_i32(arr: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(arr, dtype="<i4").tobytes()).hexdigest()


def f64_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.asarray(a, dtype=np.float64) @ np.asarray(b, dtype=np.float64)


def f64_softmax(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    shifted = x64 - np.max(x64, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def f64_rmsnorm(
    x: np.ndarray,
    gamma: np.ndarray | None = None,
    eps_q32: int = DEFAULT_EPS_Q32,
) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    eps64 = float(eps_q32) / float(1 << 32)
    rms = np.sqrt(np.mean(x64 * x64, axis=1, keepdims=True) + eps64)
    y = x64 / rms
    if gamma is not None:
        y = y * np.asarray(gamma, dtype=np.float64)
    return y


def compute_metrics(
    q16_out: np.ndarray,
    ref_f64: np.ndarray,
    *,
    is_softmax: bool = False,
) -> dict[str, Any]:
    q16_i32 = np.asarray(q16_out, dtype="<i4")
    got_f64 = dequantize_q16(q16_i32)
    ref = np.asarray(ref_f64, dtype=np.float64)

    diff = got_f64 - ref
    abs_diff = np.abs(diff)
    mse = float(np.mean(diff * diff))
    mae = float(np.mean(abs_diff))
    max_abs = float(np.max(abs_diff))
    max_ulp = max_abs * float(Q_ONE)

    # Guarded max relative error (ignore near-zero reference values < 1e-12)
    nonzero_mask = np.abs(ref) >= 1e-12
    if np.any(nonzero_mask):
        max_rel = float(np.max(abs_diff[nonzero_mask] / np.abs(ref[nonzero_mask])))
    else:
        max_rel = 0.0

    # <i4 wrap/overflow (reference outside representable Q16.16 range) & near-saturation
    wrap_overflow_count = int(np.sum((ref < Q16_MIN_F64) | (ref > Q16_MAX_F64)))
    near_sat_count = int(np.sum(np.abs(q16_i32.astype(np.int64)) >= NEAR_SAT_THRESH))

    metrics: dict[str, Any] = {
        "num_elements": int(q16_i32.size),
        "mse": mse,
        "mae": mae,
        "max_abs_err": max_abs,
        "max_rel_err": max_rel,
        "max_ulp_err": max_ulp,
        "wrap_overflow_count": wrap_overflow_count,
        "near_sat_count": near_sat_count,
    }

    if is_softmax:
        # KL(P_ref || P_q16) per row; floor P_q16 at 1e-15 when zero-underflow occurs
        eps_kl = 1e-15
        p_ref = np.clip(ref, 0.0, 1.0)
        p_got = np.clip(got_f64, eps_kl, 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(p_ref > 0.0, p_ref * np.log(p_ref / p_got), 0.0)
        kl_per_row = np.sum(terms, axis=1)
        row_sum_drift_ulp = float(np.max(np.abs(np.sum(got_f64, axis=1) - 1.0)) * Q_ONE)

        zero_underflow_all = int(np.sum((ref > 0.0) & (q16_i32 == 0)))
        zero_underflow_representable = int(
            np.sum((ref >= (0.5 / float(Q_ONE))) & (q16_i32 == 0))
        )
        metrics["kl_mean"] = float(np.mean(kl_per_row))
        metrics["kl_max"] = float(np.max(kl_per_row))
        metrics["zero_underflow_count"] = zero_underflow_all
        metrics["zero_underflow_ge_half_ulp"] = zero_underflow_representable
        metrics["max_row_sum_drift_ulp"] = row_sum_drift_ulp

    return metrics


def format_row(rec: dict[str, Any]) -> str:
    m = rec["metrics"]
    parity_str = "CPU=GPU" if rec["gpu_parity"] is True else ("CPU-only" if rec["gpu_parity"] is None else "MISMATCH!")
    base = (
        f"  {rec['case']:<38} | {rec['shape']:<12} | "
        f"MSE={m['mse']:.3e} | MAE={m['mae']:.3e} | "
        f"MaxAbs={m['max_abs_err']:.3e} | MaxRel={m['max_rel_err']:.3e} | "
        f"MaxULP={m['max_ulp_err']:7.3f} | "
        f"Wrap={m['wrap_overflow_count']:<3} NearSat={m['near_sat_count']:<3} | {parity_str}"
    )
    if "kl_mean" in m:
        base += (
            f" | KL(mean/max)={m['kl_mean']:.3e}/{m['kl_max']:.3e}"
            f" | ZeroUF={m['zero_underflow_count']}(>=0.5ULP:{m['zero_underflow_ge_half_ulp']})"
            f" | SumDrift={m['max_row_sum_drift_ulp']:.2f}ULP"
        )
    return base


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure Q16.16 numerical error (loss) vs float64 for matmul, softmax, RMSNorm, and chains."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("loss_report.json"),
        help="Path to save the JSON evaluation summary (default: loss_report.json).",
    )
    parser.add_argument("--seed", type=int, default=2026, help="PRNG seed.")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    gpus = enumerate_gpus()
    print("Detected Vulkan GPUs:", gpus)

    vk_mm_ctxs: list[tuple[str, VulkanMatmulContext]] = []
    vk_sm_ctxs: list[tuple[str, VulkanSoftmaxContext]] = []
    vk_rn_ctxs: list[tuple[str, VulkanRmsNormContext]] = []

    if gpus:
        mm_spv = SpirvQ16MatmulEmitter(local_size_x=8, local_size_y=8, q_shift=16).emit()
        sm_spv = SpirvQ16SoftmaxEmitter(local_size_x=64).emit()
        rn_spv = SpirvQ16RmsNormEmitter(local_size_x=64).emit()
        for g in gpus:
            idx = int(g["index"])
            label = f"GPU {idx} ({g['name']})"
            vk_mm_ctxs.append((label, VulkanMatmulContext(mm_spv, device_idx=idx)))
            vk_sm_ctxs.append((label, VulkanSoftmaxContext(sm_spv, device_idx=idx)))
            vk_rn_ctxs.append((label, VulkanRmsNormContext(rn_spv, device_idx=idx)))

    records: list[dict[str, Any]] = []

    def record_result(
        group: str,
        case: str,
        shape: str,
        cpu_out: np.ndarray,
        gpu_outs: dict[str, np.ndarray],
        ref_f64: np.ndarray,
        *,
        is_softmax: bool = False,
    ) -> None:
        cpu_hash = sha256_i32(cpu_out)
        gpu_hashes = {name: sha256_i32(arr) for name, arr in gpu_outs.items()}
        if not gpu_hashes:
            gpu_parity: bool | None = None
        else:
            gpu_parity = all(h == cpu_hash for h in gpu_hashes.values())
            if not gpu_parity:
                raise AssertionError(
                    f"CPU/GPU hash mismatch in [{group}] {case}: cpu={cpu_hash}, gpu={gpu_hashes}"
                )
        metrics = compute_metrics(cpu_out, ref_f64, is_softmax=is_softmax)
        rec = {
            "group": group,
            "case": case,
            "shape": shape,
            "cpu_sha256": cpu_hash,
            "gpu_sha256": gpu_hashes,
            "gpu_parity": gpu_parity,
            "metrics": metrics,
        }
        records.append(rec)

    try:
        # =====================================================================
        # 1. MATMUL
        # =====================================================================
        mm_cases = [
            ("std 16x16x16 N(0, 0.25)", 16, 16, 16, 0.25),
            ("std 64x64x64 N(0, 0.25)", 64, 64, 64, 0.25),
            ("transformer proj 32x128x64 N(0, 0.15)", 32, 128, 64, 0.15),
            ("tight/small 32x32x32 N(0, 1e-3)", 32, 32, 32, 1e-3),
            ("large range 16x64x16 U[-15, 15]", 16, 64, 16, -15.0),
            ("wrap-stress 8x32x8 U[-120, 120]", 8, 32, 8, -120.0),
        ]
        for label, m, k, n, scale in mm_cases:
            if scale > 0:
                a_f = rng.normal(0.0, scale, size=(m, k))
                b_f = rng.normal(0.0, scale, size=(k, n))
            else:
                hi = -scale
                a_f = rng.uniform(-hi, hi, size=(m, k))
                b_f = rng.uniform(-hi, hi, size=(k, n))
            a_q = quantize_q16(a_f)
            b_q = quantize_q16(b_f)
            ref = f64_matmul(dequantize_q16(a_q), dequantize_q16(b_q))
            cpu_out = _compute_q16_matmul_cpu(a_q, b_q, q_shift=16)
            gpu_outs = {name: ctx.run(a_q, b_q) for name, ctx in vk_mm_ctxs}
            record_result("matmul", label, f"{m}x{k}x{n}", cpu_out, gpu_outs, ref)

        # =====================================================================
        # 2. SOFTMAX
        # =====================================================================
        sm_cases = [
            ("std 16x16 N(0, 1.0)", 16, 16, "normal", 1.0),
            ("std 32x64 N(0, 1.5)", 32, 64, "normal", 1.5),
            ("std 16x128 N(0, 2.0)", 16, 128, "normal", 2.0),
            ("wide rows 4x512 N(0, 1.0)", 4, 512, "normal", 1.0),
            ("tight/small 16x32 U[-1e-3, 1e-3]", 16, 32, "uniform", 1e-3),
            ("large range 16x64 U[-20, 20]", 16, 64, "uniform", 20.0),
            ("extreme range 8x64 U[-100, 100]", 8, 64, "uniform", 100.0),
        ]
        for label, m, n, dist, scale in sm_cases:
            x_f = (
                rng.normal(0.0, scale, size=(m, n))
                if dist == "normal"
                else rng.uniform(-scale, scale, size=(m, n))
            )
            x_q = quantize_q16(x_f)
            ref = f64_softmax(dequantize_q16(x_q))
            cpu_out = _compute_q16_softmax_cpu(x_q)
            gpu_outs = {name: ctx.run(x_q) for name, ctx in vk_sm_ctxs}
            record_result("softmax", label, f"{m}x{n}", cpu_out, gpu_outs, ref, is_softmax=True)

        # =====================================================================
        # 3. RMSNORM
        # =====================================================================
        rn_cases = [
            ("std 16x64 no gamma N(0, 1.0)", 16, 64, "normal", 1.0, False, 1.0, DEFAULT_EPS_Q32),
            ("std 32x128 affine gamma N(0, 1.0)", 32, 128, "normal", 1.0, True, 1.5, DEFAULT_EPS_Q32),
            ("wide rows 4x512 affine gamma", 4, 512, "normal", 1.0, True, 1.2, DEFAULT_EPS_Q32),
            ("tight/small 16x32 U[-1e-3, 1e-3]", 16, 32, "uniform", 1e-3, False, 1.0, 1),
            ("large range 16x64 U[-500, 500]", 16, 64, "uniform", 500.0, True, 2.0, DEFAULT_EPS_Q32),
            ("extreme range 8x64 U[-10000, 10000]", 8, 64, "uniform", 10000.0, True, 1.5, DEFAULT_EPS_Q32),
            ("near-sat/wrap gamma=20000 4x16", 4, 16, "normal", 1.0, True, 20000.0, DEFAULT_EPS_Q32),
        ]
        for label, m, n, dist, scale, use_gamma, g_scale, eps_q32 in rn_cases:
            x_f = (
                rng.normal(0.0, scale, size=(m, n))
                if dist == "normal"
                else rng.uniform(-scale, scale, size=(m, n))
            )
            x_q = quantize_q16(x_f)
            if use_gamma:
                g_f = rng.uniform(0.5 * g_scale, g_scale, size=(n,)) * rng.choice([-1.0, 1.0], size=(n,))
                g_q: np.ndarray | None = quantize_q16(g_f)
                g_ref: np.ndarray | None = dequantize_q16(g_q)
            else:
                g_q = None
                g_ref = None
            ref = f64_rmsnorm(dequantize_q16(x_q), gamma=g_ref, eps_q32=eps_q32)
            cpu_out = _compute_q16_rmsnorm_cpu(x_q, gamma=g_q, eps_q32=eps_q32)
            gpu_outs = {
                name: ctx.run(x_q, gamma=g_q, eps_q32=eps_q32) for name, ctx in vk_rn_ctxs
            }
            record_result("rmsnorm", label, f"{m}x{n}", cpu_out, gpu_outs, ref)

        # =====================================================================
        # 4. CHAINED: MATMUL -> RMSNORM
        # =====================================================================
        chain_mr_cases = [
            ("std 32x64x64 -> RMSNorm(gamma)", 32, 64, 64, 0.25, True),
            ("wide 16x256x128 -> RMSNorm(gamma)", 16, 256, 128, 0.15, True),
            ("small 16x64x64 -> RMSNorm(no gamma)", 16, 64, 64, 0.02, False),
            ("large 16x64x64 -> RMSNorm(gamma)", 16, 64, 64, 3.0, True),
        ]
        for label, m, k, n, scale, use_gamma in chain_mr_cases:
            a_q = quantize_q16(rng.normal(0.0, scale, size=(m, k)))
            b_q = quantize_q16(rng.normal(0.0, scale, size=(k, n)))
            g_q = quantize_q16(rng.uniform(0.5, 1.5, size=(n,))) if use_gamma else None
            g_ref = dequantize_q16(g_q) if g_q is not None else None

            ref = f64_rmsnorm(
                f64_matmul(dequantize_q16(a_q), dequantize_q16(b_q)),
                gamma=g_ref,
                eps_q32=DEFAULT_EPS_Q32,
            )
            cpu_mm = _compute_q16_matmul_cpu(a_q, b_q, q_shift=16)
            cpu_out = _compute_q16_rmsnorm_cpu(cpu_mm, gamma=g_q, eps_q32=DEFAULT_EPS_Q32)

            gpu_outs = {}
            for (name, mm_ctx), (_, rn_ctx) in zip(vk_mm_ctxs, vk_rn_ctxs):
                g_mm = mm_ctx.run(a_q, b_q)
                gpu_outs[name] = rn_ctx.run(g_mm, gamma=g_q, eps_q32=DEFAULT_EPS_Q32)
            record_result("chain:matmul->rmsnorm", label, f"{m}x{k}x{n}", cpu_out, gpu_outs, ref)

        # =====================================================================
        # 5. CHAINED: MATMUL -> SOFTMAX
        # =====================================================================
        chain_ms_cases = [
            ("attn 32x64x32 (scaled Q@K^T)", 32, 64, 32, 1.0 / np.sqrt(8.0)),
            ("wide attn 8x64x512 (scaled)", 8, 64, 512, 1.0 / np.sqrt(8.0)),
            ("tight logits 16x32x64", 16, 32, 64, 0.02),
            ("sharp logits 16x64x64", 16, 64, 64, 0.75),
        ]
        for label, m, k, n, scale in chain_ms_cases:
            a_q = quantize_q16(rng.normal(0.0, scale, size=(m, k)))
            b_q = quantize_q16(rng.normal(0.0, scale, size=(k, n)))

            ref = f64_softmax(f64_matmul(dequantize_q16(a_q), dequantize_q16(b_q)))
            cpu_mm = _compute_q16_matmul_cpu(a_q, b_q, q_shift=16)
            cpu_out = _compute_q16_softmax_cpu(cpu_mm)

            gpu_outs = {}
            for (name, mm_ctx), (_, sm_ctx) in zip(vk_mm_ctxs, vk_sm_ctxs):
                g_mm = mm_ctx.run(a_q, b_q)
                gpu_outs[name] = sm_ctx.run(g_mm)
            record_result(
                "chain:matmul->softmax",
                label,
                f"{m}x{k}x{n}",
                cpu_out,
                gpu_outs,
                ref,
                is_softmax=True,
            )

    finally:
        for _, ctx in vk_mm_ctxs:
            ctx.close()
        for _, ctx in vk_sm_ctxs:
            ctx.close()
        for _, ctx in vk_rn_ctxs:
            ctx.close()

    # Print formatted summary grouped by op / chain
    groups_order = [
        "matmul",
        "softmax",
        "rmsnorm",
        "chain:matmul->rmsnorm",
        "chain:matmul->softmax",
    ]
    for grp in groups_order:
        print(f"\n=== {grp.upper()} ===")
        for rec in records:
            if rec["group"] == grp:
                print(format_row(rec))

    summary_payload = {
        "seed": args.seed,
        "detected_gpus": gpus,
        "all_gpu_parity": all(r["gpu_parity"] is not False for r in records),
        "records": records,
    }
    args.out.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full JSON report to {args.out}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import hashlib
import math
import numpy as np

from emit_q16_rmsnorm_spv import (
    DEFAULT_EPS_Q32,
    Q_ONE,
    SpirvQ16RmsNormEmitter,
)
from nock_rmsnorm_jet import (
    JET_TAG_RMSNORM,
    NockArena,
    NockEvaluator,
    make_rmsnorm_jet,
)
from vk_rmsnorm_runner import enumerate_gpus


Q16_MIN = -0x80000000
Q16_MAX = 0x7FFFFFFF


def to_q16_atom(values: list | np.ndarray) -> int:
    scaled = np.round(np.asarray(values, dtype=np.float64) * Q_ONE)
    mat = np.clip(scaled, Q16_MIN, Q16_MAX).astype(np.int64).astype("<i4")
    return int.from_bytes(mat.tobytes(), "little", signed=False)


def raw_i32_to_atom(values: list | np.ndarray) -> int:
    mat = np.asarray(values, dtype="<i4")
    return int.from_bytes(mat.tobytes(), "little", signed=False)


def expected_q16_rmsnorm_bytes(
    m: int,
    n: int,
    x_atom: int,
    gamma_atom: int | None = None,
    eps_q32: int = DEFAULT_EPS_Q32,
) -> bytes:
    """Pure-Python arbitrary-precision integer specification for row-wise Q16.16 RMSNorm."""
    if eps_q32 < 1 or eps_q32 > 0xFFFFFFFF:
        raise ValueError(f"eps_q32 must be in [1, 2^32 - 1], got {eps_q32}")
    x_bytes = x_atom.to_bytes(m * n * 4, "little", signed=False)
    x_mat = np.frombuffer(x_bytes, dtype="<i4").reshape((m, n))

    if gamma_atom is None:
        g_vec = [Q_ONE] * n
    else:
        g_bytes = gamma_atom.to_bytes(n * 4, "little", signed=False)
        g_vec = [int(v) for v in np.frombuffer(g_bytes, dtype="<i4")]

    out = np.zeros((m, n), dtype="<i4")
    for r in range(m):
        sum_sq = sum(int(x_mat[r, c]) * int(x_mat[r, c]) for c in range(n))
        mean_sq = (sum_sq + (n >> 1)) // n
        ms_eps = mean_sq + eps_q32

        s = 0
        ms_norm = ms_eps
        while (ms_norm >> 62) == 0:
            ms_norm <<= 2
            s += 1

        root = math.isqrt(ms_norm)
        for c in range(n):
            xv = int(x_mat[r, c])
            gv = g_vec[c]
            is_neg = (xv < 0) != (gv < 0)
            num = (abs(xv) * abs(gv)) << s
            q = (num + (root >> 1)) // root
            y_u32 = (-q if is_neg else q) & 0xFFFFFFFF
            out[r, c] = np.uint32(y_u32).view("<i4")

    return out.tobytes()


def float64_rmsnorm_ref(
    m: int,
    n: int,
    x_atom: int,
    gamma_atom: int | None = None,
    eps_q32: int = DEFAULT_EPS_Q32,
) -> np.ndarray:
    x_bytes = x_atom.to_bytes(m * n * 4, "little", signed=False)
    x_f64 = np.frombuffer(x_bytes, dtype="<i4").reshape((m, n)).astype(np.float64) / Q_ONE
    if gamma_atom is None:
        g_f64 = np.ones((n,), dtype=np.float64)
    else:
        g_bytes = gamma_atom.to_bytes(n * 4, "little", signed=False)
        g_f64 = np.frombuffer(g_bytes, dtype="<i4").astype(np.float64) / Q_ONE
    eps_f64 = float(eps_q32) / float(1 << 32)
    rms = np.sqrt(np.mean(x_f64 * x_f64, axis=1, keepdims=True) + eps_f64)
    return (x_f64 / rms) * g_f64


def eval_nock_rmsnorm(
    m: int,
    n: int,
    x_atom: int,
    gamma_atom: int | None,
    eps_q32: int,
    device_idx: int | None,
    spv_words: np.ndarray | None,
) -> bytes:
    arena = NockArena()
    ev = NockEvaluator(arena)
    jet_fn = make_rmsnorm_jet(device_idx=device_idx, spv_words=spv_words)
    ev.register_jet(JET_TAG_RMSNORM, jet_fn)

    try:
        payload = x_atom if gamma_atom is None else [x_atom, gamma_atom]
        subj_noun = [m, [n, [eps_q32, payload]]]
        formula_noun = [11, [JET_TAG_RMSNORM, [0, 1]], [1, 0]]
        out_ref = ev.tar(arena.from_py(subj_noun), arena.from_py(formula_noun))
        out_int = arena.atom_to_int(out_ref)
        return out_int.to_bytes(m * n * 4, "little", signed=False)
    finally:
        vk_ctx = getattr(jet_fn, "vk_ctx", None)
        if vk_ctx is not None:
            vk_ctx.close()


def check_accuracy(
    label: str,
    m: int,
    n: int,
    x_atom: int,
    gamma_atom: int | None,
    eps_q32: int,
    raw_out: bytes,
) -> float:
    y_mat = np.frombuffer(raw_out, dtype="<i4").reshape((m, n))
    ref_f64 = float64_rmsnorm_ref(m, n, x_atom, gamma_atom=gamma_atom, eps_q32=eps_q32)
    got_f64 = y_mat.astype(np.float64) / Q_ONE
    max_abs_err = float(np.max(np.abs(got_f64 - ref_f64)))
    max_ulp_err = max_abs_err * Q_ONE
    if max_ulp_err > 2.0:
        raise AssertionError(
            f"[{label}] Max error vs float64 exceeded 2 ULPs: {max_ulp_err:.4f} ULP ({max_abs_err:.6e})"
        )
    return max_ulp_err


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify Q16.16 RMSNorm determinism across CPU and detected Vulkan devices."
    )
    return parser.parse_args()


def main() -> None:
    parse_args()
    gpus = enumerate_gpus()
    print("Detected Vulkan GPUs:", gpus)

    spv_words = SpirvQ16RmsNormEmitter(local_size_x=64).emit() if gpus else None

    rng = np.random.default_rng(2026)

    # Case 1: Signed Q16.16 without gamma (defaults to 1.0)
    x1 = to_q16_atom([
        [0.5, -0.25, 1.25, -1.5],
        [-2.0, 0.0, 2.0, 4.0],
        [0.125, 0.125, -0.125, 0.25],
    ])

    # Case 2: Signed Q16.16 with custom affine gamma (positive, negative, fractional)
    g2 = to_q16_atom([1.5, -0.75, 2.25, 0.5])

    # Case 3: Single-column rows
    x3 = to_q16_atom([[2.5], [-10.5], [0.0], [-0.001]])

    # Case 4: All-zero rows & all-zero gamma (exercises eps_q32 safety and zero gamma atom)
    x4 = raw_i32_to_atom([[0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0], [Q_ONE, -Q_ONE, 0, Q_ONE, -Q_ONE, 0, Q_ONE]])
    g4_zero = raw_i32_to_atom([0, 0, 0, 0, 0, 0, 0])

    # Case 5: Tiny-magnitude rows (~1e-3, exercises ms_eps << 2s range reduction)
    x5 = to_q16_atom([
        [0.001, -0.002, 0.003, -0.001, 0.002],
        [0.0005, 0.0005, -0.0005, 0.0005, -0.0005],
        [-0.004, 0.001, 0.002, -0.003, 0.0002],
    ])

    # Case 6: Extreme INT32_MIN / INT32_MAX (8 elements -> 96-bit sum_sq > 2^64!)
    x6 = raw_i32_to_atom([
        [-0x80000000] * 8,
        [0x7FFFFFFF, -0x80000000, 0x7FFFFFFF, -0x80000000, 0, 1, -1, -0x80000000],
    ])
    g6 = to_q16_atom([1.0, 0.5, -1.0, 0.25, 2.0, -0.5, 1.25, -0.75])

    # Case 7: Wide rows (2x300) with custom eps_q32
    x7_mat = np.round(rng.uniform(-3.0, 3.0, size=(2, 300)) * Q_ONE).astype("<i4")
    x7 = raw_i32_to_atom(x7_mat)
    g7 = to_q16_atom(rng.uniform(-2.0, 2.0, size=(300,)))

    # Case 8: Multi-workgroup non-aligned (65x13, local_size_x=64)
    x8_mat = np.round(rng.uniform(-8.0, 8.0, size=(65, 13)) * Q_ONE).astype("<i4")
    x8 = raw_i32_to_atom(x8_mat)
    g8 = to_q16_atom(rng.uniform(0.25, 2.0, size=(13,)))

    cases: list[tuple[str, int, int, int, int | None, int]] = [
        ("3x4 signed Q16.16 (no gamma)", 3, 4, x1, None, DEFAULT_EPS_Q32),
        ("3x4 signed Q16.16 (custom affine gamma)", 3, 4, x1, g2, DEFAULT_EPS_Q32),
        ("4x1 single-column rows", 4, 1, x3, None, DEFAULT_EPS_Q32),
        ("3x7 zero rows + zero gamma", 3, 7, x4, g4_zero, DEFAULT_EPS_Q32),
        ("3x5 tiny-magnitude rows (~1e-3)", 3, 5, x5, None, 1),
        ("2x8 extreme INT32_MIN/MAX (96-bit sum_sq > 2^64)", 2, 8, x6, g6, DEFAULT_EPS_Q32),
        ("2x300 wide rows + custom eps_q32 (~1e-3)", 2, 300, x7, g7, 4294967),
        ("65x13 multi-workgroup non-aligned", 65, 13, x8, g8, DEFAULT_EPS_Q32),
    ]

    targets: list[tuple[str, int | None]] = [("CPU (Q16.16 ref)", None)] + [
        (f"GPU {int(g['index'])} ({g['name']})", int(g["index"])) for g in gpus
    ]

    for label, m, n, x_atom, g_atom, eps_q32 in cases:
        print(f"\n=== {label} ===")
        expected_raw = expected_q16_rmsnorm_bytes(m, n, x_atom, gamma_atom=g_atom, eps_q32=eps_q32)
        expected_digest = hashlib.sha256(expected_raw).hexdigest()
        max_ulp = check_accuracy(label, m, n, x_atom, g_atom, eps_q32, expected_raw)
        print(f"  Expected Q16.16 : {expected_digest} (max err vs f64: {max_ulp:.3f} ULP)")

        digests: dict[str, str] = {}
        for target_name, dev_idx in targets:
            raw = eval_nock_rmsnorm(m, n, x_atom, g_atom, eps_q32, dev_idx, spv_words)
            digest = hashlib.sha256(raw).hexdigest()
            digests[target_name] = digest
            print(f"  {target_name}: {digest}")

        matched = len(set(digests.values())) == 1 and next(iter(digests.values())) == expected_digest
        print(f"  Parity across CPU + all detected targets: {matched}")
        if not matched:
            raise AssertionError(
                f"Hash mismatch in '{label}': expected={expected_digest}, got={digests}"
            )

    # Odd-symmetry check: RMSNorm(-X, gamma) == -RMSNorm(X, gamma) bit-for-bit
    print("\n=== Odd-symmetry check (RMSNorm(-X) == -RMSNorm(X)) ===")
    sym_mat = np.round(rng.uniform(-4.0, 4.0, size=(5, 9)) * Q_ONE).astype("<i4")
    sym_g = to_q16_atom(rng.uniform(-1.5, 1.5, size=(9,)))
    pos_atom = raw_i32_to_atom(sym_mat)
    neg_atom = raw_i32_to_atom(-sym_mat)
    for target_name, dev_idx in targets:
        raw_pos = eval_nock_rmsnorm(5, 9, pos_atom, sym_g, DEFAULT_EPS_Q32, dev_idx, spv_words)
        raw_neg = eval_nock_rmsnorm(5, 9, neg_atom, sym_g, DEFAULT_EPS_Q32, dev_idx, spv_words)
        y_pos = np.frombuffer(raw_pos, dtype="<i4")
        y_neg = np.frombuffer(raw_neg, dtype="<i4")
        if not np.array_equal(y_neg, -y_pos):
            raise AssertionError(f"Odd-symmetry failed on {target_name}")
        print(f"  {target_name}: OK ({hashlib.sha256(raw_pos).hexdigest()[:16]}...)")

    # Persistent context reuse & repeatability check across varying shapes
    print("\n=== Persistent context reuse & repeatability check ===")
    for target_name, dev_idx in targets:
        arena = NockArena()
        ev = NockEvaluator(arena)
        jet_fn = make_rmsnorm_jet(device_idx=dev_idx, spv_words=spv_words)
        ev.register_jet(JET_TAG_RMSNORM, jet_fn)
        try:
            seen: dict[str, str] = {}
            for _ in range(2):
                for label, m, n, x_atom, g_atom, eps_q32 in cases[:6]:
                    payload = x_atom if g_atom is None else [x_atom, g_atom]
                    out_ref = ev.tar(
                        arena.from_py([m, [n, [eps_q32, payload]]]),
                        arena.from_py([11, [JET_TAG_RMSNORM, [0, 1]], [1, 0]]),
                    )
                    raw = arena.atom_to_int(out_ref).to_bytes(m * n * 4, "little", signed=False)
                    digest = hashlib.sha256(raw).hexdigest()
                    if label in seen and seen[label] != digest:
                        raise AssertionError(
                            f"Non-deterministic repeat on {target_name} ({label}): {seen[label]} != {digest}"
                        )
                    seen[label] = digest
            print(f"  {target_name}: OK (reproducible across buffer resizes)")
        finally:
            vk_ctx = getattr(jet_fn, "vk_ctx", None)
            if vk_ctx is not None:
                vk_ctx.close()

    print("\nAll RMSNorm determinism, invariant, and parity checks PASSED!")


if __name__ == "__main__":
    main()

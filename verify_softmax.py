from __future__ import annotations

import argparse
import hashlib
import numpy as np

from emit_q16_softmax_spv import (
    DELTA_CUTOFF_Q16,
    EXP2_NEG_LUT_Q24,
    EXP_MAX_K,
    LOG2E_Q30,
    Q_ONE,
    SpirvQ16SoftmaxEmitter,
)
from nock_softmax_jet import (
    JET_TAG_SOFTMAX,
    NockArena,
    NockEvaluator,
    make_softmax_jet,
)
from vk_softmax_runner import enumerate_gpus


Q16_MIN = -0x80000000
Q16_MAX = 0x7FFFFFFF


def to_q16_atom(values: list[list[float]] | np.ndarray) -> int:
    scaled = np.round(np.asarray(values, dtype=np.float64) * Q_ONE)
    mat = np.clip(scaled, Q16_MIN, Q16_MAX).astype(np.int64).astype("<i4")
    return int.from_bytes(mat.tobytes(), "little", signed=False)


def raw_i32_to_atom(values: list[list[int]] | np.ndarray) -> int:
    mat = np.asarray(values, dtype="<i4")
    return int.from_bytes(mat.tobytes(), "little", signed=False)


def _ref_exp_neg_q24(delta: int) -> int:
    """Pure-Python arbitrary-precision reference for the Q0.24 exp(-delta / 2^16) contract."""
    if delta >= DELTA_CUTOFF_Q16:
        return 0
    p = delta * LOG2E_Q30  # scale 2^46
    k = p >> 46
    if k >= EXP_MAX_K:
        return 0
    frac16 = (p >> 30) & 0xFFFF
    idx = frac16 >> 8
    sub_t = frac16 & 0xFF
    y0 = EXP2_NEG_LUT_Q24[idx]
    y1 = EXP2_NEG_LUT_Q24[idx + 1]
    interp = y0 - (((y0 - y1) * sub_t + 128) >> 8)
    if k == 0:
        return interp
    return (interp + (1 << (k - 1))) >> k


def expected_q16_softmax_bytes(m: int, n: int, x_atom: int) -> bytes:
    """Pure-Python integer specification for row-wise Q16.16 softmax."""
    x_bytes = x_atom.to_bytes(m * n * 4, "little", signed=False)
    x_mat = np.frombuffer(x_bytes, dtype="<i4").reshape((m, n))

    out = np.zeros((m, n), dtype="<i4")
    for r in range(m):
        row_max = max(int(x_mat[r, c]) for c in range(n))
        exps = [_ref_exp_neg_q24(row_max - int(x_mat[r, c])) for c in range(n)]
        sum_q24 = sum(exps)
        for c in range(n):
            q = ((exps[c] << 16) + (sum_q24 >> 1)) // sum_q24
            out[r, c] = np.int32(q)
    return out.tobytes()


def float64_softmax_ref(m: int, n: int, x_atom: int) -> np.ndarray:
    x_bytes = x_atom.to_bytes(m * n * 4, "little", signed=False)
    x_f64 = np.frombuffer(x_bytes, dtype="<i4").reshape((m, n)).astype(np.float64) / Q_ONE
    shifted = x_f64 - np.max(x_f64, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def eval_nock_softmax(
    m: int,
    n: int,
    x_atom: int,
    device_idx: int | None,
    spv_words: np.ndarray | None,
) -> bytes:
    arena = NockArena()
    ev = NockEvaluator(arena)
    jet_fn = make_softmax_jet(device_idx=device_idx, spv_words=spv_words)
    ev.register_jet(JET_TAG_SOFTMAX, jet_fn)

    try:
        subj_noun = [m, [n, x_atom]]
        formula_noun = [11, [JET_TAG_SOFTMAX, [0, 1]], [1, 0]]
        out_ref = ev.tar(arena.from_py(subj_noun), arena.from_py(formula_noun))
        out_int = arena.atom_to_int(out_ref)
        return out_int.to_bytes(m * n * 4, "little", signed=False)
    finally:
        vk_ctx = getattr(jet_fn, "vk_ctx", None)
        if vk_ctx is not None:
            vk_ctx.close()


def check_invariants(label: str, m: int, n: int, x_atom: int, raw_out: bytes) -> float:
    x_mat = np.frombuffer(x_atom.to_bytes(m * n * 4, "little", signed=False), dtype="<i4").reshape((m, n))
    y_mat = np.frombuffer(raw_out, dtype="<i4").reshape((m, n))

    # 1. Range [0, Q_ONE]
    if int(y_mat.min()) < 0 or int(y_mat.max()) > Q_ONE:
        raise AssertionError(
            f"[{label}] Output out of [0, {Q_ONE}]: min={y_mat.min()}, max={y_mat.max()}"
        )

    # 2. Monotonicity within every row
    for r in range(m):
        order = np.argsort(x_mat[r], kind="stable")
        sorted_y = y_mat[r, order]
        if np.any(np.diff(sorted_y) < 0):
            raise AssertionError(f"[{label}] Non-monotonic softmax output on row {r}")

    # 3. Accuracy vs float64 softmax (ULPs of Q16.16)
    ref_f64 = float64_softmax_ref(m, n, x_atom)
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
        description="Verify Q16.16 softmax determinism across CPU and detected Vulkan devices."
    )
    return parser.parse_args()


def main() -> None:
    parse_args()
    gpus = enumerate_gpus()
    print("Detected Vulkan GPUs:", gpus)

    spv_words = SpirvQ16SoftmaxEmitter(local_size_x=64).emit() if gpus else None

    rng = np.random.default_rng(2026)

    # Case 1: Basic signed Q16.16 fractional values
    x1 = to_q16_atom([
        [0.5, -0.25, 1.25, -1.5],
        [-2.0, 0.0, 2.0, 4.0],
        [0.125, 0.125, -0.125, 0.25],
    ])

    # Case 2: Single-column rows (must be exact Q_ONE = 65536)
    x2 = to_q16_atom([[0.0], [-10.5], [123.25], [-0.0001]])

    # Case 3: Uniform / all-equal rows including INT32_MIN and INT32_MAX
    x3 = raw_i32_to_atom([
        [0, 0, 0, 0, 0, 0, 0],
        [-0x80000000, -0x80000000, -0x80000000, -0x80000000, -0x80000000, -0x80000000, -0x80000000],
        [0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF],
    ])

    # Case 4: Extreme dynamic range (INT32_MIN alongside INT32_MAX -> exercises unsigned delta)
    x4 = raw_i32_to_atom([
        [0x7FFFFFFF, -0x80000000, 0, 0x7FFFFFFF - Q_ONE, 0x7FFFFFFF - 20 * Q_ONE],
        [-0x80000000, -0x80000000 + Q_ONE, -0x80000000 + 2 * Q_ONE, -0x80000000 + 3 * Q_ONE, -0x80000000],
    ])

    # Case 5: Wide rows (N = 300 > 256 -> sum_q24 > 2^32, exercises 64-bit sum & 64-bit division)
    x5_mat = np.round(rng.uniform(-0.25, 0.25, size=(2, 300)) * Q_ONE).astype("<i4")
    x5_mat[1, :] = 0  # exact 300 * 2^24 = 5,033,164,800 > 2^32
    x5 = raw_i32_to_atom(x5_mat)

    # Case 6: Multi-workgroup non-aligned shape (65 rows x 13 cols, local_size_x=64)
    x6_mat = np.round(rng.uniform(-6.0, 6.0, size=(65, 13)) * Q_ONE).astype("<i4")
    x6 = raw_i32_to_atom(x6_mat)

    # Case 7: Rounding boundaries (1/3, 1/6, near-1.0 rounding to Q_ONE)
    x7 = raw_i32_to_atom([
        [0, 0, 0],
        [0, -16 * Q_ONE, -16 * Q_ONE],
        [Q_ONE, Q_ONE, -25 * Q_ONE],
    ])

    cases = [
        ("3x4 signed Q16.16", 3, 4, x1),
        ("4x1 single-column exact 1.0", 4, 1, x2),
        ("3x7 uniform rows (0 / INT32_MIN / INT32_MAX)", 3, 7, x3),
        ("2x5 extreme INT32_MIN..INT32_MAX dynamic range", 2, 5, x4),
        ("2x300 wide rows (64-bit sum_q24 > 2^32)", 2, 300, x5),
        ("65x13 multi-workgroup non-aligned", 65, 13, x6),
        ("3x3 rounding boundaries", 3, 3, x7),
    ]

    targets: list[tuple[str, int | None]] = [("CPU (Q16.16 ref)", None)] + [
        (f"GPU {int(g['index'])} ({g['name']})", int(g["index"])) for g in gpus
    ]

    for label, m, n, x_atom in cases:
        print(f"\n=== {label} ===")
        expected_raw = expected_q16_softmax_bytes(m, n, x_atom)
        expected_digest = hashlib.sha256(expected_raw).hexdigest()
        max_ulp = check_invariants(label, m, n, x_atom, expected_raw)
        print(f"  Expected Q16.16 : {expected_digest} (max err vs f64: {max_ulp:.3f} ULP)")

        digests: dict[str, str] = {}
        for target_name, dev_idx in targets:
            raw = eval_nock_softmax(m, n, x_atom, dev_idx, spv_words)
            digest = hashlib.sha256(raw).hexdigest()
            digests[target_name] = digest
            print(f"  {target_name}: {digest}")

        matched = len(set(digests.values())) == 1 and next(iter(digests.values())) == expected_digest
        print(f"  Parity across CPU + all detected targets: {matched}")
        if not matched:
            raise AssertionError(
                f"Hash mismatch in '{label}': expected={expected_digest}, got={digests}"
            )

    # Shift-invariance check: softmax(X + c) == softmax(X) bit-for-bit across all targets
    print("\n=== Shift-invariance check (X vs X + 50.0) ===")
    base_mat = np.round(rng.uniform(-4.0, 4.0, size=(5, 9)) * Q_ONE).astype("<i4")
    shifted_mat = (base_mat.astype(np.int64) + 50 * Q_ONE).astype("<i4")
    base_atom = raw_i32_to_atom(base_mat)
    shifted_atom = raw_i32_to_atom(shifted_mat)
    for target_name, dev_idx in targets:
        h_base = hashlib.sha256(eval_nock_softmax(5, 9, base_atom, dev_idx, spv_words)).hexdigest()
        h_shift = hashlib.sha256(eval_nock_softmax(5, 9, shifted_atom, dev_idx, spv_words)).hexdigest()
        if h_base != h_shift:
            raise AssertionError(f"Shift-invariance failed on {target_name}: {h_base} != {h_shift}")
        print(f"  {target_name}: OK ({h_base[:16]}...)")

    # Persistent context reuse & repeatability check across varying shapes
    print("\n=== Persistent context reuse & repeatability check ===")
    for target_name, dev_idx in targets:
        arena = NockArena()
        ev = NockEvaluator(arena)
        jet_fn = make_softmax_jet(device_idx=dev_idx, spv_words=spv_words)
        ev.register_jet(JET_TAG_SOFTMAX, jet_fn)
        try:
            seen: dict[str, str] = {}
            for _ in range(2):
                for label, m, n, x_atom in cases[:5]:
                    out_ref = ev.tar(
                        arena.from_py([m, [n, x_atom]]),
                        arena.from_py([11, [JET_TAG_SOFTMAX, [0, 1]], [1, 0]]),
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

    print("\nAll softmax determinism, invariant, and parity checks PASSED!")


if __name__ == "__main__":
    main()

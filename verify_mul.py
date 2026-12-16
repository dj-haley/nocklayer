from __future__ import annotations

import argparse
import hashlib
import numpy as np

from emit_q16_mul_spv import Q_HALF, Q_ONE, Q_SHIFT, SpirvQ16MulEmitter
from nock_mul_jet import (
    JET_TAG_MUL,
    NockArena,
    NockEvaluator,
    _compute_q16_mul_cpu,
    make_mul_jet,
)
from vk_mul_runner import VulkanMulContext, enumerate_gpus

Q16_MIN = -0x80000000
Q16_MAX = 0x7FFFFFFF


def to_q16_arr(values: list | np.ndarray) -> np.ndarray:
    scaled = np.round(np.asarray(values, dtype=np.float64) * Q_ONE)
    return np.clip(scaled, Q16_MIN, Q16_MAX).astype(np.int64).astype("<i4")


def arr_to_atom(arr: np.ndarray) -> int:
    return int.from_bytes(np.asarray(arr, dtype="<i4").tobytes(), "little", signed=False)


def expected_q16_mul_bytes(n: int, a_atom: int, b_atom: int) -> bytes:
    """Pure-Python integer spec for element-wise Q16.16 multiply (round-half-up, wrap mod 2^32)."""
    if n == 0:
        return b""
    a_arr = np.frombuffer(a_atom.to_bytes(n * 4, "little", signed=False), dtype="<i4")
    b_arr = np.frombuffer(b_atom.to_bytes(n * 4, "little", signed=False), dtype="<i4")

    def wrap_i64(val: int) -> int:
        val &= 0xFFFFFFFFFFFFFFFF
        return val - (1 << 64) if (val & (1 << 63)) else val

    out = np.zeros(n, dtype="<i4")
    for i in range(n):
        prod = wrap_i64(int(a_arr[i]) * int(b_arr[i]) + Q_HALF)
        shifted = (prod >> Q_SHIFT) & 0xFFFFFFFF
        out[i] = np.uint32(shifted).view("<i4")
    return out.tobytes()


def eval_nock_mul(
    n: int,
    a_atom: int,
    b_atom: int,
    device_idx: int | None,
    spv_words: np.ndarray | None,
) -> bytes:
    arena = NockArena()
    ev = NockEvaluator(arena)
    jet_fn = make_mul_jet(device_idx=device_idx, spv_words=spv_words)
    ev.register_jet(JET_TAG_MUL, jet_fn)
    try:
        subj_noun = [n, [a_atom, b_atom]]
        formula_noun = [11, [JET_TAG_MUL, [0, 1]], [1, 0]]
        out_ref = ev.tar(arena.from_py(subj_noun), arena.from_py(formula_noun))
        return arena.atom_to_int(out_ref).to_bytes(n * 4, "little", signed=False)
    finally:
        vk_ctx = getattr(jet_fn, "vk_ctx", None)
        if vk_ctx is not None:
            vk_ctx.close()


def main() -> None:
    argparse.ArgumentParser(
        description="Verify Q16.16 element-wise multiply determinism across CPU and Vulkan GPUs."
    ).parse_args()
    gpus = enumerate_gpus()
    print("Detected Vulkan GPUs:", gpus)
    spv_words = SpirvQ16MulEmitter(local_size_x=64).emit() if gpus else None

    rng = np.random.default_rng(2026)

    a1 = to_q16_arr([[0.5, -0.25, 1.5], [-2.0, 0.0, 3.25]])
    b1 = to_q16_arr([[0.5, -4.0, -2.0], [1.25, 99.0, 0.125]])

    # Rounding tie boundaries: +0.5 ULP -> +1, -0.5 ULP -> 0, -1/65536 ULP -> 0
    a2 = np.asarray([1, 1, 1, 1, 0x7FFFFFFF, -0x80000000, -0x80000000], dtype="<i4")
    b2 = np.asarray([0x8000, 0x7FFF, -0x8000, -0x8001, 0x7FFFFFFF, -0x80000000, 0x7FFFFFFF], dtype="<i4")

    a3 = to_q16_arr(rng.uniform(-1e-2, 1e-2, size=(13, 11)))
    b3 = to_q16_arr(rng.uniform(-1e-2, 1e-2, size=(13, 11)))

    a4 = to_q16_arr(rng.uniform(-150.0, 150.0, size=(3, 100)))
    b4 = to_q16_arr(rng.uniform(-150.0, 150.0, size=(3, 100)))

    cases = [
        ("2x3 signed Q16.16", a1, b1, True),
        ("7x1 round-half-up ties + INT32_MIN/MAX extremes", a2, b2, False),
        ("13x11 tight/small (~1e-2) multi-wg", a3, b3, True),
        ("3x100 high-magnitude (~150) multi-wg", a4, b4, True),
        ("0x4 empty tensor", np.zeros((0, 4), dtype="<i4"), np.zeros((0, 4), dtype="<i4"), True),
    ]

    targets: list[tuple[str, int | None]] = [("CPU (Q16.16 ref)", None)] + [
        (f"GPU {int(g['index'])} ({g['name']})", int(g["index"])) for g in gpus
    ]

    for label, a_arr, b_arr, check_f64 in cases:
        print(f"\n=== {label} ===")
        n = int(a_arr.size)
        a_atom, b_atom = arr_to_atom(a_arr), arr_to_atom(b_arr)
        exp_raw = expected_q16_mul_bytes(n, a_atom, b_atom)
        exp_digest = hashlib.sha256(exp_raw).hexdigest()

        if check_f64 and n > 0:
            ref_f64 = (a_arr.astype(np.float64) / Q_ONE) * (b_arr.astype(np.float64) / Q_ONE)
            got_f64 = np.frombuffer(exp_raw, dtype="<i4").reshape(a_arr.shape).astype(np.float64) / Q_ONE
            max_ulp = float(np.max(np.abs(got_f64 - ref_f64)) * Q_ONE)
            assert max_ulp <= 0.501, f"Q16.16 mul ULP error exceeded 0.5: {max_ulp}"
            print(f"  Expected Q16.16 : {exp_digest} (max err vs f64: {max_ulp:.3f} ULP)")
        else:
            print(f"  Expected Q16.16 : {exp_digest}")

        digests: dict[str, str] = {}
        for t_name, dev_idx in targets:
            raw = eval_nock_mul(n, a_atom, b_atom, dev_idx, spv_words)
            d = hashlib.sha256(raw).hexdigest()
            digests[t_name] = d
            print(f"  {t_name}: {d}")

        if len(set(digests.values())) != 1 or next(iter(digests.values())) != exp_digest:
            raise AssertionError(f"Hash mismatch in '{label}': expected={exp_digest}, got={digests}")
        print("  Parity across CPU + all detected targets: True")

    print("\n=== Non-contiguous transpose & empty-shape runner check ===")
    base_a = to_q16_arr(rng.uniform(-5.0, 5.0, size=(5, 9)))
    base_b = to_q16_arr(rng.uniform(-5.0, 5.0, size=(5, 9)))
    ta, tb = base_a.T, base_b.T
    assert not ta.flags["C_CONTIGUOUS"]
    cpu_t = _compute_q16_mul_cpu(ta, tb)
    cpu_t_hash = hashlib.sha256(cpu_t.tobytes()).hexdigest()
    for g in gpus:
        ctx = VulkanMulContext(spv_words, device_idx=int(g["index"]))
        try:
            gpu_t = ctx.run(ta, tb)
            assert gpu_t.shape == ta.shape
            assert hashlib.sha256(gpu_t.tobytes()).hexdigest() == cpu_t_hash
            assert ctx.run(np.zeros((0, 3), dtype="<i4"), np.zeros((0, 3), dtype="<i4")).shape == (0, 3)
            print(f"  GPU {int(g['index'])} ({g['name']}): OK ({cpu_t_hash[:16]}...)")
        finally:
            ctx.close()

    print("\nAll Q16.16 element-wise multiply determinism and parity checks PASSED!")


if __name__ == "__main__":
    main()

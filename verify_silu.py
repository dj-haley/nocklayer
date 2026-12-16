from __future__ import annotations

import argparse
import hashlib
import numpy as np

from emit_q16_silu_spv import (
    GATE_FRAC_BITS,
    GATE_HALF,
    GATE_ONE,
    Q_ONE,
    SILU_CUTOFF_Q16,
    SILU_SIGMOID_LUT_Q24,
    SILU_SUB_BITS,
    SILU_SUB_HALF,
    SILU_SUB_MASK,
    SpirvQ16SiluEmitter,
)
from nock_silu_jet import (
    JET_TAG_SILU,
    NockArena,
    NockEvaluator,
    _compute_q16_silu_cpu,
    make_silu_jet,
)
from vk_silu_runner import VulkanSiluContext, enumerate_gpus

Q16_MIN = -0x80000000
Q16_MAX = 0x7FFFFFFF


def to_q16_arr(values: list | np.ndarray) -> np.ndarray:
    scaled = np.round(np.asarray(values, dtype=np.float64) * Q_ONE)
    return np.clip(scaled, Q16_MIN, Q16_MAX).astype(np.int64).astype("<i4")


def arr_to_atom(arr: np.ndarray) -> int:
    return int.from_bytes(np.asarray(arr, dtype="<i4").tobytes(), "little", signed=False)


def expected_q16_silu_bytes(n: int, x_atom: int) -> bytes:
    """Pure-Python integer spec for Q16.16 SiLU(x) = x * sigmoid(x)."""
    if n == 0:
        return b""
    x_arr = np.frombuffer(x_atom.to_bytes(n * 4, "little", signed=False), dtype="<i4")
    out = np.zeros(n, dtype="<i4")
    for i in range(n):
        xv = int(x_arr[i])
        is_neg = xv < 0
        ax = -xv if is_neg else xv
        if ax >= SILU_CUTOFF_Q16:
            out[i] = np.int32(0 if is_neg else xv)
        else:
            idx = ax >> SILU_SUB_BITS
            sub_t = ax & SILU_SUB_MASK
            y0 = SILU_SIGMOID_LUT_Q24[idx]
            y1 = SILU_SIGMOID_LUT_Q24[idx + 1]
            gate_pos = y0 + (((y1 - y0) * sub_t + SILU_SUB_HALF) >> SILU_SUB_BITS)
            gate = (GATE_ONE - gate_pos) if is_neg else gate_pos
            mag = (ax * gate + GATE_HALF) >> GATE_FRAC_BITS
            out[i] = np.int32(-mag if is_neg else mag)
    return out.tobytes()


def float64_silu_ref(x_arr: np.ndarray) -> np.ndarray:
    x64 = x_arr.astype(np.float64) / Q_ONE
    # Numerically stable sigmoid without exp overflow
    pos = x64 >= 0
    sig = np.empty_like(x64)
    sig[pos] = 1.0 / (1.0 + np.exp(-x64[pos]))
    ez = np.exp(x64[~pos])
    sig[~pos] = ez / (1.0 + ez)
    return x64 * sig


def eval_nock_silu(
    n: int, x_atom: int, device_idx: int | None, spv_words: np.ndarray | None
) -> bytes:
    arena = NockArena()
    ev = NockEvaluator(arena)
    jet_fn = make_silu_jet(device_idx=device_idx, spv_words=spv_words)
    ev.register_jet(JET_TAG_SILU, jet_fn)
    try:
        subj_noun = [n, x_atom]
        formula_noun = [11, [JET_TAG_SILU, [0, 1]], [1, 0]]
        out_ref = ev.tar(arena.from_py(subj_noun), arena.from_py(formula_noun))
        return arena.atom_to_int(out_ref).to_bytes(n * 4, "little", signed=False)
    finally:
        vk_ctx = getattr(jet_fn, "vk_ctx", None)
        if vk_ctx is not None:
            vk_ctx.close()


def main() -> None:
    argparse.ArgumentParser(
        description="Verify Q16.16 SiLU determinism across CPU and Vulkan GPUs."
    ).parse_args()
    gpus = enumerate_gpus()
    print("Detected Vulkan GPUs:", gpus)
    spv_words = SpirvQ16SiluEmitter(local_size_x=64).emit() if gpus else None

    rng = np.random.default_rng(2026)

    x1 = to_q16_arr([[-4.0, -1.5, -0.5, 0.0], [0.5, 1.5, 4.0, 12.0]])
    x2 = np.asarray(
        [
            -0x80000000,
            -SILU_CUTOFF_Q16,
            -(SILU_CUTOFF_Q16 - 1),
            -1,
            0,
            1,
            SILU_CUTOFF_Q16 - 1,
            SILU_CUTOFF_Q16,
            0x7FFFFFFF,
        ],
        dtype="<i4",
    )
    x3 = to_q16_arr(rng.uniform(-1e-3, 1e-3, size=(13, 11)))
    x4 = to_q16_arr(rng.uniform(-16.0, 16.0, size=(5, 65)))
    x5 = to_q16_arr(rng.uniform(-1000.0, 1000.0, size=(4, 50)))

    cases = [
        ("2x4 signed Q16.16", x1),
        ("9x1 cutoff + INT32_MIN/MAX extremes", x2),
        ("13x11 tight/small (~1e-3) multi-wg", x3),
        ("5x65 full LUT range [-16, 16] multi-wg", x4),
        ("4x50 high-magnitude [-1000, 1000]", x5),
        ("0x4 empty tensor", np.zeros((0, 4), dtype="<i4")),
    ]

    targets: list[tuple[str, int | None]] = [("CPU (Q16.16 ref)", None)] + [
        (f"GPU {int(g['index'])} ({g['name']})", int(g["index"])) for g in gpus
    ]

    for label, x_arr in cases:
        print(f"\n=== {label} ===")
        n = int(x_arr.size)
        x_atom = arr_to_atom(x_arr)
        exp_raw = expected_q16_silu_bytes(n, x_atom)
        exp_digest = hashlib.sha256(exp_raw).hexdigest()

        if n > 0:
            ref_f64 = float64_silu_ref(x_arr)
            got_f64 = np.frombuffer(exp_raw, dtype="<i4").reshape(x_arr.shape).astype(np.float64) / Q_ONE
            max_ulp = float(np.max(np.abs(got_f64 - ref_f64)) * Q_ONE)
            assert max_ulp <= 2.0, f"[{label}] SiLU ULP error exceeded 2.0: {max_ulp:.4f}"
            print(f"  Expected Q16.16 : {exp_digest} (max err vs f64: {max_ulp:.3f} ULP)")
        else:
            print(f"  Expected Q16.16 : {exp_digest}")

        digests: dict[str, str] = {}
        for t_name, dev_idx in targets:
            raw = eval_nock_silu(n, x_atom, dev_idx, spv_words)
            d = hashlib.sha256(raw).hexdigest()
            digests[t_name] = d
            print(f"  {t_name}: {d}")

        if len(set(digests.values())) != 1 or next(iter(digests.values())) != exp_digest:
            raise AssertionError(f"Hash mismatch in '{label}': expected={exp_digest}, got={digests}")
        print("  Parity across CPU + all detected targets: True")

    print("\n=== Non-contiguous transpose & empty-shape runner check ===")
    base_x = to_q16_arr(rng.uniform(-10.0, 10.0, size=(5, 9)))
    tx = base_x.T
    assert not tx.flags["C_CONTIGUOUS"]
    cpu_t = _compute_q16_silu_cpu(tx)
    cpu_t_hash = hashlib.sha256(cpu_t.tobytes()).hexdigest()
    for g in gpus:
        ctx = VulkanSiluContext(spv_words, device_idx=int(g["index"]))
        try:
            gpu_t = ctx.run(tx)
            assert gpu_t.shape == tx.shape
            assert hashlib.sha256(gpu_t.tobytes()).hexdigest() == cpu_t_hash
            assert ctx.run(np.zeros((0, 3), dtype="<i4")).shape == (0, 3)
            print(f"  GPU {int(g['index'])} ({g['name']}): OK ({cpu_t_hash[:16]}...)")
        finally:
            ctx.close()

    print("\nAll Q16.16 SiLU determinism, accuracy, and parity checks PASSED!")


if __name__ == "__main__":
    main()

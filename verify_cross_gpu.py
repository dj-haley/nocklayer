from __future__ import annotations

import argparse
import hashlib
import numpy as np

from emit_q16_matmul_spv import SpirvQ16MatmulEmitter
from nock_matmul_jet import (
    JET_TAG_MATMUL,
    NockArena,
    NockEvaluator,
    make_matmul_jet,
)
from vk_matmul_runner import enumerate_gpus

Q_ONE = 1 << 16
Q16_MIN = -0x80000000
Q16_MAX = 0x7FFFFFFF


def to_q16_atom(values: list[list[float]]) -> int:
    scaled = np.round(np.asarray(values, dtype=np.float64) * Q_ONE)
    mat = np.clip(scaled, Q16_MIN, Q16_MAX).astype(np.int64).astype("<i4")
    return int.from_bytes(mat.tobytes(), "little", signed=False)


def raw_i32_to_atom(values: list[list[int]]) -> int:
    mat = np.asarray(values, dtype="<i4")
    return int.from_bytes(mat.tobytes(), "little", signed=False)


def expected_q16_bytes(m: int, k: int, n: int, a_atom: int, b_atom: int, q_shift: int = 16) -> bytes:
    a_bytes = a_atom.to_bytes(m * k * 4, "little", signed=False)
    b_bytes = b_atom.to_bytes(k * n * 4, "little", signed=False)
    a_mat = np.frombuffer(a_bytes, dtype="<i4").reshape((m, k))
    b_mat = np.frombuffer(b_bytes, dtype="<i4").reshape((k, n))

    def wrap_i64(val: int) -> int:
        val &= 0xFFFFFFFFFFFFFFFF
        return val - (1 << 64) if (val & (1 << 63)) else val

    out = np.zeros((m, n), dtype="<i4")
    for i in range(m):
        for j in range(n):
            acc = 0
            for p in range(k):
                acc = wrap_i64(acc + int(a_mat[i, p]) * int(b_mat[p, j]))
            if q_shift > 0:
                acc = wrap_i64(acc + (1 << (q_shift - 1)))
            shifted = (acc >> q_shift) & 0xFFFFFFFF
            out[i, j] = np.uint32(shifted).view("<i4")
    return out.tobytes()


def eval_nock_matmul(
    m: int,
    k: int,
    n: int,
    a_atom: int,
    b_atom: int,
    device_idx: int | None,
    spv_words: np.ndarray | None,
) -> bytes:
    arena = NockArena()
    ev = NockEvaluator(arena)
    jet_fn = make_matmul_jet(device_idx=device_idx, spv_words=spv_words)
    ev.register_jet(JET_TAG_MATMUL, jet_fn)

    try:
        subj_noun = [m, [k, [n, [a_atom, b_atom]]]]
        formula_noun = [11, [JET_TAG_MATMUL, [0, 1]], [1, 0]]
        out_ref = ev.tar(arena.from_py(subj_noun), arena.from_py(formula_noun))
        out_int = arena.atom_to_int(out_ref)
        return out_int.to_bytes(m * n * 4, "little", signed=False)
    finally:
        vk_ctx = getattr(jet_fn, "vk_ctx", None)
        if vk_ctx is not None:
            vk_ctx.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify Q16.16 matmul determinism across CPU and detected Vulkan devices."
    )
    return parser.parse_args()


def main() -> None:
    parse_args()
    gpus = enumerate_gpus()
    print("Detected Vulkan GPUs:", gpus)

    spv_words = (
        SpirvQ16MatmulEmitter(local_size_x=8, local_size_y=8, q_shift=16).emit()
        if gpus
        else None
    )

    a1 = to_q16_atom([[0.5, -0.25], [0.125, -0.5]])
    b1 = to_q16_atom([[0.5, 0.25], [-0.5, 0.125]])

    a2 = to_q16_atom([
        [1.5, -2.25, 0.5],
        [-0.75, 3.0, -1.5],
        [2.0, 0.25, -4.0],
        [-1.0, -0.5, 1.25],
    ])
    b2 = to_q16_atom([
        [0.5, -1.0, 2.0, 0.25, -0.5],
        [1.5, 0.75, -0.5, -2.0, 1.0],
        [-1.25, 2.5, 0.5, 1.5, -0.75],
    ])

    a3 = to_q16_atom([
        [128.5, -256.25, 64.125, -32.0],
        [-512.0, 100.75, -200.5, 16.25],
        [300.0, -150.5, 75.25, -12.5],
    ])
    b3 = to_q16_atom([
        [64.0, -32.5, 16.25],
        [48.25, 96.5, -12.75],
        [-80.0, 40.25, 120.5],
        [25.5, -50.0, 10.0],
    ])

    a4 = raw_i32_to_atom([
        [200 * Q_ONE, 150 * Q_ONE, -100 * Q_ONE],
        [0x7FFFFFFF, -0x80000000, 0x40000000],
        [-0x80000000, -0x80000000, 0x7FFFFFFF],
    ])
    b4 = raw_i32_to_atom([
        [256 * Q_ONE, -200 * Q_ONE, 3 * Q_ONE],
        [128 * Q_ONE, 0x7FFFFFFF, -0x80000000],
        [-64 * Q_ONE, -0x80000000, 0x7FFFFFFF],
    ])

    a5 = raw_i32_to_atom([
        [1, 1],
        [0x8000, -0x8000],
    ])
    b5 = raw_i32_to_atom([
        [0x7FFF, -1],
        [1, 1],
    ])

    cases = [
        ("2x2x2 signed Q16.16", 2, 2, 2, a1, b1),
        ("4x3x5 fractional + non-8-aligned", 4, 3, 5, a2, b2),
        ("3x4x3 Q32.32 >2^32 intermediate shifted to Q16.16", 3, 4, 3, a3, b3),
        ("3x3x3 post-shift int32 wrap + INT32_MIN/MAX extremes", 3, 3, 3, a4, b4),
        ("2x2x2 round-half-up (+0x8000) tie boundaries", 2, 2, 2, a5, b5),
    ]

    targets: list[tuple[str, int | None]] = [("CPU (Q16.16 ref)", None)] + [
        (f"GPU {int(g['index'])} ({g['name']})", int(g["index"])) for g in gpus
    ]

    for label, m, k, n, a_atom, b_atom in cases:
        print(f"\n=== {label} ===")
        expected_digest = hashlib.sha256(expected_q16_bytes(m, k, n, a_atom, b_atom)).hexdigest()
        print(f"  Expected Q16.16 : {expected_digest}")
        digests: dict[str, str] = {}
        for target_name, dev_idx in targets:
            raw = eval_nock_matmul(m, k, n, a_atom, b_atom, dev_idx, spv_words)
            digest = hashlib.sha256(raw).hexdigest()
            digests[target_name] = digest
            print(f"  {target_name}: {digest}")

        matched = len(set(digests.values())) == 1 and next(iter(digests.values())) == expected_digest
        print(f"  Parity across CPU + all detected targets: {matched}")
        if not matched:
            raise AssertionError(
                f"Hash mismatch in '{label}': expected={expected_digest}, got={digests}"
            )


if __name__ == "__main__":
    main()

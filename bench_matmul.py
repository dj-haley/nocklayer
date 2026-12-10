from __future__ import annotations

import argparse
import hashlib
import time
import numpy as np

from emit_q16_matmul_spv import SpirvQ16MatmulEmitter
from nock_matmul_jet import (
    JET_TAG_MATMUL,
    NockArena,
    NockEvaluator,
    make_matmul_jet,
)
from vk_matmul_runner import enumerate_gpus, resolve_device

Q_ONE = 1 << 16


def make_q16_pair(
    m: int, k: int, n: int, seed: int = 42
) -> tuple[int, int]:
    """Generate deterministic small-magnitude Q16.16 matrices packed as Nock atoms."""
    rng = np.random.default_rng(seed + m * 1009 + k * 9173 + n * 17389)
    # Keep values modest so multi-step dot products stay well behaved
    a_float = rng.uniform(-0.5, 0.5, size=(m, k))
    b_float = rng.uniform(-0.5, 0.5, size=(k, n))

    a_q16 = np.round(a_float * Q_ONE).astype("<i4")
    b_q16 = np.round(b_float * Q_ONE).astype("<i4")

    a_atom = int.from_bytes(a_q16.tobytes(), "little", signed=False)
    b_atom = int.from_bytes(b_q16.tobytes(), "little", signed=False)
    return a_atom, b_atom


def run_once(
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


def benchmark_target(
    label: str,
    m: int,
    k: int,
    n: int,
    a_atom: int,
    b_atom: int,
    device_idx: int | None,
    spv_words: np.ndarray | None,
    warmup: int,
    iters: int,
) -> tuple[str, float]:
    for _ in range(warmup):
        run_once(m, k, n, a_atom, b_atom, device_idx, spv_words)

    last_digest = ""
    t0 = time.perf_counter()
    for _ in range(iters):
        raw = run_once(m, k, n, a_atom, b_atom, device_idx, spv_words)
        last_digest = hashlib.sha256(raw).hexdigest()
    elapsed_ms = ((time.perf_counter() - t0) / max(iters, 1)) * 1000.0
    print(f"  {label:<38} | {elapsed_ms:8.2f} ms/call | {last_digest[:16]}...")
    return last_digest, elapsed_ms


def parse_sizes(raw_sizes: list[str]) -> list[tuple[int, int, int]]:
    parsed: list[tuple[int, int, int]] = []
    for item in raw_sizes:
        parts = item.lower().replace("x", " ").split()
        if len(parts) == 1:
            d = int(parts[0])
            parsed.append((d, d, d))
        elif len(parts) == 3:
            parsed.append((int(parts[0]), int(parts[1]), int(parts[2])))
        else:
            raise ValueError(f"Invalid size spec {item!r}; use '32' or '32x32x32'")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Nock Q16.16 matmul across CPU and Vulkan GPUs."
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        default=["16", "32", "64", "128"],
        help="Matrix sizes as N or MxKxN (e.g. 16 32 64 128).",
    )
    parser.add_argument("--warmup", type=int, default=1, help="Warmup iterations per target.")
    parser.add_argument("--iters", type=int, default=3, help="Timed iterations per target.")
    parser.add_argument(
        "--device",
        default=None,
        help="Optional default selector to highlight (auto/cpu/index/name).",
    )
    args = parser.parse_args()

    gpus = enumerate_gpus()
    print("Detected Vulkan GPUs:", gpus)
    sel_idx, sel_label = resolve_device(args.device, gpus=gpus)
    print(f"Default resolved target: {sel_label} (device_idx={sel_idx})")

    spv_words = (
        SpirvQ16MatmulEmitter(local_size_x=8, local_size_y=8, q_shift=16).emit()
        if gpus
        else None
    )

    targets: list[tuple[str, int | None]] = [("CPU (Q16.16 ref)", None)] + [
        (f"GPU {int(g['index'])} ({g['name']})", int(g["index"])) for g in gpus
    ]

    for m, k, n in parse_sizes(args.sizes):
        print(f"\n=== Shape {m}x{k} @ {k}x{n} (warmup={args.warmup}, iters={args.iters}) ===")
        a_atom, b_atom = make_q16_pair(m, k, n)
        digests: list[str] = []
        for label, dev_idx in targets:
            # Skip huge CPU runs if someone passes giant dimensions unless requested
            if dev_idx is None and (m * k * n) > 128**3:
                print(f"  {label:<38} | skipped (>128^3 on CPU)")
                continue
            digest, _ = benchmark_target(
                label=label,
                m=m,
                k=k,
                n=n,
                a_atom=a_atom,
                b_atom=b_atom,
                device_idx=dev_idx,
                spv_words=spv_words,
                warmup=args.warmup,
                iters=args.iters,
            )
            digests.append(digest)

        if len(digests) < 2:
            print(
                f"  Parity across ran targets: skipped (fewer than 2 targets ran: {len(digests)})"
            )
        else:
            parity = len(set(digests)) == 1
            print(f"  Parity across all ran targets: {parity}")
            if not parity:
                raise AssertionError(f"Parity failed at {m}x{k}x{n}: {digests}")


if __name__ == "__main__":
    main()
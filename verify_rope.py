from __future__ import annotations

import argparse
import hashlib
import numpy as np

from emit_q16_rope_spv import (
    Q_ONE,
    ROPE_TRIG_HALF,
    ROPE_TRIG_ONE,
    ROPE_TRIG_SHIFT,
    SpirvQ16RopeEmitter,
    build_rope_tables_q24,
)
from nock_rope_jet import (
    JET_TAG_ROPE,
    NockArena,
    NockEvaluator,
    _compute_q16_rope_cpu,
    make_rope_jet,
)
from vk_rope_runner import VulkanRopeContext, enumerate_gpus

Q16_MIN = -0x80000000
Q16_MAX = 0x7FFFFFFF


def to_q16_arr(values: list | np.ndarray) -> np.ndarray:
    scaled = np.round(np.asarray(values, dtype=np.float64) * Q_ONE)
    return np.clip(scaled, Q16_MIN, Q16_MAX).astype(np.int64).astype("<i4")


def arr_to_atom(arr: np.ndarray) -> int:
    return int.from_bytes(np.asarray(arr, dtype="<i4").tobytes(), "little", signed=False)


def expected_q16_rope_bytes(
    bh: int,
    sl: int,
    hd: int,
    pos_offset: int,
    x_atom: int,
    cos_q24: np.ndarray,
    sin_q24: np.ndarray,
    layout: str = "adjacent",
) -> bytes:
    """Pure-Python arbitrary-precision integer spec for Q16.16 RoPE."""
    if bh * sl * hd == 0:
        return b""
    x_arr = np.frombuffer(x_atom.to_bytes(bh * sl * hd * 4, "little", signed=False), dtype="<i4").reshape(
        (bh, sl, hd)
    )
    half_dim = hd // 2

    def wrap_i64(val: int) -> int:
        val &= 0xFFFFFFFFFFFFFFFF
        return val - (1 << 64) if (val & (1 << 63)) else val

    out = np.zeros((bh, sl, hd), dtype="<i4")
    for b in range(bh):
        for p in range(sl):
            tp = p + pos_offset
            for j in range(half_dim):
                if layout == "adjacent":
                    i0, i1 = 2 * j, 2 * j + 1
                else:
                    i0, i1 = j, j + half_dim
                xe = int(x_arr[b, p, i0])
                xo = int(x_arr[b, p, i1])
                cv = int(cos_q24[tp, j])
                sv = int(sin_q24[tp, j])
                re = wrap_i64(xe * cv - xo * sv + ROPE_TRIG_HALF)
                ro = wrap_i64(xe * sv + xo * cv + ROPE_TRIG_HALF)
                out[b, p, i0] = np.uint32((re >> ROPE_TRIG_SHIFT) & 0xFFFFFFFF).view("<i4")
                out[b, p, i1] = np.uint32((ro >> ROPE_TRIG_SHIFT) & 0xFFFFFFFF).view("<i4")
    return out.tobytes()


def float64_rope_ref(
    x_arr: np.ndarray,
    pos_offset: int = 0,
    base: float = 10000.0,
    layout: str = "adjacent",
) -> np.ndarray:
    x64 = x_arr.astype(np.float64) / Q_ONE
    if x64.ndim == 2:
        x3 = x64[None, :, :]
    else:
        x3 = x64
    _, sl, hd = x3.shape
    half_dim = hd // 2
    pos = (np.arange(sl, dtype=np.float64) + pos_offset)[:, None]
    inv_freq = 1.0 / (base ** (np.arange(0, hd, 2, dtype=np.float64) / float(hd)))
    angles = pos * inv_freq[None, :]
    c = np.cos(angles)[None, :, :]
    s = np.sin(angles)[None, :, :]
    out = np.empty_like(x3)
    if layout == "adjacent":
        xe, xo = x3[:, :, 0::2], x3[:, :, 1::2]
        out[:, :, 0::2] = xe * c - xo * s
        out[:, :, 1::2] = xe * s + xo * c
    else:
        xe, xo = x3[:, :, :half_dim], x3[:, :, half_dim:]
        out[:, :, :half_dim] = xe * c - xo * s
        out[:, :, half_dim:] = xe * s + xo * c
    return out.reshape(x64.shape)


def eval_nock_rope(
    bh: int,
    sl: int,
    hd: int,
    pos_offset: int,
    x_atom: int,
    cos_q24: np.ndarray,
    sin_q24: np.ndarray,
    device_idx: int | None,
    spv_words: np.ndarray | None,
    layout: str = "adjacent",
) -> bytes:
    arena = NockArena()
    ev = NockEvaluator(arena)
    jet_fn = make_rope_jet(device_idx=device_idx, spv_words=spv_words, layout=layout)
    ev.register_jet(JET_TAG_ROPE, jet_fn)
    try:
        tl = int(cos_q24.shape[0])
        cos_atom = arr_to_atom(cos_q24)
        sin_atom = arr_to_atom(sin_q24)
        subj_noun = [bh, [sl, [hd, [pos_offset, [tl, [x_atom, [cos_atom, sin_atom]]]]]]]
        formula_noun = [11, [JET_TAG_ROPE, [0, 1]], [1, 0]]
        out_ref = ev.tar(arena.from_py(subj_noun), arena.from_py(formula_noun))
        return arena.atom_to_int(out_ref).to_bytes(bh * sl * hd * 4, "little", signed=False)
    finally:
        vk_ctx = getattr(jet_fn, "vk_ctx", None)
        if vk_ctx is not None:
            vk_ctx.close()


def main() -> None:
    argparse.ArgumentParser(
        description="Verify Q16.16 RoPE determinism across CPU and Vulkan GPUs."
    ).parse_args()
    gpus = enumerate_gpus()
    print("Detected Vulkan GPUs:", gpus)
    spv_words = SpirvQ16RopeEmitter(local_size_x=64).emit() if gpus else None

    rng = np.random.default_rng(2026)

    cases = [
        ("1x4x8 basic RoPE (pos_offset=0)", to_q16_arr(rng.normal(0.0, 1.0, size=(1, 4, 8))), 0, 16, True),
        ("4x9x16 multi-head RoPE (pos_offset=0)", to_q16_arr(rng.normal(0.0, 1.5, size=(4, 9, 16))), 0, 32, True),
        ("4x1x64 single-token decode (pos_offset=127)", to_q16_arr(rng.normal(0.0, 1.0, size=(4, 1, 64))), 127, 256, True),
        ("2x5x32 tight/small (~1e-3)", to_q16_arr(rng.uniform(-1e-3, 1e-3, size=(2, 5, 32))), 3, 16, True),
        ("2x4x8 high-magnitude (~5000)", to_q16_arr(rng.uniform(-5000.0, 5000.0, size=(2, 4, 8))), 5, 16, True),
        (
            "1x2x4 INT32_MIN/MAX wrap extremes",
            np.asarray([[[-0x80000000, 0x7FFFFFFF, -0x80000000, -0x80000000], [0x7FFFFFFF, 0x7FFFFFFF, 0, -1]]], dtype="<i4"),
            2,
            8,
            False,
        ),
        ("2x0x8 empty seq_len=0", np.zeros((2, 0, 8), dtype="<i4"), 0, 8, True),
    ]

    targets: list[tuple[str, int | None]] = [("CPU (Q16.16 ref)", None)] + [
        (f"GPU {int(g['index'])} ({g['name']})", int(g["index"])) for g in gpus
    ]

    for label, x_arr, pos_offset, table_len, check_f64 in cases:
        print(f"\n=== {label} ===")
        bh, sl, hd = x_arr.shape
        cos_q24, sin_q24 = build_rope_tables_q24(table_len, hd)
        x_atom = arr_to_atom(x_arr)
        exp_raw = expected_q16_rope_bytes(bh, sl, hd, pos_offset, x_atom, cos_q24, sin_q24)
        exp_digest = hashlib.sha256(exp_raw).hexdigest()

        if check_f64 and x_arr.size > 0:
            ref_f64 = float64_rope_ref(x_arr, pos_offset=pos_offset)
            got_f64 = np.frombuffer(exp_raw, dtype="<i4").reshape(x_arr.shape).astype(np.float64) / Q_ONE
            max_ulp = float(np.max(np.abs(got_f64 - ref_f64)) * Q_ONE)
            # Theoretical bound: 0.5 ULP rounding + (|x_even| + |x_odd|) * 0.5 * 2^-(24 - 16)
            max_x = float(np.max(np.abs(x_arr.astype(np.float64) / Q_ONE)))
            ulp_limit = 1.5 + max_x / float(1 << (ROPE_TRIG_SHIFT - 16))
            assert max_ulp <= ulp_limit, (
                f"[{label}] RoPE ULP error exceeded {ulp_limit:.2f}: {max_ulp:.4f}"
            )
            print(f"  Expected Q16.16 : {exp_digest} (max err vs f64: {max_ulp:.3f} ULP)")
        else:
            print(f"  Expected Q16.16 : {exp_digest}")

        digests: dict[str, str] = {}
        for t_name, dev_idx in targets:
            raw = eval_nock_rope(bh, sl, hd, pos_offset, x_atom, cos_q24, sin_q24, dev_idx, spv_words)
            d = hashlib.sha256(raw).hexdigest()
            digests[t_name] = d
            print(f"  {t_name}: {d}")

        if len(set(digests.values())) != 1 or next(iter(digests.values())) != exp_digest:
            raise AssertionError(f"Hash mismatch in '{label}': expected={exp_digest}, got={digests}")
        print("  Parity across CPU + all detected targets: True")

    # 2D input, non-contiguous transpose, and empty-shape runner check
    print("\n=== 2D input, non-contiguous transpose & empty-shape runner check ===")
    base_2d = to_q16_arr(rng.normal(0.0, 2.0, size=(8, 6)))
    tx = base_2d.T  # shape (6, 8), non-contiguous
    assert not tx.flags["C_CONTIGUOUS"]
    cos_t, sin_t = build_rope_tables_q24(16, 8)
    cpu_t = _compute_q16_rope_cpu(tx, cos_t, sin_t, pos_offset=4)
    cpu_t_hash = hashlib.sha256(cpu_t.tobytes()).hexdigest()
    for g in gpus:
        ctx = VulkanRopeContext(spv_words, device_idx=int(g["index"]))
        try:
            gpu_t = ctx.run(tx, cos_t, sin_t, pos_offset=4)
            assert gpu_t.shape == tx.shape
            assert hashlib.sha256(gpu_t.tobytes()).hexdigest() == cpu_t_hash
            assert ctx.run(np.zeros((0, 8), dtype="<i4"), cos_t, sin_t).shape == (0, 8)
            print(f"  GPU {int(g['index'])} ({g['name']}): OK ({cpu_t_hash[:16]}...)")
        finally:
            ctx.close()

    print("\n=== Qwen2.5 half_split (rotate_half) RoPE (base=1,000,000) ===")
    spv_half = SpirvQ16RopeEmitter(local_size_x=64, layout="half_split").emit() if gpus else None
    hs_arr = to_q16_arr(rng.normal(0.0, 1.5, size=(4, 7, 64)))
    bh, sl, hd = hs_arr.shape
    cos_hs, sin_hs = build_rope_tables_q24(128, hd, base=1_000_000.0)
    hs_atom = arr_to_atom(hs_arr)
    exp_hs = expected_q16_rope_bytes(
        bh, sl, hd, 19, hs_atom, cos_hs, sin_hs, layout="half_split"
    )
    exp_hs_digest = hashlib.sha256(exp_hs).hexdigest()
    ref_hs_f64 = float64_rope_ref(hs_arr, pos_offset=19, base=1_000_000.0, layout="half_split")
    got_hs_f64 = np.frombuffer(exp_hs, dtype="<i4").reshape(hs_arr.shape).astype(np.float64) / Q_ONE
    hs_ulp = float(np.max(np.abs(got_hs_f64 - ref_hs_f64)) * Q_ONE)
    assert hs_ulp <= 1.5, f"half_split RoPE ULP error exceeded 1.5: {hs_ulp:.4f}"
    print(f"  Expected Q16.16 : {exp_hs_digest} (max err vs f64: {hs_ulp:.3f} ULP)")
    hs_digests: dict[str, str] = {}
    for t_name, dev_idx in targets:
        raw = eval_nock_rope(
            bh, sl, hd, 19, hs_atom, cos_hs, sin_hs, dev_idx, spv_half, layout="half_split"
        )
        d = hashlib.sha256(raw).hexdigest()
        hs_digests[t_name] = d
        print(f"  {t_name}: {d}")
    if len(set(hs_digests.values())) != 1 or next(iter(hs_digests.values())) != exp_hs_digest:
        raise AssertionError(f"half_split hash mismatch: expected={exp_hs_digest}, got={hs_digests}")
    print("  Parity across CPU + all detected targets: True")

    print("\nAll Q16.16 RoPE determinism, accuracy, and parity checks PASSED!")


if __name__ == "__main__":
    main()

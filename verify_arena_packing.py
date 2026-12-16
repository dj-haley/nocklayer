from __future__ import annotations

import hashlib
import time
import numpy as np

from nock_matmul_jet import MASK_32, NockArena, TAG_INDIRECT


def _legacy_pack(arena: NockArena, arr: np.ndarray) -> int:
    flat = np.asarray(arr, dtype="<i4").ravel()
    val = int.from_bytes(flat.tobytes(), byteorder="little", signed=False)
    return arena.atom_from_int(val)


def _legacy_unpack(arena: NockArena, ref: int, expected_len: int) -> np.ndarray:
    raw_int = arena.atom_to_int(ref)
    if raw_int == 0:
        return np.zeros(expected_len, dtype="<i4")
    raw_bytes = raw_int.to_bytes(expected_len * 4, byteorder="little", signed=False)
    return np.frombuffer(raw_bytes, dtype="<i4").copy()


def assert_canonical_equiv(label: str, arr: np.ndarray) -> None:
    a_old = NockArena()
    a_new = NockArena()

    ref_old = _legacy_pack(a_old, arr)
    ref_new = a_new.atom_from_i32_array(arr)

    assert ref_old == ref_new, f"[{label}] ref mismatch: {ref_old} != {ref_new}"
    assert a_old.slot_count == a_new.slot_count, (
        f"[{label}] slot_count mismatch: {a_old.slot_count} != {a_new.slot_count}"
    )
    assert a_old.limb_count == a_new.limb_count, (
        f"[{label}] limb_count mismatch: {a_old.limb_count} != {a_new.limb_count}"
    )
    assert a_old.slots[ref_old] == a_new.slots[ref_new], (
        f"[{label}] slot word mismatch: {int(a_old.slots[ref_old]):#x} != {int(a_new.slots[ref_new]):#x}"
    )
    if a_old.slots[ref_old] & TAG_INDIRECT:
        start = int(a_old.slots[ref_old] & MASK_32)
        count = int((a_old.slots[ref_old] >> np.uint64(32)) & np.uint64(0x3FFFFFFF))
        assert np.array_equal(
            a_old.limbs[start : start + count], a_new.limbs[start : start + count]
        ), f"[{label}] limb contents differ"

    n = int(arr.size)
    out_old = _legacy_unpack(a_old, ref_old, n)
    out_new = a_new.atom_to_i32_array(ref_new, n)
    # Cross-check: unpack old arena with new method and new arena with old method
    out_cross = a_old.atom_to_i32_array(ref_old, n)
    assert np.array_equal(out_old, out_new), f"[{label}] unpack mismatch"
    assert np.array_equal(out_old, out_cross), f"[{label}] cross-unpack mismatch"
    assert np.array_equal(out_new, np.ascontiguousarray(arr, dtype="<i4").ravel()), (
        f"[{label}] round-trip mismatch"
    )


def assert_overflow_parity() -> None:
    """Verify OverflowError behavior matches legacy int.to_bytes when expected_len is too small."""
    cases = [
        ("nonzero into len=0", np.asarray([1], dtype="<i4"), 0),
        ("2-elem direct into len=1", np.asarray([1, 1], dtype="<i4"), 1),
        ("2-elem indirect into len=1", np.asarray([0, 0x40000000], dtype="<i4"), 1),
        ("3-elem into len=2", np.asarray([1, 2, 3], dtype="<i4"), 2),
        ("4-elem into len=3", np.asarray([1, 2, 3, 4], dtype="<i4"), 3),
    ]
    for label, arr, bad_len in cases:
        arena = NockArena()
        ref = arena.atom_from_i32_array(arr)
        for fn_name, fn in (
            ("legacy", lambda: _legacy_unpack(arena, ref, bad_len)),
            ("fast", lambda: arena.atom_to_i32_array(ref, bad_len)),
        ):
            try:
                fn()
            except OverflowError:
                pass
            else:
                raise AssertionError(f"[{label}] {fn_name} failed to raise OverflowError")


def main() -> None:
    rng = np.random.default_rng(2026)

    print("=== 1. Canonical Slot/Limb Equivalence Tests ===")
    edge_cases: list[tuple[str, np.ndarray]] = [
        ("empty (0,)", np.zeros((0,), dtype="<i4")),
        ("empty (0, 4)", np.zeros((0, 4), dtype="<i4")),
        ("zero len=1", np.zeros((1,), dtype="<i4")),
        ("zero len=2", np.zeros((2,), dtype="<i4")),
        ("zero len=3", np.zeros((3,), dtype="<i4")),
        ("zero len=7", np.zeros((7,), dtype="<i4")),
        ("1-elem +1", np.asarray([1], dtype="<i4")),
        ("1-elem -1", np.asarray([-1], dtype="<i4")),
        ("1-elem INT32_MAX", np.asarray([0x7FFFFFFF], dtype="<i4")),
        ("1-elem INT32_MIN", np.asarray([-0x80000000], dtype="<i4")),
        # Boundary around MASK_DIRECT_VAL = (1 << 62) - 1 = 0x3FFF_FFFF_FFFF_FFFF
        ("2-elem exact MASK_DIRECT_VAL (direct)", np.asarray([-1, 0x3FFFFFFF], dtype="<i4")),
        ("2-elem MASK_DIRECT_VAL + 1 (indirect)", np.asarray([0, 0x40000000], dtype="<i4")),
        ("2-elem negative high word (indirect)", np.asarray([123, -1], dtype="<i4")),
        ("odd len=3", np.asarray([10, -20, 30], dtype="<i4")),
        ("odd len=3 trailing zero", np.asarray([10, -20, 0], dtype="<i4")),
        ("odd len=5 trailing zeros", np.asarray([0, 0, -5, 0, 0], dtype="<i4")),
        ("even len=4 trailing zero", np.asarray([1, 2, 3, 0], dtype="<i4")),
        ("even len=6 trailing zeros", np.asarray([-65536, 65536, 0, 0, 0, 0], dtype="<i4")),
        ("random odd 7x11 Q16.16", rng.integers(-0x80000000, 0x7FFFFFFF, size=(7, 11), dtype="<i4")),
        ("random even 8x12 Q16.16", rng.integers(-0x80000000, 0x7FFFFFFF, size=(8, 12), dtype="<i4")),
        ("non-contiguous transpose 5x9", rng.integers(-100000, 100000, size=(9, 5), dtype="<i4").T),
    ]
    for label, arr in edge_cases:
        assert_canonical_equiv(label, arr)
    assert_overflow_parity()
    print(f"  All {len(edge_cases)} canonical equivalence cases + 5 OverflowError checks PASSED!")

    print("\n=== 2. Checkpoint / Restore Memory Reclamation Test ===")
    arena = NockArena()
    w_ref = arena.atom_from_i32_array(rng.integers(-65536, 65536, size=(64, 64), dtype="<i4"))
    w_before = arena.atom_to_i32_array(w_ref, 64 * 64)
    mark = arena.checkpoint()
    for _ in range(10):
        arena.atom_from_i32_array(rng.integers(-65536, 65536, size=(32, 64), dtype="<i4"))
        arena.restore(mark)
    assert arena.checkpoint() == mark, "Arena checkpoint did not reclaim ephemeral allocations"
    w_after = arena.atom_to_i32_array(w_ref, 64 * 64)
    assert np.array_equal(w_before, w_after), "Persistent weight corrupted after restore"
    print(f"  Checkpoint/restore OK (persistent mark={mark}, weight intact)")

    print("\n=== 3. Speedup Comparison (64x256 = 16,384 elements) ===")
    med = rng.integers(-0x80000000, 0x7FFFFFFF, size=(64, 256), dtype="<i4")
    a_old = NockArena()
    t0 = time.perf_counter()
    r_old = _legacy_pack(a_old, med)
    u_old = _legacy_unpack(a_old, r_old, med.size)
    dt_old_ms = (time.perf_counter() - t0) * 1000.0

    a_new = NockArena()
    t0 = time.perf_counter()
    r_new = a_new.atom_from_i32_array(med)
    u_new = a_new.atom_to_i32_array(r_new, med.size)
    dt_new_ms = (time.perf_counter() - t0) * 1000.0
    assert np.array_equal(u_old, u_new)
    print(f"  Legacy Python-int path : {dt_old_ms:8.2f} ms")
    print(f"  Vectorized uint64 path : {dt_new_ms:8.3f} ms ({dt_old_ms / max(dt_new_ms, 1e-6):.1f}x faster)")

    print("\n=== 4. Realistic Qwen2.5-0.5B Weight Matrix (896 x 4864 = 4,358,144 i32 / 17.43 MB) ===")
    big = rng.integers(-0x80000000, 0x7FFFFFFF, size=(896, 4864), dtype="<i4")
    expected_sha = hashlib.sha256(big.tobytes()).hexdigest()

    big_arena = NockArena(initial_slots=64, initial_limbs=big.size // 2)
    t0 = time.perf_counter()
    big_ref = big_arena.atom_from_i32_array(big)
    t_pack_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    unpacked = big_arena.atom_to_i32_array(big_ref, big.size).reshape(big.shape)
    t_unpack_ms = (time.perf_counter() - t0) * 1000.0

    got_sha = hashlib.sha256(unpacked.tobytes()).hexdigest()
    assert got_sha == expected_sha, f"896x4864 SHA mismatch: {got_sha} != {expected_sha}"
    print(f"  Pack   896x4864 : {t_pack_ms:6.2f} ms (limbs={big_arena.limb_count:,})")
    print(f"  Unpack 896x4864 : {t_unpack_ms:6.2f} ms")
    print(f"  SHA-256         : {got_sha} (EXACT MATCH)")

    print("\nAll NockArena vectorized limb packing checks PASSED!")


if __name__ == "__main__":
    main()

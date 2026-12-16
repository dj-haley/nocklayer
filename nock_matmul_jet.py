from __future__ import annotations

from collections.abc import Callable
import numpy as np

from emit_q16_matmul_spv import SpirvQ16MatmulEmitter
from vk_matmul_runner import VulkanMatmulContext

TAG_CELL: np.uint64 = np.uint64(1) << np.uint64(63)
TAG_INDIRECT: np.uint64 = np.uint64(1) << np.uint64(62)
MASK_32: np.uint64 = np.uint64(0xFFFFFFFF)
MASK_DIRECT_VAL: np.uint64 = np.uint64((1 << 62) - 1)
JET_TAG_MATMUL: int = 0x4D41544D  # "MATM"


class NockCrash(RuntimeError):
    """Raised on invalid Nock noun structure or forbidden slot access."""


class NockArena:
    """Flat numpy.uint64 arena for cells/direct atoms + separate limb buffer for big atoms."""

    def __init__(self, initial_slots: int = 4096, initial_limbs: int = 4096) -> None:
        self.slots = np.zeros(initial_slots, dtype=np.uint64)
        self.slot_count = 0
        self.limbs = np.zeros(initial_limbs, dtype=np.uint64)
        self.limb_count = 0

    def checkpoint(self) -> tuple[int, int]:
        """Snapshot current (slot_count, limb_count) so ephemeral activations can be reclaimed."""
        return (self.slot_count, self.limb_count)

    def restore(self, mark: tuple[int, int]) -> None:
        """Rewind arena to a prior checkpoint without disturbing earlier immutable atoms/cells."""
        slot_mark, limb_mark = mark
        if (
            slot_mark < 0
            or slot_mark > self.slot_count
            or limb_mark < 0
            or limb_mark > self.limb_count
        ):
            raise NockCrash(f"Invalid arena checkpoint: {mark}")
        self.slot_count = slot_mark
        self.limb_count = limb_mark

    def _alloc_slot(self, word: np.uint64) -> int:
        if self.slot_count >= self.slots.size:
            grown = np.zeros(self.slots.size * 2, dtype=np.uint64)
            grown[: self.slot_count] = self.slots[: self.slot_count]
            self.slots = grown
        idx = self.slot_count
        self.slots[idx] = word
        self.slot_count += 1
        return idx

    def _alloc_limbs(self, data: np.ndarray) -> tuple[int, int]:
        n = int(data.size)
        if n <= 0 or n >= (1 << 30):
            raise NockCrash(f"Invalid indirect limb length: {n}")
        while self.limb_count + n > self.limbs.size:
            grown = np.zeros(self.limbs.size * 2, dtype=np.uint64)
            grown[: self.limb_count] = self.limbs[: self.limb_count]
            self.limbs = grown
        start = self.limb_count
        self.limbs[start : start + n] = data.astype(np.uint64, copy=False)
        self.limb_count += n
        return start, n

    def atom_from_int(self, value: int) -> int:
        if value < 0:
            raise NockCrash("Nock atoms must be non-negative")
        if value <= int(MASK_DIRECT_VAL):
            word = np.uint64(value) & MASK_DIRECT_VAL
            return self._alloc_slot(word)

        limbs_list: list[int] = []
        v = value
        while v > 0:
            limbs_list.append(v & 0xFFFFFFFFFFFFFFFF)
            v >>= 64
        limb_arr = np.asarray(limbs_list, dtype=np.uint64)
        start, count = self._alloc_limbs(limb_arr)
        word = TAG_INDIRECT | (np.uint64(count) << np.uint64(32)) | np.uint64(start)
        return self._alloc_slot(word)

    def cell(self, head_ref: int, tail_ref: int) -> int:
        self._check_ref(head_ref)
        self._check_ref(tail_ref)
        if head_ref >= (1 << 32) or tail_ref >= (1 << 31):
            raise NockCrash("Cell child index exceeds 32/31-bit field width")
        word = (
            TAG_CELL
            | (np.uint64(tail_ref) << np.uint64(32))
            | np.uint64(head_ref)
        )
        return self._alloc_slot(word)

    def _check_ref(self, ref: int) -> None:
        if ref < 0 or ref >= self.slot_count:
            raise NockCrash(f"Out-of-bounds arena ref: {ref} (count={self.slot_count})")

    def is_cell(self, ref: int) -> bool:
        self._check_ref(ref)
        return bool(self.slots[ref] & TAG_CELL)

    def split_cell(self, ref: int) -> tuple[int, int]:
        if not self.is_cell(ref):
            raise NockCrash(f"Ref {ref} is not a cell")
        word = self.slots[ref]
        head = int(word & MASK_32)
        tail = int((word >> np.uint64(32)) & np.uint64(0x7FFFFFFF))
        return head, tail

    def atom_to_int(self, ref: int) -> int:
        if self.is_cell(ref):
            raise NockCrash(f"Ref {ref} is a cell, not an atom")
        word = self.slots[ref]
        if not (word & TAG_INDIRECT):
            return int(word & MASK_DIRECT_VAL)
        start = int(word & MASK_32)
        count = int((word >> np.uint64(32)) & np.uint64(0x3FFFFFFF))
        if start + count > self.limb_count:
            raise NockCrash("Corrupt indirect atom limb slice")
        acc = 0
        for offset in range(count - 1, -1, -1):
            acc = (acc << 64) | int(self.limbs[start + offset])
        return acc

    def atom_from_i32_array(self, arr: np.ndarray) -> int:
        """Vectorized canonical Nock atom packing from <i4 array directly into uint64 limbs.

        Produces the exact same slot/limb representation as:
          atom_from_int(int.from_bytes(np.asarray(arr, dtype='<i4').ravel().tobytes(), 'little'))
        without creating a Python big int or looping bit-shifts.
        """
        flat_u32 = np.ascontiguousarray(arr, dtype="<i4").ravel().view("<u4")
        n = int(flat_u32.size)
        if n == 0:
            return self._alloc_slot(np.uint64(0))

        # Strip trailing zero uint32s in O(1) for typical non-zero arrays (no index alloc)
        last = n - 1
        while last >= 0 and flat_u32[last] == 0:
            last -= 1
        if last < 0:
            return self._alloc_slot(np.uint64(0))

        eff_n = last + 1
        if eff_n == 1:
            return self._alloc_slot(np.uint64(flat_u32[0]))
        if eff_n == 2:
            lo = int(flat_u32[0])
            hi = int(flat_u32[1])
            val = (hi << 32) | lo
            if val <= int(MASK_DIRECT_VAL):
                return self._alloc_slot(np.uint64(val))

        num_limbs = (eff_n + 1) // 2
        if num_limbs >= (1 << 30):
            raise NockCrash(f"Invalid indirect limb length: {num_limbs}")
        while self.limb_count + num_limbs > self.limbs.size:
            grown = np.zeros(self.limbs.size * 2, dtype=np.uint64)
            grown[: self.limb_count] = self.limbs[: self.limb_count]
            self.limbs = grown

        start = self.limb_count
        full_pairs = eff_n // 2
        if full_pairs > 0:
            self.limbs[start : start + full_pairs] = flat_u32[: full_pairs * 2].view("<u8")
        if eff_n & 1:
            self.limbs[start + full_pairs] = np.uint64(flat_u32[eff_n - 1])
        self.limb_count += num_limbs

        word = TAG_INDIRECT | (np.uint64(num_limbs) << np.uint64(32)) | np.uint64(start)
        return self._alloc_slot(word)

    def atom_to_i32_array(self, ref: int, expected_len: int) -> np.ndarray:
        """Vectorized canonical Nock atom unpacking directly from uint64 limbs to <i4 array."""
        if self.is_cell(ref):
            raise NockCrash(f"Ref {ref} is a cell, not an atom")
        if expected_len < 0:
            raise ValueError(f"expected_len must be non-negative, got {expected_len}")

        word = self.slots[ref]
        if expected_len == 0:
            if word != np.uint64(0):
                raise OverflowError("int too big to convert")
            return np.zeros(0, dtype="<i4")

        out = np.zeros(expected_len, dtype="<i4")
        out_u32 = out.view("<u4")

        if not (word & TAG_INDIRECT):
            val = int(word & MASK_DIRECT_VAL)
            if val == 0:
                return out
            lo = val & 0xFFFFFFFF
            hi = val >> 32
            if expected_len == 1 and hi != 0:
                raise OverflowError("int too big to convert")
            out_u32[0] = lo
            if hi != 0:
                out_u32[1] = hi
            return out

        start = int(word & MASK_32)
        count = int((word >> np.uint64(32)) & np.uint64(0x3FFFFFFF))
        if start + count > self.limb_count:
            raise NockCrash("Corrupt indirect atom limb slice")

        max_limbs = (expected_len + 1) // 2
        if count > max_limbs:
            raise OverflowError("int too big to convert")

        if (expected_len & 1) and count == max_limbs:
            top_limb = int(self.limbs[start + count - 1])
            if (top_limb >> 32) != 0:
                raise OverflowError("int too big to convert")
            full_limbs = count - 1
            if full_limbs > 0:
                out_u32[: full_limbs * 2].view("<u8")[:] = self.limbs[start : start + full_limbs]
            out_u32[full_limbs * 2] = top_limb & 0xFFFFFFFF
        else:
            out_u32[: count * 2].view("<u8")[:] = self.limbs[start : start + count]

        return out

    def from_py(self, obj: int | list | tuple) -> int:
        if isinstance(obj, bool):
            raise NockCrash("Booleans are not Nock nouns; pass 0 or 1")
        if isinstance(obj, int):
            return self.atom_from_int(obj)
        if isinstance(obj, (list, tuple)):
            if len(obj) < 2:
                raise NockCrash("Cell sequence must have at least 2 elements")
            tail = self.from_py(obj[1]) if len(obj) == 2 else self.from_py(list(obj[1:]))
            head = self.from_py(obj[0])
            return self.cell(head, tail)
        raise NockCrash(f"Unsupported noun literal: {type(obj).__name__}")

    def to_py(self, ref: int) -> int | list:
        if self.is_cell(ref):
            h, t = self.split_cell(ref)
            return [self.to_py(h), self.to_py(t)]
        return self.atom_to_int(ref)

    def nouns_equal(self, a_ref: int, b_ref: int) -> bool:
        a_cell = self.is_cell(a_ref)
        b_cell = self.is_cell(b_ref)
        if a_cell != b_cell:
            return False
        if not a_cell:
            return self.atom_to_int(a_ref) == self.atom_to_int(b_ref)
        ah, at = self.split_cell(a_ref)
        bh, bt = self.split_cell(b_ref)
        return self.nouns_equal(ah, bh) and self.nouns_equal(at, bt)


MatmulJetFn = Callable[[NockArena, int], int]


class NockEvaluator:
    def __init__(self, arena: NockArena) -> None:
        self.arena = arena
        self.jets: dict[int, MatmulJetFn] = {}

    def register_jet(self, tag: int, fn: MatmulJetFn) -> None:
        self.jets[tag] = fn

    def slot(self, axis: int, subject: int) -> int:
        if axis <= 0:
            raise NockCrash(f"Invalid Nock axis: {axis}")
        if axis == 1:
            return subject
        head, tail = self.arena.split_cell(subject)
        if axis == 2:
            return head
        if axis == 3:
            return tail
        parent = self.slot(axis // 2, subject)
        return self.slot(2 if (axis % 2 == 0) else 3, parent)

    def hax(self, axis: int, val: int, target: int) -> int:
        """Nock 4K edit (#): replace slot `axis` in `target` with `val`."""
        if axis <= 0:
            raise NockCrash(f"Invalid Nock edit axis: {axis}")
        if axis == 1:
            return val
        if axis % 2 == 0:
            sibling = self.slot(axis + 1, target)
            return self.hax(axis // 2, self.arena.cell(val, sibling), target)
        sibling = self.slot(axis - 1, target)
        return self.hax(axis // 2, self.arena.cell(sibling, val), target)

    def tar(self, subject: int, formula: int) -> int:
        """Evaluate *[subject formula] with iterative tail optimization for opcodes 2/7/8/9."""
        while True:
            if not self.arena.is_cell(formula):
                raise NockCrash("Formula must be a cell")
            head, tail = self.arena.split_cell(formula)

            if self.arena.is_cell(head):
                left = self.tar(subject, head)
                right = self.tar(subject, tail)
                return self.arena.cell(left, right)

            op = self.arena.atom_to_int(head)

            if op == 0:
                if self.arena.is_cell(tail):
                    raise NockCrash("Opcode 0 axis must be an atom")
                axis = self.arena.atom_to_int(tail)
                return self.slot(axis, subject)

            if op == 1:
                return tail

            if not self.arena.is_cell(tail):
                raise NockCrash(f"Opcode {op} requires cell argument")

            if op == 2:
                f_head, f_tail = self.arena.split_cell(tail)
                next_subj = self.tar(subject, f_head)
                formula = self.tar(subject, f_tail)
                subject = next_subj
                continue

            if op == 3:
                val = self.tar(subject, tail)
                return self.arena.atom_from_int(0 if self.arena.is_cell(val) else 1)

            if op == 4:
                val = self.tar(subject, tail)
                if self.arena.is_cell(val):
                    raise NockCrash("Opcode 4 (inc) requires atom")
                return self.arena.atom_from_int(self.arena.atom_to_int(val) + 1)

            if op == 5:
                a_expr, b_expr = self.arena.split_cell(tail)
                lhs = self.tar(subject, a_expr)
                rhs = self.tar(subject, b_expr)
                return self.arena.atom_from_int(0 if self.arena.nouns_equal(lhs, rhs) else 1)

            if op == 6:
                cond_expr, branches = self.arena.split_cell(tail)
                yes_expr, no_expr = self.arena.split_cell(branches)
                cond_val = self.tar(subject, cond_expr)
                if self.arena.is_cell(cond_val):
                    raise NockCrash("Opcode 6 condition must be an atom")
                flag = self.arena.atom_to_int(cond_val)
                if flag == 0:
                    formula = yes_expr
                    continue
                if flag == 1:
                    formula = no_expr
                    continue
                raise NockCrash(f"Opcode 6 condition must be 0 or 1, got {flag}")

            if op == 7:
                f_expr, g_expr = self.arena.split_cell(tail)
                subject = self.tar(subject, f_expr)
                formula = g_expr
                continue

            if op == 8:
                f_expr, g_expr = self.arena.split_cell(tail)
                pinned = self.tar(subject, f_expr)
                subject = self.arena.cell(pinned, subject)
                formula = g_expr
                continue

            if op == 9:
                axis_ref, core_expr = self.arena.split_cell(tail)
                if self.arena.is_cell(axis_ref):
                    raise NockCrash("Opcode 9 axis must be an atom")
                axis = self.arena.atom_to_int(axis_ref)
                core = self.tar(subject, core_expr)
                arm = self.slot(axis, core)
                subject = core
                formula = arm
                continue

            if op == 10:
                edit_pair, target_expr = self.arena.split_cell(tail)
                axis_ref, val_expr = self.arena.split_cell(edit_pair)
                if self.arena.is_cell(axis_ref):
                    raise NockCrash("Opcode 10 axis must be an atom")
                axis = self.arena.atom_to_int(axis_ref)
                new_val = self.tar(subject, val_expr)
                target_noun = self.tar(subject, target_expr)
                return self.hax(axis, new_val, target_noun)

            if op == 11:
                hint_spec, fallback_expr = self.arena.split_cell(tail)
                if self.arena.is_cell(hint_spec):
                    hint_tag_ref, arg_expr = self.arena.split_cell(hint_spec)
                    if not self.arena.is_cell(hint_tag_ref):
                        tag = self.arena.atom_to_int(hint_tag_ref)
                        jet_fn = self.jets.get(tag)
                        if jet_fn is not None:
                            arg_noun = self.tar(subject, arg_expr)
                            return jet_fn(self.arena, arg_noun)
                    self.tar(subject, arg_expr)
                formula = fallback_expr
                continue

            raise NockCrash(f"Unsupported Nock opcode: {op}")


def _unpack_i32_atom(arena: NockArena, ref: int, expected_len: int) -> np.ndarray:
    return arena.atom_to_i32_array(ref, expected_len)


def _pack_i32_array(arena: NockArena, arr: np.ndarray) -> int:
    return arena.atom_from_i32_array(arr)


def _compute_q16_matmul_cpu(a: np.ndarray, b: np.ndarray, q_shift: int = 16) -> np.ndarray:
    if not (0 <= q_shift <= 32):
        raise ValueError("q_shift must be in [0, 32]")
    a_i32 = np.asarray(a, dtype="<i4")
    b_i32 = np.asarray(b, dtype="<i4")
    a_u64 = a_i32.astype("<i8").view("<u8")
    b_u64 = b_i32.astype("<i8").view("<u8")
    acc_u64 = a_u64 @ b_u64
    if q_shift > 0:
        acc_u64 = acc_u64 + np.uint64(1 << (q_shift - 1))
    shifted_i64 = acc_u64.view("<i8") >> np.int64(q_shift)
    low_u32 = (shifted_i64.view("<u8") & np.uint64(0xFFFFFFFF)).astype("<u4")
    return low_u32.view("<i4").copy()


def q16_matmul_jet(arena: NockArena, arg_ref: int) -> int:
    m_ref, r1 = arena.split_cell(arg_ref)
    k_ref, r2 = arena.split_cell(r1)
    n_ref, ab_cell = arena.split_cell(r2)
    a_ref, b_ref = arena.split_cell(ab_cell)

    m = arena.atom_to_int(m_ref)
    k = arena.atom_to_int(k_ref)
    n = arena.atom_to_int(n_ref)

    a = _unpack_i32_atom(arena, a_ref, m * k).reshape((m, k))
    b = _unpack_i32_atom(arena, b_ref, k * n).reshape((k, n))

    out = _compute_q16_matmul_cpu(a, b, q_shift=16)
    return _pack_i32_array(arena, out)


def make_matmul_jet(
    device_idx: int | None = None,
    spv_words: np.ndarray | None = None,
    local_size_x: int = 8,
    local_size_y: int = 8,
    q_shift: int = 16,
    gemv_spv_words: np.ndarray | None = None,
    gemv_local_size_x: int = 64,
    cache_b_below_ref: int | None = None,
    max_b_cache_bytes: int | None = None,
) -> MatmulJetFn:
    """Returns a %matmul jet reusing a persistent VulkanMatmulContext when device_idx is set.

    When `cache_b_below_ref` is set, any B matrix whose Nock arena ref is strictly below that
    checkpoint is uploaded to Vulkan once and reused without re-unpacking or re-uploading.
    """
    vk_ctx: VulkanMatmulContext | None = None
    if device_idx is not None:
        compiled_spv = (
            spv_words
            if spv_words is not None
            else SpirvQ16MatmulEmitter(
                local_size_x=local_size_x,
                local_size_y=local_size_y,
                q_shift=q_shift,
            ).emit()
        )
        compiled_gemv = (
            gemv_spv_words
            if gemv_spv_words is not None
            else SpirvQ16MatmulEmitter(
                local_size_x=gemv_local_size_x,
                local_size_y=1,
                q_shift=q_shift,
            ).emit()
        )
        vk_ctx = VulkanMatmulContext(
            spv_words=compiled_spv,
            device_idx=device_idx,
            local_size_x=local_size_x,
            local_size_y=local_size_y,
            gemv_spv_words=compiled_gemv,
            gemv_local_size_x=gemv_local_size_x,
            max_b_cache_bytes=max_b_cache_bytes,
        )

    def _jet(arena: NockArena, arg_ref: int) -> int:
        m_ref, r1 = arena.split_cell(arg_ref)
        k_ref, r2 = arena.split_cell(r1)
        n_ref, ab_cell = arena.split_cell(r2)
        a_ref, b_ref = arena.split_cell(ab_cell)

        m = arena.atom_to_int(m_ref)
        k = arena.atom_to_int(k_ref)
        n = arena.atom_to_int(n_ref)

        a = _unpack_i32_atom(arena, a_ref, m * k).reshape((m, k))

        if vk_ctx is None:
            b = _unpack_i32_atom(arena, b_ref, k * n).reshape((k, n))
            c = _compute_q16_matmul_cpu(a, b, q_shift=q_shift)
        elif cache_b_below_ref is not None and b_ref < cache_b_below_ref:
            c = vk_ctx.run_cached_b(
                a,
                (id(arena), b_ref, k, n),
                (k, n),
                lambda: _unpack_i32_atom(arena, b_ref, k * n).reshape((k, n)),
            )
        else:
            b = _unpack_i32_atom(arena, b_ref, k * n).reshape((k, n))
            c = vk_ctx.run(a, b)
        return _pack_i32_array(arena, c)

    _jet.vk_ctx = vk_ctx  # type: ignore[attr-defined]
    return _jet
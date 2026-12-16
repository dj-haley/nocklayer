from __future__ import annotations

import struct
import numpy as np

# Core SPIR-V opcodes & constants (SPIR-V 1.3 spec)
SPIRV_MAGIC = 0x07230203
SPIRV_VERSION_1_3 = 0x00010300

CAP_SHADER = 1
ADDR_LOGICAL = 0
MEM_GLSL450 = 1
EXEC_GLCOMPUTE = 5

DECOR_BLOCK = 2
DECOR_ARRAY_STRIDE = 6
DECOR_BUILT_IN = 11
DECOR_BINDING = 33
DECOR_DESCRIPTOR_SET = 34
DECOR_OFFSET = 35

EXEC_MODE_LOCAL_SIZE = 17
BUILT_IN_GLOBAL_INVOCATION_ID = 28

STORAGE_CLASS_INPUT = 1
STORAGE_CLASS_PUSH_CONSTANT = 9
STORAGE_CLASS_STORAGE_BUFFER = 12

OP_MEMORY_MODEL = 14
OP_ENTRY_POINT = 15
OP_EXECUTION_MODE = 16
OP_CAPABILITY = 17

OP_TYPE_VOID = 19
OP_TYPE_BOOL = 20
OP_TYPE_INT = 21
OP_TYPE_VECTOR = 23
OP_TYPE_RUNTIME_ARRAY = 29
OP_TYPE_STRUCT = 30
OP_TYPE_POINTER = 32
OP_TYPE_FUNCTION = 33

OP_CONSTANT = 43
OP_FUNCTION = 54
OP_FUNCTION_END = 56
OP_VARIABLE = 59
OP_LOAD = 61
OP_STORE = 62
OP_ACCESS_CHAIN = 65
OP_DECORATE = 71
OP_MEMBER_DECORATE = 72
OP_COMPOSITE_EXTRACT = 81
OP_BITCAST = 124

OP_I_ADD = 128
OP_I_SUB = 130
OP_I_MUL = 132
OP_U_DIV = 134
OP_U_MOD = 137
OP_I_ADD_CARRY = 149
OP_I_SUB_BORROW = 150
OP_S_MUL_EXTENDED = 152
OP_U_LESS_THAN = 176

OP_SHIFT_RIGHT_LOGICAL = 194
OP_SHIFT_LEFT_LOGICAL = 196
OP_BITWISE_OR = 197

OP_SELECTION_MERGE = 247
OP_LABEL = 248
OP_BRANCH = 249
OP_BRANCH_CONDITIONAL = 250
OP_RETURN = 253

Q_SHIFT = 16
Q_ONE = 1 << Q_SHIFT  # 65536 (1.0 in Q16.16)
# Higher-precision Q7.24 signed int32 fixed-point trig tables (1.0 = 2^24 = 16,777,216)
ROPE_TRIG_SHIFT = 24
ROPE_TRIG_ONE = 1 << ROPE_TRIG_SHIFT
ROPE_TRIG_HALF = 1 << (ROPE_TRIG_SHIFT - 1)  # 0x00800000


def build_rope_tables_q24(
    max_seq_len: int,
    head_dim: int,
    base: float = 10000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically builds Q7.24 (<i4) cos and sin tables of shape (max_seq_len, head_dim // 2)."""
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be positive and even, got {head_dim}")
    if max_seq_len < 0:
        raise ValueError(f"max_seq_len must be non-negative, got {max_seq_len}")
    half_dim = head_dim // 2
    if max_seq_len == 0:
        empty = np.zeros((0, half_dim), dtype="<i4")
        return empty, empty.copy()

    positions = np.arange(max_seq_len, dtype=np.float64)[:, None]
    inv_freq = 1.0 / (base ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)))
    angles = positions * inv_freq[None, :]
    cos_q24 = np.round(np.cos(angles) * ROPE_TRIG_ONE).astype(np.int64).astype("<i4")
    sin_q24 = np.round(np.sin(angles) * ROPE_TRIG_ONE).astype(np.int64).astype("<i4")
    return cos_q24, sin_q24


def _inst(opcode: int, *operands: int) -> list[int]:
    word_count = 1 + len(operands)
    return [((word_count & 0xFFFF) << 16) | (opcode & 0xFFFF), *operands]


def _encode_utf8_words(text: str) -> list[int]:
    raw = text.encode("utf-8") + b"\x00"
    while len(raw) % 4 != 0:
        raw += b"\x00"
    return list(struct.unpack(f"<{len(raw) // 4}I", raw))


class SpirvQ16RopeEmitter:
    """Emits raw uint32 SPIR-V words for deterministic Q16.16 RoPE (adjacent-pair layout).

    Layout:
      X, Y: shape (batch_heads, seq_len, head_dim) or (seq_len, head_dim), dtype <i4 (Q16.16)
            Adjacent pairs: (x_even, x_odd) = (X[..., 2j], X[..., 2j + 1]), j in [0, head_dim/2).
      COS, SIN: shape (table_len, head_dim // 2), dtype <i4 (Q7.24, 1.0 = 2^24).
      Push constants: [total_pairs, seq_len, half_dim, pos_offset].

    Contract per pair (p = seq_pos + pos_offset, j):
      x'_even = i32(((i64(x_even) * i64(cos[p, j]) - i64(x_odd) * i64(sin[p, j]) + 2^23) >> 24) & 0xFFFFFFFF)
      x'_odd  = i32(((i64(x_even) * i64(sin[p, j]) + i64(x_odd) * i64(cos[p, j]) + 2^23) >> 24) & 0xFFFFFFFF)
    """

    def __init__(self, local_size_x: int = 64, layout: str = "adjacent") -> None:
        if local_size_x <= 0:
            raise ValueError("Workgroup local_size_x must be positive")
        if layout not in ("adjacent", "half_split"):
            raise ValueError(f"Unsupported RoPE layout: {layout!r} (expected 'adjacent' or 'half_split')")
        self.local_size_x = int(local_size_x)
        self.layout = layout
        self._next_id = 1

    def alloc_id(self) -> int:
        val = self._next_id
        self._next_id += 1
        return val

    def emit(self) -> np.ndarray:
        self._next_id = 1

        t_void = self.alloc_id()
        t_bool = self.alloc_id()
        t_u32 = self.alloc_id()
        t_i32 = self.alloc_id()
        t_u32_vec3 = self.alloc_id()
        t_fn_void = self.alloc_id()
        t_i32_pair = self.alloc_id()
        t_u32_pair = self.alloc_id()

        t_rt_arr_i32 = self.alloc_id()
        t_buf_x = self.alloc_id()
        t_buf_cos = self.alloc_id()
        t_buf_sin = self.alloc_id()
        t_buf_y = self.alloc_id()
        t_dims_struct = self.alloc_id()

        t_ptr_in_u32_vec3 = self.alloc_id()
        t_ptr_push_dims = self.alloc_id()
        t_ptr_push_u32 = self.alloc_id()
        t_ptr_ssbo_buf_x = self.alloc_id()
        t_ptr_ssbo_buf_cos = self.alloc_id()
        t_ptr_ssbo_buf_sin = self.alloc_id()
        t_ptr_ssbo_buf_y = self.alloc_id()
        t_ptr_ssbo_i32 = self.alloc_id()

        c_u32_0 = self.alloc_id()
        c_u32_1 = self.alloc_id()
        c_u32_2 = self.alloc_id()
        c_u32_3 = self.alloc_id()
        c_u32_8 = self.alloc_id()
        c_u32_24 = self.alloc_id()
        c_u32_half = self.alloc_id()

        v_gl_invoc_id = self.alloc_id()
        v_push_dims = self.alloc_id()
        v_ssbo_x = self.alloc_id()
        v_ssbo_cos = self.alloc_id()
        v_ssbo_sin = self.alloc_id()
        v_ssbo_y = self.alloc_id()

        fn_main = self.alloc_id()
        b_entry = self.alloc_id()
        b_in_bounds = self.alloc_id()
        b_return = self.alloc_id()

        fn_body: list[int] = []

        def emit_op(opcode: int, *operands: int) -> None:
            nonlocal fn_body
            fn_body += _inst(opcode, *operands)

        def emit_res(opcode: int, res_type: int, *operands: int) -> int:
            rid = self.alloc_id()
            emit_op(opcode, res_type, rid, *operands)
            return rid

        def emit_smul64(a_i32: int, b_i32: int) -> tuple[int, int]:
            pair = emit_res(OP_S_MUL_EXTENDED, t_i32_pair, a_i32, b_i32)
            lo_i = emit_res(OP_COMPOSITE_EXTRACT, t_i32, pair, 0)
            hi_i = emit_res(OP_COMPOSITE_EXTRACT, t_i32, pair, 1)
            return emit_res(OP_BITCAST, t_u32, lo_i), emit_res(OP_BITCAST, t_u32, hi_i)

        def emit_round_shift24(lo: int, hi: int) -> int:
            rnd = emit_res(OP_I_ADD_CARRY, t_u32_pair, lo, c_u32_half)
            r_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, rnd, 0)
            r_c = emit_res(OP_COMPOSITE_EXTRACT, t_u32, rnd, 1)
            r_hi = emit_res(OP_I_ADD, t_u32, hi, r_c)
            p_lo = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, r_lo, c_u32_24)
            p_hi = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, r_hi, c_u32_8)
            u = emit_res(OP_BITWISE_OR, t_u32, p_lo, p_hi)
            return emit_res(OP_BITCAST, t_i32, u)

        emit_op(OP_FUNCTION, t_void, fn_main, 0, t_fn_void)
        emit_op(OP_LABEL, b_entry)

        gid_vec = emit_res(OP_LOAD, t_u32_vec3, v_gl_invoc_id)
        pair_idx = emit_res(OP_COMPOSITE_EXTRACT, t_u32, gid_vec, 0)

        ptr_tp = emit_res(OP_ACCESS_CHAIN, t_ptr_push_u32, v_push_dims, c_u32_0)
        total_pairs = emit_res(OP_LOAD, t_u32, ptr_tp)
        ptr_sl = emit_res(OP_ACCESS_CHAIN, t_ptr_push_u32, v_push_dims, c_u32_1)
        seq_len = emit_res(OP_LOAD, t_u32, ptr_sl)
        ptr_hd = emit_res(OP_ACCESS_CHAIN, t_ptr_push_u32, v_push_dims, c_u32_2)
        half_dim = emit_res(OP_LOAD, t_u32, ptr_hd)
        ptr_po = emit_res(OP_ACCESS_CHAIN, t_ptr_push_u32, v_push_dims, c_u32_3)
        pos_offset = emit_res(OP_LOAD, t_u32, ptr_po)

        in_bounds = emit_res(OP_U_LESS_THAN, t_bool, pair_idx, total_pairs)
        emit_op(OP_SELECTION_MERGE, b_return, 0)
        emit_op(OP_BRANCH_CONDITIONAL, in_bounds, b_in_bounds, b_return)

        emit_op(OP_LABEL, b_in_bounds)
        j = emit_res(OP_U_MOD, t_u32, pair_idx, half_dim)
        row_idx = emit_res(OP_U_DIV, t_u32, pair_idx, half_dim)
        seq_pos = emit_res(OP_U_MOD, t_u32, row_idx, seq_len)
        table_pos = emit_res(OP_I_ADD, t_u32, seq_pos, pos_offset)
        trig_base = emit_res(OP_I_MUL, t_u32, table_pos, half_dim)
        trig_idx = emit_res(OP_I_ADD, t_u32, trig_base, j)

        if self.layout == "adjacent":
            even_idx = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, pair_idx, c_u32_1)
            odd_idx = emit_res(OP_I_ADD, t_u32, even_idx, c_u32_1)
        else:
            # half_split (rotate_half): (x[..., j], x[..., j + half_dim])
            row_half = emit_res(OP_I_MUL, t_u32, row_idx, half_dim)
            row_base = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, row_half, c_u32_1)
            even_idx = emit_res(OP_I_ADD, t_u32, row_base, j)
            odd_idx = emit_res(OP_I_ADD, t_u32, even_idx, half_dim)

        ptr_xe = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_x, c_u32_0, even_idx)
        x_even = emit_res(OP_LOAD, t_i32, ptr_xe)
        ptr_xo = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_x, c_u32_0, odd_idx)
        x_odd = emit_res(OP_LOAD, t_i32, ptr_xo)

        ptr_c = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_cos, c_u32_0, trig_idx)
        cos_v = emit_res(OP_LOAD, t_i32, ptr_c)
        ptr_s = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_sin, c_u32_0, trig_idx)
        sin_v = emit_res(OP_LOAD, t_i32, ptr_s)

        # x'_even = round_half_up((x_even * cos - x_odd * sin) >> 24)
        ec_lo, ec_hi = emit_smul64(x_even, cos_v)
        os_lo, os_hi = emit_smul64(x_odd, sin_v)
        sub_pair = emit_res(OP_I_SUB_BORROW, t_u32_pair, ec_lo, os_lo)
        diff_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, sub_pair, 0)
        borrow = emit_res(OP_COMPOSITE_EXTRACT, t_u32, sub_pair, 1)
        diff_hi0 = emit_res(OP_I_SUB, t_u32, ec_hi, os_hi)
        diff_hi = emit_res(OP_I_SUB, t_u32, diff_hi0, borrow)
        out_even = emit_round_shift24(diff_lo, diff_hi)

        # x'_odd = round_half_up((x_even * sin + x_odd * cos) >> 24)
        es_lo, es_hi = emit_smul64(x_even, sin_v)
        oc_lo, oc_hi = emit_smul64(x_odd, cos_v)
        add_pair = emit_res(OP_I_ADD_CARRY, t_u32_pair, es_lo, oc_lo)
        sum_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, add_pair, 0)
        carry = emit_res(OP_COMPOSITE_EXTRACT, t_u32, add_pair, 1)
        sum_hi0 = emit_res(OP_I_ADD, t_u32, es_hi, oc_hi)
        sum_hi = emit_res(OP_I_ADD, t_u32, sum_hi0, carry)
        out_odd = emit_round_shift24(sum_lo, sum_hi)

        ptr_ye = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_y, c_u32_0, even_idx)
        emit_op(OP_STORE, ptr_ye, out_even)
        ptr_yo = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_y, c_u32_0, odd_idx)
        emit_op(OP_STORE, ptr_yo, out_odd)
        emit_op(OP_BRANCH, b_return)

        emit_op(OP_LABEL, b_return)
        emit_op(OP_RETURN)
        emit_op(OP_FUNCTION_END)

        caps = _inst(OP_CAPABILITY, CAP_SHADER)
        mem_model = _inst(OP_MEMORY_MODEL, ADDR_LOGICAL, MEM_GLSL450)
        entry_points = _inst(
            OP_ENTRY_POINT,
            EXEC_GLCOMPUTE,
            fn_main,
            *_encode_utf8_words("main"),
            v_gl_invoc_id,
        )
        exec_modes = _inst(
            OP_EXECUTION_MODE, fn_main, EXEC_MODE_LOCAL_SIZE, self.local_size_x, 1, 1
        )

        decors: list[int] = []
        decors += _inst(
            OP_DECORATE, v_gl_invoc_id, DECOR_BUILT_IN, BUILT_IN_GLOBAL_INVOCATION_ID
        )
        decors += _inst(OP_DECORATE, t_rt_arr_i32, DECOR_ARRAY_STRIDE, 4)
        for buf_type in (t_buf_x, t_buf_cos, t_buf_sin, t_buf_y):
            decors += _inst(OP_DECORATE, buf_type, DECOR_BLOCK)
            decors += _inst(OP_MEMBER_DECORATE, buf_type, 0, DECOR_OFFSET, 0)
        decors += _inst(OP_DECORATE, t_dims_struct, DECOR_BLOCK)
        for i in range(4):
            decors += _inst(OP_MEMBER_DECORATE, t_dims_struct, i, DECOR_OFFSET, i * 4)
        for binding_idx, var_id in enumerate((v_ssbo_x, v_ssbo_cos, v_ssbo_sin, v_ssbo_y)):
            decors += _inst(OP_DECORATE, var_id, DECOR_DESCRIPTOR_SET, 0)
            decors += _inst(OP_DECORATE, var_id, DECOR_BINDING, binding_idx)

        types_consts_globals: list[int] = []
        types_consts_globals += _inst(OP_TYPE_VOID, t_void)
        types_consts_globals += _inst(OP_TYPE_BOOL, t_bool)
        types_consts_globals += _inst(OP_TYPE_INT, t_u32, 32, 0)
        types_consts_globals += _inst(OP_TYPE_INT, t_i32, 32, 1)
        types_consts_globals += _inst(OP_TYPE_VECTOR, t_u32_vec3, t_u32, 3)
        types_consts_globals += _inst(OP_TYPE_FUNCTION, t_fn_void, t_void)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_i32_pair, t_i32, t_i32)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_u32_pair, t_u32, t_u32)

        types_consts_globals += _inst(OP_TYPE_RUNTIME_ARRAY, t_rt_arr_i32, t_i32)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_buf_x, t_rt_arr_i32)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_buf_cos, t_rt_arr_i32)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_buf_sin, t_rt_arr_i32)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_buf_y, t_rt_arr_i32)
        types_consts_globals += _inst(
            OP_TYPE_STRUCT, t_dims_struct, t_u32, t_u32, t_u32, t_u32
        )

        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_in_u32_vec3, STORAGE_CLASS_INPUT, t_u32_vec3
        )
        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_push_dims, STORAGE_CLASS_PUSH_CONSTANT, t_dims_struct
        )
        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_push_u32, STORAGE_CLASS_PUSH_CONSTANT, t_u32
        )
        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_ssbo_buf_x, STORAGE_CLASS_STORAGE_BUFFER, t_buf_x
        )
        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_ssbo_buf_cos, STORAGE_CLASS_STORAGE_BUFFER, t_buf_cos
        )
        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_ssbo_buf_sin, STORAGE_CLASS_STORAGE_BUFFER, t_buf_sin
        )
        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_ssbo_buf_y, STORAGE_CLASS_STORAGE_BUFFER, t_buf_y
        )
        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_ssbo_i32, STORAGE_CLASS_STORAGE_BUFFER, t_i32
        )

        types_consts_globals += _inst(OP_CONSTANT, t_u32, c_u32_0, 0)
        types_consts_globals += _inst(OP_CONSTANT, t_u32, c_u32_1, 1)
        types_consts_globals += _inst(OP_CONSTANT, t_u32, c_u32_2, 2)
        types_consts_globals += _inst(OP_CONSTANT, t_u32, c_u32_3, 3)
        types_consts_globals += _inst(OP_CONSTANT, t_u32, c_u32_8, 32 - ROPE_TRIG_SHIFT)
        types_consts_globals += _inst(OP_CONSTANT, t_u32, c_u32_24, ROPE_TRIG_SHIFT)
        types_consts_globals += _inst(OP_CONSTANT, t_u32, c_u32_half, ROPE_TRIG_HALF)

        types_consts_globals += _inst(
            OP_VARIABLE, t_ptr_in_u32_vec3, v_gl_invoc_id, STORAGE_CLASS_INPUT
        )
        types_consts_globals += _inst(
            OP_VARIABLE, t_ptr_push_dims, v_push_dims, STORAGE_CLASS_PUSH_CONSTANT
        )
        types_consts_globals += _inst(
            OP_VARIABLE, t_ptr_ssbo_buf_x, v_ssbo_x, STORAGE_CLASS_STORAGE_BUFFER
        )
        types_consts_globals += _inst(
            OP_VARIABLE, t_ptr_ssbo_buf_cos, v_ssbo_cos, STORAGE_CLASS_STORAGE_BUFFER
        )
        types_consts_globals += _inst(
            OP_VARIABLE, t_ptr_ssbo_buf_sin, v_ssbo_sin, STORAGE_CLASS_STORAGE_BUFFER
        )
        types_consts_globals += _inst(
            OP_VARIABLE, t_ptr_ssbo_buf_y, v_ssbo_y, STORAGE_CLASS_STORAGE_BUFFER
        )

        body = (
            caps
            + mem_model
            + entry_points
            + exec_modes
            + decors
            + types_consts_globals
            + fn_body
        )
        header = [SPIRV_MAGIC, SPIRV_VERSION_1_3, 0, self._next_id, 0]
        return np.asarray(header + body, dtype=np.uint32)


if __name__ == "__main__":
    words = SpirvQ16RopeEmitter(local_size_x=64).emit()
    print(f"Emitted {words.size} uint32 words ({words.nbytes} bytes)")
    with open("q16_rope.spv", "wb") as f:
        f.write(words.astype("<u4").tobytes())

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
OP_I_ADD_CARRY = 149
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
Q_ONE = 1 << Q_SHIFT  # 65536
Q_HALF = 1 << (Q_SHIFT - 1)  # 0x8000


def _inst(opcode: int, *operands: int) -> list[int]:
    word_count = 1 + len(operands)
    return [((word_count & 0xFFFF) << 16) | (opcode & 0xFFFF), *operands]


def _encode_utf8_words(text: str) -> list[int]:
    raw = text.encode("utf-8") + b"\x00"
    while len(raw) % 4 != 0:
        raw += b"\x00"
    return list(struct.unpack(f"<{len(raw) // 4}I", raw))


class SpirvQ16MulEmitter:
    """Emits raw uint32 SPIR-V words for deterministic element-wise Q16.16 multiply.

    Contract:
      prod = i64(A[i]) * i64(B[i])   (via OpSMulExtended)
      Y[i] = i32(((prod + 0x8000) >> 16) & 0xFFFFFFFF)  (round-half-up, wrap mod 2^32)
    """

    def __init__(self, local_size_x: int = 64) -> None:
        if local_size_x <= 0:
            raise ValueError("Workgroup local_size_x must be positive")
        self.local_size_x = int(local_size_x)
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
        t_buf_a = self.alloc_id()
        t_buf_b = self.alloc_id()
        t_buf_y = self.alloc_id()
        t_dims_struct = self.alloc_id()

        t_ptr_in_u32_vec3 = self.alloc_id()
        t_ptr_push_dims = self.alloc_id()
        t_ptr_push_u32 = self.alloc_id()
        t_ptr_ssbo_buf_a = self.alloc_id()
        t_ptr_ssbo_buf_b = self.alloc_id()
        t_ptr_ssbo_buf_y = self.alloc_id()
        t_ptr_ssbo_i32 = self.alloc_id()

        c_u32_0 = self.alloc_id()
        c_u32_16 = self.alloc_id()
        c_u32_half = self.alloc_id()

        v_gl_invoc_id = self.alloc_id()
        v_push_dims = self.alloc_id()
        v_ssbo_a = self.alloc_id()
        v_ssbo_b = self.alloc_id()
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

        emit_op(OP_FUNCTION, t_void, fn_main, 0, t_fn_void)
        emit_op(OP_LABEL, b_entry)

        gid_vec = emit_res(OP_LOAD, t_u32_vec3, v_gl_invoc_id)
        idx = emit_res(OP_COMPOSITE_EXTRACT, t_u32, gid_vec, 0)
        ptr_n = emit_res(OP_ACCESS_CHAIN, t_ptr_push_u32, v_push_dims, c_u32_0)
        n_len = emit_res(OP_LOAD, t_u32, ptr_n)

        in_bounds = emit_res(OP_U_LESS_THAN, t_bool, idx, n_len)
        emit_op(OP_SELECTION_MERGE, b_return, 0)
        emit_op(OP_BRANCH_CONDITIONAL, in_bounds, b_in_bounds, b_return)

        emit_op(OP_LABEL, b_in_bounds)
        ptr_a = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_a, c_u32_0, idx)
        a_val = emit_res(OP_LOAD, t_i32, ptr_a)
        ptr_b = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_b, c_u32_0, idx)
        b_val = emit_res(OP_LOAD, t_i32, ptr_b)

        mul_pair = emit_res(OP_S_MUL_EXTENDED, t_i32_pair, a_val, b_val)
        prod_lo_i = emit_res(OP_COMPOSITE_EXTRACT, t_i32, mul_pair, 0)
        prod_hi_i = emit_res(OP_COMPOSITE_EXTRACT, t_i32, mul_pair, 1)
        prod_lo = emit_res(OP_BITCAST, t_u32, prod_lo_i)
        prod_hi = emit_res(OP_BITCAST, t_u32, prod_hi_i)

        rnd_pair = emit_res(OP_I_ADD_CARRY, t_u32_pair, prod_lo, c_u32_half)
        rnd_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, rnd_pair, 0)
        rnd_carry = emit_res(OP_COMPOSITE_EXTRACT, t_u32, rnd_pair, 1)
        rnd_hi = emit_res(OP_I_ADD, t_u32, prod_hi, rnd_carry)

        lo_part = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, rnd_lo, c_u32_16)
        hi_part = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, rnd_hi, c_u32_16)
        y_u32 = emit_res(OP_BITWISE_OR, t_u32, lo_part, hi_part)
        y_i32 = emit_res(OP_BITCAST, t_i32, y_u32)

        ptr_y = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_y, c_u32_0, idx)
        emit_op(OP_STORE, ptr_y, y_i32)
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
        for buf_type in (t_buf_a, t_buf_b, t_buf_y):
            decors += _inst(OP_DECORATE, buf_type, DECOR_BLOCK)
            decors += _inst(OP_MEMBER_DECORATE, buf_type, 0, DECOR_OFFSET, 0)
        decors += _inst(OP_DECORATE, t_dims_struct, DECOR_BLOCK)
        decors += _inst(OP_MEMBER_DECORATE, t_dims_struct, 0, DECOR_OFFSET, 0)
        for binding_idx, var_id in enumerate((v_ssbo_a, v_ssbo_b, v_ssbo_y)):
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
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_buf_a, t_rt_arr_i32)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_buf_b, t_rt_arr_i32)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_buf_y, t_rt_arr_i32)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_dims_struct, t_u32)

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
            OP_TYPE_POINTER, t_ptr_ssbo_buf_a, STORAGE_CLASS_STORAGE_BUFFER, t_buf_a
        )
        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_ssbo_buf_b, STORAGE_CLASS_STORAGE_BUFFER, t_buf_b
        )
        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_ssbo_buf_y, STORAGE_CLASS_STORAGE_BUFFER, t_buf_y
        )
        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_ssbo_i32, STORAGE_CLASS_STORAGE_BUFFER, t_i32
        )

        types_consts_globals += _inst(OP_CONSTANT, t_u32, c_u32_0, 0)
        types_consts_globals += _inst(OP_CONSTANT, t_u32, c_u32_16, Q_SHIFT)
        types_consts_globals += _inst(OP_CONSTANT, t_u32, c_u32_half, Q_HALF)

        types_consts_globals += _inst(
            OP_VARIABLE, t_ptr_in_u32_vec3, v_gl_invoc_id, STORAGE_CLASS_INPUT
        )
        types_consts_globals += _inst(
            OP_VARIABLE, t_ptr_push_dims, v_push_dims, STORAGE_CLASS_PUSH_CONSTANT
        )
        types_consts_globals += _inst(
            OP_VARIABLE, t_ptr_ssbo_buf_a, v_ssbo_a, STORAGE_CLASS_STORAGE_BUFFER
        )
        types_consts_globals += _inst(
            OP_VARIABLE, t_ptr_ssbo_buf_b, v_ssbo_b, STORAGE_CLASS_STORAGE_BUFFER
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
    words = SpirvQ16MulEmitter(local_size_x=64).emit()
    print(f"Emitted {words.size} uint32 words ({words.nbytes} bytes)")
    with open("q16_mul.spv", "wb") as f:
        f.write(words.astype("<u4").tobytes())

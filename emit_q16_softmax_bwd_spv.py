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
STORAGE_CLASS_FUNCTION = 7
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
OP_I_ADD_CARRY = 149
OP_S_MUL_EXTENDED = 152

OP_LOGICAL_AND = 167
OP_U_GREATER_THAN = 172
OP_U_LESS_THAN = 176

OP_SHIFT_RIGHT_LOGICAL = 194
OP_SHIFT_LEFT_LOGICAL = 196
OP_BITWISE_OR = 197

OP_LOOP_MERGE = 246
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


class SpirvQ16SoftmaxBwdEmitter:
    """Emits pure-integer SPIR-V 1.3 for deterministic row-wise Q16.16 softmax backward.

    Inputs:
      binding 0: p  (<i4 Q16.16, shape (M, N)) forward softmax probabilities
      binding 1: dy (<i4 Q16.16, shape (M, N)) upstream gradient
    Output:
      binding 2: dx (<i4 Q16.16, shape (M, N))

    Contract per row r in [0, M):
      1. dot = sum_{c=0}^{N-1} i64(p[r, c]) * i64(dy[r, c]) in Q32.32 (signed 64-bit).
      2. dot_q16 = i32(((dot + 0x8000) >> 16) & 0xFFFFFFFF).
      3. For c in [0, N):
           diff = i32((dy[r, c] - dot_q16) & 0xFFFFFFFF)
           dx[r, c] = i32(((i64(p[r, c]) * i64(diff) + 0x8000) >> 16) & 0xFFFFFFFF)
    """

    def __init__(self, local_size_x: int = 64) -> None:
        if local_size_x <= 0:
            raise ValueError("Workgroup local_size_x must be positive")
        self.local_size_x = int(local_size_x)

    def emit(self) -> np.ndarray:
        next_id = 1

        def alloc_id() -> int:
            nonlocal next_id
            v = next_id
            next_id += 1
            return v

        t_void = alloc_id()
        t_bool = alloc_id()
        t_u32 = alloc_id()
        t_i32 = alloc_id()
        t_u32_vec3 = alloc_id()
        t_fn_void = alloc_id()
        t_u32_pair = alloc_id()
        t_i32_pair = alloc_id()

        t_rt_arr_i32 = alloc_id()
        t_buf_p = alloc_id()
        t_buf_dy = alloc_id()
        t_buf_dx = alloc_id()
        t_dims_struct = alloc_id()

        t_ptr_in_u32_vec3 = alloc_id()
        t_ptr_push_dims = alloc_id()
        t_ptr_push_u32 = alloc_id()
        t_ptr_ssbo_buf_p = alloc_id()
        t_ptr_ssbo_buf_dy = alloc_id()
        t_ptr_ssbo_buf_dx = alloc_id()
        t_ptr_ssbo_i32 = alloc_id()
        t_ptr_fn_u32 = alloc_id()

        u32_consts: dict[int, int] = {}

        def get_u32_const(val: int) -> int:
            v = int(val) & 0xFFFFFFFF
            if v not in u32_consts:
                u32_consts[v] = alloc_id()
            return u32_consts[v]

        c_u32_0 = get_u32_const(0)
        c_u32_1 = get_u32_const(1)
        c_u32_16 = get_u32_const(Q_SHIFT)
        c_u32_half = get_u32_const(Q_HALF)

        v_gl_invoc_id = alloc_id()
        v_push_dims = alloc_id()
        v_ssbo_p = alloc_id()
        v_ssbo_dy = alloc_id()
        v_ssbo_dx = alloc_id()

        fn_main = alloc_id()
        b_entry = alloc_id()
        b_in_bounds = alloc_id()
        b_dot_hdr = alloc_id()
        b_dot_cond = alloc_id()
        b_dot_body = alloc_id()
        b_dot_latch = alloc_id()
        b_dot_exit = alloc_id()
        b_out_hdr = alloc_id()
        b_out_cond = alloc_id()
        b_out_body = alloc_id()
        b_out_latch = alloc_id()
        b_out_exit = alloc_id()
        b_return = alloc_id()

        v_c = alloc_id()
        v_acc_lo = alloc_id()
        v_acc_hi = alloc_id()

        fn_body: list[int] = []

        def emit_op(opcode: int, *operands: int) -> None:
            nonlocal fn_body
            fn_body += _inst(opcode, *operands)

        def emit_res(opcode: int, res_type: int, *operands: int) -> int:
            rid = alloc_id()
            emit_op(opcode, res_type, rid, *operands)
            return rid

        emit_op(OP_FUNCTION, t_void, fn_main, 0, t_fn_void)
        emit_op(OP_LABEL, b_entry)
        for v_id in (v_c, v_acc_lo, v_acc_hi):
            emit_op(OP_VARIABLE, t_ptr_fn_u32, v_id, STORAGE_CLASS_FUNCTION)

        gid_vec = emit_res(OP_LOAD, t_u32_vec3, v_gl_invoc_id)
        row = emit_res(OP_COMPOSITE_EXTRACT, t_u32, gid_vec, 0)

        ptr_m = emit_res(OP_ACCESS_CHAIN, t_ptr_push_u32, v_push_dims, c_u32_0)
        m_dim = emit_res(OP_LOAD, t_u32, ptr_m)
        ptr_n = emit_res(OP_ACCESS_CHAIN, t_ptr_push_u32, v_push_dims, c_u32_1)
        n_dim = emit_res(OP_LOAD, t_u32, ptr_n)

        cmp_row = emit_res(OP_U_LESS_THAN, t_bool, row, m_dim)
        cmp_n_pos = emit_res(OP_U_GREATER_THAN, t_bool, n_dim, c_u32_0)
        in_bounds = emit_res(OP_LOGICAL_AND, t_bool, cmp_row, cmp_n_pos)
        emit_op(OP_SELECTION_MERGE, b_return, 0)
        emit_op(OP_BRANCH_CONDITIONAL, in_bounds, b_in_bounds, b_return)

        # Pass 1: dot = sum_c i64(p[r, c]) * i64(dy[r, c])
        emit_op(OP_LABEL, b_in_bounds)
        row_base = emit_res(OP_I_MUL, t_u32, row, n_dim)
        emit_op(OP_STORE, v_acc_lo, c_u32_0)
        emit_op(OP_STORE, v_acc_hi, c_u32_0)
        emit_op(OP_STORE, v_c, c_u32_0)
        emit_op(OP_BRANCH, b_dot_hdr)

        emit_op(OP_LABEL, b_dot_hdr)
        emit_op(OP_LOOP_MERGE, b_dot_exit, b_dot_latch, 0)
        emit_op(OP_BRANCH, b_dot_cond)

        emit_op(OP_LABEL, b_dot_cond)
        c_dot = emit_res(OP_LOAD, t_u32, v_c)
        cmp_c_dot = emit_res(OP_U_LESS_THAN, t_bool, c_dot, n_dim)
        emit_op(OP_BRANCH_CONDITIONAL, cmp_c_dot, b_dot_body, b_dot_exit)

        emit_op(OP_LABEL, b_dot_body)
        idx_dot = emit_res(OP_I_ADD, t_u32, row_base, c_dot)
        ptr_p = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_p, c_u32_0, idx_dot)
        p_val = emit_res(OP_LOAD, t_i32, ptr_p)
        ptr_dy = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_dy, c_u32_0, idx_dot)
        dy_val = emit_res(OP_LOAD, t_i32, ptr_dy)

        mul_pair = emit_res(OP_S_MUL_EXTENDED, t_i32_pair, p_val, dy_val)
        prod_lo_i = emit_res(OP_COMPOSITE_EXTRACT, t_i32, mul_pair, 0)
        prod_hi_i = emit_res(OP_COMPOSITE_EXTRACT, t_i32, mul_pair, 1)
        prod_lo = emit_res(OP_BITCAST, t_u32, prod_lo_i)
        prod_hi = emit_res(OP_BITCAST, t_u32, prod_hi_i)

        cur_lo = emit_res(OP_LOAD, t_u32, v_acc_lo)
        cur_hi = emit_res(OP_LOAD, t_u32, v_acc_hi)
        add_pair = emit_res(OP_I_ADD_CARRY, t_u32_pair, cur_lo, prod_lo)
        next_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, add_pair, 0)
        carry = emit_res(OP_COMPOSITE_EXTRACT, t_u32, add_pair, 1)
        hi_tmp = emit_res(OP_I_ADD, t_u32, cur_hi, prod_hi)
        next_hi = emit_res(OP_I_ADD, t_u32, hi_tmp, carry)
        emit_op(OP_STORE, v_acc_lo, next_lo)
        emit_op(OP_STORE, v_acc_hi, next_hi)
        emit_op(OP_BRANCH, b_dot_latch)

        emit_op(OP_LABEL, b_dot_latch)
        c_dot_next = emit_res(OP_I_ADD, t_u32, c_dot, c_u32_1)
        emit_op(OP_STORE, v_c, c_dot_next)
        emit_op(OP_BRANCH, b_dot_hdr)

        # Round dot to Q16.16: dot_q16 = (dot + 0x8000) >> 16
        emit_op(OP_LABEL, b_dot_exit)
        acc_lo_f = emit_res(OP_LOAD, t_u32, v_acc_lo)
        acc_hi_f = emit_res(OP_LOAD, t_u32, v_acc_hi)
        dr_pair = emit_res(OP_I_ADD_CARRY, t_u32_pair, acc_lo_f, c_u32_half)
        dr_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, dr_pair, 0)
        dr_c = emit_res(OP_COMPOSITE_EXTRACT, t_u32, dr_pair, 1)
        dr_hi = emit_res(OP_I_ADD, t_u32, acc_hi_f, dr_c)
        d_sh_lo = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, dr_lo, c_u32_16)
        d_sh_hi = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, dr_hi, c_u32_16)
        dot_u32 = emit_res(OP_BITWISE_OR, t_u32, d_sh_lo, d_sh_hi)
        dot_q16 = emit_res(OP_BITCAST, t_i32, dot_u32)

        # Pass 2: dx[r, c] = ((i64(p[r, c]) * i64(dy[r, c] - dot_q16) + 0x8000) >> 16)
        emit_op(OP_STORE, v_c, c_u32_0)
        emit_op(OP_BRANCH, b_out_hdr)

        emit_op(OP_LABEL, b_out_hdr)
        emit_op(OP_LOOP_MERGE, b_out_exit, b_out_latch, 0)
        emit_op(OP_BRANCH, b_out_cond)

        emit_op(OP_LABEL, b_out_cond)
        c_out = emit_res(OP_LOAD, t_u32, v_c)
        cmp_c_out = emit_res(OP_U_LESS_THAN, t_bool, c_out, n_dim)
        emit_op(OP_BRANCH_CONDITIONAL, cmp_c_out, b_out_body, b_out_exit)

        emit_op(OP_LABEL, b_out_body)
        idx_out = emit_res(OP_I_ADD, t_u32, row_base, c_out)
        ptr_po = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_p, c_u32_0, idx_out)
        po_val = emit_res(OP_LOAD, t_i32, ptr_po)
        ptr_dyo = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_dy, c_u32_0, idx_out)
        dyo_val = emit_res(OP_LOAD, t_i32, ptr_dyo)

        diff_i32 = emit_res(OP_I_SUB, t_i32, dyo_val, dot_q16)
        om_pair = emit_res(OP_S_MUL_EXTENDED, t_i32_pair, po_val, diff_i32)
        om_lo_i = emit_res(OP_COMPOSITE_EXTRACT, t_i32, om_pair, 0)
        om_hi_i = emit_res(OP_COMPOSITE_EXTRACT, t_i32, om_pair, 1)
        om_lo = emit_res(OP_BITCAST, t_u32, om_lo_i)
        om_hi = emit_res(OP_BITCAST, t_u32, om_hi_i)

        or_pair = emit_res(OP_I_ADD_CARRY, t_u32_pair, om_lo, c_u32_half)
        or_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, or_pair, 0)
        or_c = emit_res(OP_COMPOSITE_EXTRACT, t_u32, or_pair, 1)
        or_hi = emit_res(OP_I_ADD, t_u32, om_hi, or_c)

        ox_lo = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, or_lo, c_u32_16)
        ox_hi = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, or_hi, c_u32_16)
        dx_u32 = emit_res(OP_BITWISE_OR, t_u32, ox_lo, ox_hi)
        dx_i32 = emit_res(OP_BITCAST, t_i32, dx_u32)

        ptr_dx = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_dx, c_u32_0, idx_out)
        emit_op(OP_STORE, ptr_dx, dx_i32)
        emit_op(OP_BRANCH, b_out_latch)

        emit_op(OP_LABEL, b_out_latch)
        c_out_next = emit_res(OP_I_ADD, t_u32, c_out, c_u32_1)
        emit_op(OP_STORE, v_c, c_out_next)
        emit_op(OP_BRANCH, b_out_hdr)

        emit_op(OP_LABEL, b_out_exit)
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
        for buf_type in (t_buf_p, t_buf_dy, t_buf_dx):
            decors += _inst(OP_DECORATE, buf_type, DECOR_BLOCK)
            decors += _inst(OP_MEMBER_DECORATE, buf_type, 0, DECOR_OFFSET, 0)
        decors += _inst(OP_DECORATE, t_dims_struct, DECOR_BLOCK)
        decors += _inst(OP_MEMBER_DECORATE, t_dims_struct, 0, DECOR_OFFSET, 0)
        decors += _inst(OP_MEMBER_DECORATE, t_dims_struct, 1, DECOR_OFFSET, 4)
        for binding_idx, var_id in enumerate((v_ssbo_p, v_ssbo_dy, v_ssbo_dx)):
            decors += _inst(OP_DECORATE, var_id, DECOR_DESCRIPTOR_SET, 0)
            decors += _inst(OP_DECORATE, var_id, DECOR_BINDING, binding_idx)

        types_consts_globals: list[int] = []
        types_consts_globals += _inst(OP_TYPE_VOID, t_void)
        types_consts_globals += _inst(OP_TYPE_BOOL, t_bool)
        types_consts_globals += _inst(OP_TYPE_INT, t_u32, 32, 0)
        types_consts_globals += _inst(OP_TYPE_INT, t_i32, 32, 1)
        types_consts_globals += _inst(OP_TYPE_VECTOR, t_u32_vec3, t_u32, 3)
        types_consts_globals += _inst(OP_TYPE_FUNCTION, t_fn_void, t_void)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_u32_pair, t_u32, t_u32)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_i32_pair, t_i32, t_i32)

        types_consts_globals += _inst(OP_TYPE_RUNTIME_ARRAY, t_rt_arr_i32, t_i32)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_buf_p, t_rt_arr_i32)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_buf_dy, t_rt_arr_i32)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_buf_dx, t_rt_arr_i32)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_dims_struct, t_u32, t_u32)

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
            OP_TYPE_POINTER, t_ptr_ssbo_buf_p, STORAGE_CLASS_STORAGE_BUFFER, t_buf_p
        )
        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_ssbo_buf_dy, STORAGE_CLASS_STORAGE_BUFFER, t_buf_dy
        )
        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_ssbo_buf_dx, STORAGE_CLASS_STORAGE_BUFFER, t_buf_dx
        )
        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_ssbo_i32, STORAGE_CLASS_STORAGE_BUFFER, t_i32
        )
        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_fn_u32, STORAGE_CLASS_FUNCTION, t_u32
        )

        for const_val, const_id in u32_consts.items():
            types_consts_globals += _inst(OP_CONSTANT, t_u32, const_id, const_val)

        types_consts_globals += _inst(
            OP_VARIABLE, t_ptr_in_u32_vec3, v_gl_invoc_id, STORAGE_CLASS_INPUT
        )
        types_consts_globals += _inst(
            OP_VARIABLE, t_ptr_push_dims, v_push_dims, STORAGE_CLASS_PUSH_CONSTANT
        )
        types_consts_globals += _inst(
            OP_VARIABLE, t_ptr_ssbo_buf_p, v_ssbo_p, STORAGE_CLASS_STORAGE_BUFFER
        )
        types_consts_globals += _inst(
            OP_VARIABLE, t_ptr_ssbo_buf_dy, v_ssbo_dy, STORAGE_CLASS_STORAGE_BUFFER
        )
        types_consts_globals += _inst(
            OP_VARIABLE, t_ptr_ssbo_buf_dx, v_ssbo_dx, STORAGE_CLASS_STORAGE_BUFFER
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
        header = [SPIRV_MAGIC, SPIRV_VERSION_1_3, 0, next_id, 0]
        return np.asarray(header + body, dtype=np.uint32)


if __name__ == "__main__":
    words = SpirvQ16SoftmaxBwdEmitter(local_size_x=64).emit()
    print(f"Emitted {words.size} uint32 words ({words.nbytes} bytes)")
    with open("q16_softmax_bwd.spv", "wb") as f:
        f.write(words.astype("<u4").tobytes())

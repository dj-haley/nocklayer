from __future__ import annotations

import numpy as np

from emit_q16_silu_spv import (
    ADDR_LOGICAL,
    BUILT_IN_GLOBAL_INVOCATION_ID,
    CAP_SHADER,
    DECOR_ARRAY_STRIDE,
    DECOR_BINDING,
    DECOR_BLOCK,
    DECOR_BUILT_IN,
    DECOR_DESCRIPTOR_SET,
    DECOR_OFFSET,
    EXEC_GLCOMPUTE,
    EXEC_MODE_LOCAL_SIZE,
    GATE_FRAC_BITS,
    GATE_HALF,
    GATE_ONE,
    MEM_GLSL450,
    OP_ACCESS_CHAIN,
    OP_BITCAST,
    OP_BITWISE_AND,
    OP_BITWISE_OR,
    OP_BRANCH,
    OP_BRANCH_CONDITIONAL,
    OP_CAPABILITY,
    OP_COMPOSITE_EXTRACT,
    OP_CONSTANT,
    OP_CONSTANT_COMPOSITE,
    OP_DECORATE,
    OP_ENTRY_POINT,
    OP_EXECUTION_MODE,
    OP_FUNCTION,
    OP_FUNCTION_END,
    OP_I_ADD,
    OP_I_ADD_CARRY,
    OP_I_MUL,
    OP_I_SUB,
    OP_LABEL,
    OP_LOAD,
    OP_MEMBER_DECORATE,
    OP_MEMORY_MODEL,
    OP_RETURN,
    OP_SELECT,
    OP_SELECTION_MERGE,
    OP_SHIFT_LEFT_LOGICAL,
    OP_SHIFT_RIGHT_LOGICAL,
    OP_STORE,
    OP_S_LESS_THAN,
    OP_TYPE_ARRAY,
    OP_TYPE_BOOL,
    OP_TYPE_FUNCTION,
    OP_TYPE_INT,
    OP_TYPE_POINTER,
    OP_TYPE_RUNTIME_ARRAY,
    OP_TYPE_STRUCT,
    OP_TYPE_VECTOR,
    OP_TYPE_VOID,
    OP_U_LESS_THAN,
    OP_U_MUL_EXTENDED,
    OP_VARIABLE,
    Q_ONE,
    Q_SHIFT,
    SILU_CUTOFF_Q16,
    SILU_SIGMOID_LUT_Q24,
    SILU_SUB_BITS,
    SILU_SUB_HALF,
    SILU_SUB_MASK,
    SPIRV_MAGIC,
    SPIRV_VERSION_1_3,
    STORAGE_CLASS_FUNCTION,
    STORAGE_CLASS_INPUT,
    STORAGE_CLASS_PRIVATE,
    STORAGE_CLASS_PUSH_CONSTANT,
    STORAGE_CLASS_STORAGE_BUFFER,
    _encode_utf8_words,
    _inst,
)

OP_S_MUL_EXTENDED = 152
Q_HALF = 1 << (Q_SHIFT - 1)  # 0x8000


class SpirvQ16SiluBwdEmitter:
    """Emits pure-integer SPIR-V 1.3 for deterministic Q16.16 SiLU backward:

    Inputs:
      binding 0: x  (<i4 Q16.16 forward pre-activation)
      binding 1: dy (<i4 Q16.16 upstream gradient)
    Output:
      binding 2: dx (<i4 Q16.16) = dy * silu'(x)

    Contract per element i in [0, N):
      - If |x| >= SILU_CUTOFF_Q16 (16.0):
          dx = dy if x >= 0 else 0
      - Else:
          s_q24 = sigmoid_lut(x) in Q0.24 (exact same 513-entry LUT + linear interp as q16_silu.spv)
          one_minus_s = 2^24 - s_q24
          x1ms_q16 = sign(x) * round_half_up((|x| * one_minus_s) >> 24)
          term_q16 = Q_ONE + x1ms_q16
          deriv_q16 = sign(term_q16) * round_half_up((|term_q16| * s_q24) >> 24)
          dx = i32(((i64(dy) * i64(deriv_q16) + 0x8000) >> 16) & 0xFFFFFFFF)
    """

    def __init__(self, local_size_x: int = 64) -> None:
        if local_size_x <= 0:
            raise ValueError("Workgroup local_size_x must be positive")
        self.local_size_x = int(local_size_x)

    def emit(self) -> np.ndarray:
        lut_q24 = SILU_SIGMOID_LUT_Q24
        cutoff_q16 = SILU_CUTOFF_Q16
        sub_bits = SILU_SUB_BITS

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
        t_buf_x = alloc_id()
        t_buf_dy = alloc_id()
        t_buf_dx = alloc_id()
        t_dims_struct = alloc_id()

        t_ptr_in_u32_vec3 = alloc_id()
        t_ptr_push_dims = alloc_id()
        t_ptr_push_u32 = alloc_id()
        t_ptr_ssbo_buf_x = alloc_id()
        t_ptr_ssbo_buf_dy = alloc_id()
        t_ptr_ssbo_buf_dx = alloc_id()
        t_ptr_ssbo_i32 = alloc_id()
        t_ptr_fn_i32 = alloc_id()
        t_ptr_priv_u32 = alloc_id()

        u32_consts: dict[int, int] = {}

        def get_u32_const(val: int) -> int:
            v = int(val) & 0xFFFFFFFF
            if v not in u32_consts:
                u32_consts[v] = alloc_id()
            return u32_consts[v]

        c_u32_0 = get_u32_const(0)
        c_u32_1 = get_u32_const(1)
        c_u32_8 = get_u32_const(8)
        c_u32_16 = get_u32_const(Q_SHIFT)
        c_u32_24 = get_u32_const(GATE_FRAC_BITS)
        c_u32_q_one = get_u32_const(Q_ONE)
        c_u32_q_half = get_u32_const(Q_HALF)
        c_u32_gate_one = get_u32_const(GATE_ONE)
        c_u32_gate_half = get_u32_const(GATE_HALF)
        c_u32_cutoff = get_u32_const(cutoff_q16)
        c_u32_sub_bits = get_u32_const(sub_bits)
        c_u32_sub_mask = get_u32_const(SILU_SUB_MASK)
        c_u32_sub_half = get_u32_const(SILU_SUB_HALF)
        c_u32_lut_len = get_u32_const(len(lut_q24))
        lut_const_ids = [get_u32_const(v) for v in lut_q24]
        c_i32_0 = alloc_id()

        t_lut_arr = alloc_id()
        t_ptr_priv_lut = alloc_id()
        c_lut_composite = alloc_id()

        v_gl_invoc_id = alloc_id()
        v_push_dims = alloc_id()
        v_ssbo_x = alloc_id()
        v_ssbo_dy = alloc_id()
        v_ssbo_dx = alloc_id()
        v_lut = alloc_id()

        fn_main = alloc_id()
        b_entry = alloc_id()
        b_in_bounds = alloc_id()
        b_lut_branch = alloc_id()
        b_sat_branch = alloc_id()
        b_store = alloc_id()
        b_return = alloc_id()

        v_out_i32 = alloc_id()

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
        emit_op(OP_VARIABLE, t_ptr_fn_i32, v_out_i32, STORAGE_CLASS_FUNCTION)

        gid_vec = emit_res(OP_LOAD, t_u32_vec3, v_gl_invoc_id)
        idx = emit_res(OP_COMPOSITE_EXTRACT, t_u32, gid_vec, 0)
        ptr_n = emit_res(OP_ACCESS_CHAIN, t_ptr_push_u32, v_push_dims, c_u32_0)
        n_len = emit_res(OP_LOAD, t_u32, ptr_n)

        in_bounds = emit_res(OP_U_LESS_THAN, t_bool, idx, n_len)
        emit_op(OP_SELECTION_MERGE, b_return, 0)
        emit_op(OP_BRANCH_CONDITIONAL, in_bounds, b_in_bounds, b_return)

        emit_op(OP_LABEL, b_in_bounds)
        ptr_x = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_x, c_u32_0, idx)
        x_val = emit_res(OP_LOAD, t_i32, ptr_x)
        ptr_dy = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_dy, c_u32_0, idx)
        dy_val = emit_res(OP_LOAD, t_i32, ptr_dy)

        x_u32 = emit_res(OP_BITCAST, t_u32, x_val)
        is_neg = emit_res(OP_S_LESS_THAN, t_bool, x_val, c_i32_0)
        neg_x_u32 = emit_res(OP_I_SUB, t_u32, c_u32_0, x_u32)
        abs_x = emit_res(OP_SELECT, t_u32, is_neg, neg_x_u32, x_u32)

        in_lut_range = emit_res(OP_U_LESS_THAN, t_bool, abs_x, c_u32_cutoff)
        emit_op(OP_SELECTION_MERGE, b_store, 0)
        emit_op(OP_BRANCH_CONDITIONAL, in_lut_range, b_lut_branch, b_sat_branch)

        # Branch 1: |x| < 16.0 -> LUT sigmoid + silu'(x) * dy
        emit_op(OP_LABEL, b_lut_branch)
        lut_idx = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, abs_x, c_u32_sub_bits)
        lut_idx_next = emit_res(OP_I_ADD, t_u32, lut_idx, c_u32_1)
        sub_t = emit_res(OP_BITWISE_AND, t_u32, abs_x, c_u32_sub_mask)

        ptr_y0 = emit_res(OP_ACCESS_CHAIN, t_ptr_priv_u32, v_lut, lut_idx)
        y0 = emit_res(OP_LOAD, t_u32, ptr_y0)
        ptr_y1 = emit_res(OP_ACCESS_CHAIN, t_ptr_priv_u32, v_lut, lut_idx_next)
        y1 = emit_res(OP_LOAD, t_u32, ptr_y1)

        y_diff = emit_res(OP_I_SUB, t_u32, y1, y0)
        diff_t = emit_res(OP_I_MUL, t_u32, y_diff, sub_t)
        diff_rnd = emit_res(OP_I_ADD, t_u32, diff_t, c_u32_sub_half)
        delta_y = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, diff_rnd, c_u32_sub_bits)
        s_pos = emit_res(OP_I_ADD, t_u32, y0, delta_y)
        s_neg = emit_res(OP_I_SUB, t_u32, c_u32_gate_one, s_pos)
        s_q24 = emit_res(OP_SELECT, t_u32, is_neg, s_neg, s_pos)
        one_minus_s = emit_res(OP_I_SUB, t_u32, c_u32_gate_one, s_q24)

        # x1ms_q16 = sign(x) * round_half_up((|x| * (1 - s)) >> 24)
        p1_pair = emit_res(OP_U_MUL_EXTENDED, t_u32_pair, abs_x, one_minus_s)
        p1_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, p1_pair, 0)
        p1_hi = emit_res(OP_COMPOSITE_EXTRACT, t_u32, p1_pair, 1)
        r1_pair = emit_res(OP_I_ADD_CARRY, t_u32_pair, p1_lo, c_u32_gate_half)
        r1_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, r1_pair, 0)
        r1_c = emit_res(OP_COMPOSITE_EXTRACT, t_u32, r1_pair, 1)
        r1_hi = emit_res(OP_I_ADD, t_u32, p1_hi, r1_c)
        m1_lo = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, r1_lo, c_u32_24)
        m1_hi = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, r1_hi, c_u32_8)
        mag_x1ms = emit_res(OP_BITWISE_OR, t_u32, m1_lo, m1_hi)
        neg_mag_x1ms = emit_res(OP_I_SUB, t_u32, c_u32_0, mag_x1ms)
        x1ms_u32 = emit_res(OP_SELECT, t_u32, is_neg, neg_mag_x1ms, mag_x1ms)

        # term_q16 = Q_ONE + x1ms_q16
        term_u32 = emit_res(OP_I_ADD, t_u32, c_u32_q_one, x1ms_u32)
        term_i32 = emit_res(OP_BITCAST, t_i32, term_u32)
        term_neg = emit_res(OP_S_LESS_THAN, t_bool, term_i32, c_i32_0)
        neg_term_u32 = emit_res(OP_I_SUB, t_u32, c_u32_0, term_u32)
        abs_term = emit_res(OP_SELECT, t_u32, term_neg, neg_term_u32, term_u32)

        # deriv_q16 = sign(term) * round_half_up((|term| * s_q24) >> 24)
        p2_pair = emit_res(OP_U_MUL_EXTENDED, t_u32_pair, abs_term, s_q24)
        p2_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, p2_pair, 0)
        p2_hi = emit_res(OP_COMPOSITE_EXTRACT, t_u32, p2_pair, 1)
        r2_pair = emit_res(OP_I_ADD_CARRY, t_u32_pair, p2_lo, c_u32_gate_half)
        r2_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, r2_pair, 0)
        r2_c = emit_res(OP_COMPOSITE_EXTRACT, t_u32, r2_pair, 1)
        r2_hi = emit_res(OP_I_ADD, t_u32, p2_hi, r2_c)
        m2_lo = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, r2_lo, c_u32_24)
        m2_hi = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, r2_hi, c_u32_8)
        mag_deriv = emit_res(OP_BITWISE_OR, t_u32, m2_lo, m2_hi)
        neg_mag_deriv = emit_res(OP_I_SUB, t_u32, c_u32_0, mag_deriv)
        deriv_u32 = emit_res(OP_SELECT, t_u32, term_neg, neg_mag_deriv, mag_deriv)
        deriv_i32 = emit_res(OP_BITCAST, t_i32, deriv_u32)

        # dx = i32(((i64(dy) * i64(deriv_q16) + 0x8000) >> 16) & 0xFFFFFFFF)
        mul_pair = emit_res(OP_S_MUL_EXTENDED, t_i32_pair, dy_val, deriv_i32)
        prod_lo_i = emit_res(OP_COMPOSITE_EXTRACT, t_i32, mul_pair, 0)
        prod_hi_i = emit_res(OP_COMPOSITE_EXTRACT, t_i32, mul_pair, 1)
        prod_lo = emit_res(OP_BITCAST, t_u32, prod_lo_i)
        prod_hi = emit_res(OP_BITCAST, t_u32, prod_hi_i)

        rnd_pair = emit_res(OP_I_ADD_CARRY, t_u32_pair, prod_lo, c_u32_q_half)
        rnd_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, rnd_pair, 0)
        rnd_c = emit_res(OP_COMPOSITE_EXTRACT, t_u32, rnd_pair, 1)
        rnd_hi = emit_res(OP_I_ADD, t_u32, prod_hi, rnd_c)

        sh_lo = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, rnd_lo, c_u32_16)
        sh_hi = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, rnd_hi, c_u32_16)
        dx_u32 = emit_res(OP_BITWISE_OR, t_u32, sh_lo, sh_hi)
        dx_i32 = emit_res(OP_BITCAST, t_i32, dx_u32)
        emit_op(OP_STORE, v_out_i32, dx_i32)
        emit_op(OP_BRANCH, b_store)

        # Branch 2: |x| >= 16.0 -> dx = dy if x >= 0 else 0
        emit_op(OP_LABEL, b_sat_branch)
        sat_i32 = emit_res(OP_SELECT, t_i32, is_neg, c_i32_0, dy_val)
        emit_op(OP_STORE, v_out_i32, sat_i32)
        emit_op(OP_BRANCH, b_store)

        emit_op(OP_LABEL, b_store)
        out_val = emit_res(OP_LOAD, t_i32, v_out_i32)
        ptr_dx = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_dx, c_u32_0, idx)
        emit_op(OP_STORE, ptr_dx, out_val)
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
        for buf_type in (t_buf_x, t_buf_dy, t_buf_dx):
            decors += _inst(OP_DECORATE, buf_type, DECOR_BLOCK)
            decors += _inst(OP_MEMBER_DECORATE, buf_type, 0, DECOR_OFFSET, 0)
        decors += _inst(OP_DECORATE, t_dims_struct, DECOR_BLOCK)
        decors += _inst(OP_MEMBER_DECORATE, t_dims_struct, 0, DECOR_OFFSET, 0)
        for binding_idx, var_id in enumerate((v_ssbo_x, v_ssbo_dy, v_ssbo_dx)):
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
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_buf_x, t_rt_arr_i32)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_buf_dy, t_rt_arr_i32)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_buf_dx, t_rt_arr_i32)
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
            OP_TYPE_POINTER, t_ptr_ssbo_buf_x, STORAGE_CLASS_STORAGE_BUFFER, t_buf_x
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
            OP_TYPE_POINTER, t_ptr_fn_i32, STORAGE_CLASS_FUNCTION, t_i32
        )
        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_priv_u32, STORAGE_CLASS_PRIVATE, t_u32
        )

        for const_val, const_id in u32_consts.items():
            types_consts_globals += _inst(OP_CONSTANT, t_u32, const_id, const_val)
        types_consts_globals += _inst(OP_CONSTANT, t_i32, c_i32_0, 0)

        types_consts_globals += _inst(OP_TYPE_ARRAY, t_lut_arr, t_u32, c_u32_lut_len)
        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_priv_lut, STORAGE_CLASS_PRIVATE, t_lut_arr
        )
        types_consts_globals += _inst(
            OP_CONSTANT_COMPOSITE, t_lut_arr, c_lut_composite, *lut_const_ids
        )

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
            OP_VARIABLE, t_ptr_ssbo_buf_dy, v_ssbo_dy, STORAGE_CLASS_STORAGE_BUFFER
        )
        types_consts_globals += _inst(
            OP_VARIABLE, t_ptr_ssbo_buf_dx, v_ssbo_dx, STORAGE_CLASS_STORAGE_BUFFER
        )
        types_consts_globals += _inst(
            OP_VARIABLE, t_ptr_priv_lut, v_lut, STORAGE_CLASS_PRIVATE, c_lut_composite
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
    words = SpirvQ16SiluBwdEmitter(local_size_x=64).emit()
    print(f"Emitted {words.size} uint32 words ({words.nbytes} bytes)")
    with open("q16_silu_bwd.spv", "wb") as f:
        f.write(words.astype("<u4").tobytes())

from __future__ import annotations

import numpy as np

from emit_q16_rmsnorm_spv import (
    ADDR_LOGICAL,
    BUILT_IN_GLOBAL_INVOCATION_ID,
    CAP_SHADER,
    DECOR_ARRAY_STRIDE,
    DECOR_BINDING,
    DECOR_BLOCK,
    DECOR_BUILT_IN,
    DECOR_DESCRIPTOR_SET,
    DECOR_OFFSET,
    DEFAULT_EPS_Q32,
    EXEC_GLCOMPUTE,
    EXEC_MODE_LOCAL_SIZE,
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
    OP_DECORATE,
    OP_ENTRY_POINT,
    OP_EXECUTION_MODE,
    OP_FUNCTION,
    OP_FUNCTION_END,
    OP_I_ADD,
    OP_I_ADD_CARRY,
    OP_I_EQUAL,
    OP_I_MUL,
    OP_I_SUB,
    OP_I_SUB_BORROW,
    OP_LABEL,
    OP_LOAD,
    OP_LOGICAL_AND,
    OP_LOGICAL_OR,
    OP_LOOP_MERGE,
    OP_MEMBER_DECORATE,
    OP_MEMORY_MODEL,
    OP_RETURN,
    OP_SELECT,
    OP_SELECTION_MERGE,
    OP_SHIFT_LEFT_LOGICAL,
    OP_SHIFT_RIGHT_LOGICAL,
    OP_STORE,
    OP_S_LESS_THAN,
    OP_S_MUL_EXTENDED,
    OP_TYPE_BOOL,
    OP_TYPE_FUNCTION,
    OP_TYPE_INT,
    OP_TYPE_POINTER,
    OP_TYPE_RUNTIME_ARRAY,
    OP_TYPE_STRUCT,
    OP_TYPE_VECTOR,
    OP_TYPE_VOID,
    OP_U_GREATER_THAN,
    OP_U_GREATER_THAN_EQUAL,
    OP_U_LESS_THAN,
    OP_U_MUL_EXTENDED,
    OP_VARIABLE,
    Q_ONE,
    Q_SHIFT,
    SPIRV_MAGIC,
    SPIRV_VERSION_1_3,
    STORAGE_CLASS_FUNCTION,
    STORAGE_CLASS_INPUT,
    STORAGE_CLASS_PUSH_CONSTANT,
    STORAGE_CLASS_STORAGE_BUFFER,
    _encode_utf8_words,
    _inst,
)

Q_HALF = 1 << (Q_SHIFT - 1)  # 0x8000


class SpirvQ16RmsNormBwdDxEmitter:
    """Emits pure-integer SPIR-V 1.3 for Pass 1 of deterministic Q16.16 RMSNorm backward.

    Bindings:
      0: x    (<i4, M*N)
      1: g    (<i4, N)    gamma
      2: dy   (<i4, M*N)
      3: dx   (<i4, M*N)  output gradient wrt x
      4: xhat (<i4, M*N)  output normalized x (x / rms) for Pass 2 dgamma reduction

    Push constants: [m, n, eps_q32]

    Algorithm per row r in [0, M):
      1-4. Exact same 96-bit sum_sq, rounded mean_sq + eps_q32, range reduction (s),
           and 32-bit binary restoring isqrt(ms_norm) -> r as emit_q16_rmsnorm_spv.py.
      5. For c in [0, N):
           xhat[r, c] = sign(x[r, c]) * round_half_up((|x[r, c]| * 2^(16 + s)) / r)
           u_c = i32(((i64(dy[r, c]) * i64(g[c]) + 0x8000) >> 16) & 0xFFFFFFFF)
           c_dot += i64(u_c) * i64(xhat[r, c])   (signed 64-bit Q32.32)
      6. mean_dot_q32 = round_half_up(|c_dot| / N) via div96_by_u32
         c_mean_q16 = sign(c_dot) * ((mean_dot_q32 + 0x8000) >> 16)
      7. For c in [0, N):
           u_c = i32(((i64(dy[r, c]) * i64(g[c]) + 0x8000) >> 16) & 0xFFFFFFFF)
           proj_c = i32(((i64(xhat[r, c]) * i64(c_mean_q16) + 0x8000) >> 16) & 0xFFFFFFFF)
           diff_c = i32((u_c - proj_c) & 0xFFFFFFFF)
           dx[r, c] = sign(diff_c) * round_half_up((|diff_c| * 2^(16 + s)) / r)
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
        t_buf_x = alloc_id()
        t_buf_g = alloc_id()
        t_buf_dy = alloc_id()
        t_buf_dx = alloc_id()
        t_buf_xhat = alloc_id()
        t_dims_struct = alloc_id()

        t_ptr_in_u32_vec3 = alloc_id()
        t_ptr_push_dims = alloc_id()
        t_ptr_push_u32 = alloc_id()
        t_ptr_ssbo_buf_x = alloc_id()
        t_ptr_ssbo_buf_g = alloc_id()
        t_ptr_ssbo_buf_dy = alloc_id()
        t_ptr_ssbo_buf_dx = alloc_id()
        t_ptr_ssbo_buf_xhat = alloc_id()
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
        c_u32_2 = get_u32_const(2)
        c_u32_16 = get_u32_const(Q_SHIFT)
        c_u32_30 = get_u32_const(30)
        c_u32_31 = get_u32_const(31)
        c_u32_32 = get_u32_const(32)
        c_u32_64 = get_u32_const(64)
        c_u32_q_one = get_u32_const(Q_ONE)
        c_u32_q_half = get_u32_const(Q_HALF)
        c_u32_top2_mask = get_u32_const(0xC0000000)
        c_i32_0 = alloc_id()

        v_gl_invoc_id = alloc_id()
        v_push_dims = alloc_id()
        v_ssbo_x = alloc_id()
        v_ssbo_g = alloc_id()
        v_ssbo_dy = alloc_id()
        v_ssbo_dx = alloc_id()
        v_ssbo_xhat = alloc_id()

        fn_main = alloc_id()
        b_entry = alloc_id()
        b_in_bounds = alloc_id()
        b_return = alloc_id()

        # Function-scope local variables
        v_c = alloc_id()
        v_s0 = alloc_id()
        v_s1 = alloc_id()
        v_s2 = alloc_id()

        v_div_n0 = alloc_id()
        v_div_n1 = alloc_id()
        v_rem_lo = alloc_id()
        v_rem_hi = alloc_id()
        v_q_lo = alloc_id()
        v_q_hi = alloc_id()
        v_iter = alloc_id()

        v_ms_lo = alloc_id()
        v_ms_hi = alloc_id()
        v_shift_s = alloc_id()
        v_sqrt_r = alloc_id()

        v_dot_lo = alloc_id()
        v_dot_hi = alloc_id()
        v_cmean_u32 = alloc_id()

        fn_body: list[int] = []

        def emit_op(opcode: int, *operands: int) -> None:
            nonlocal fn_body
            fn_body += _inst(opcode, *operands)

        def emit_res(opcode: int, res_type: int, *operands: int) -> int:
            rid = alloc_id()
            emit_op(opcode, res_type, rid, *operands)
            return rid

        def emit_q16_mul(a_i32: int, b_i32: int) -> int:
            """Returns i32(((i64(a) * i64(b) + 0x8000) >> 16) & 0xFFFFFFFF)."""
            mp = emit_res(OP_S_MUL_EXTENDED, t_i32_pair, a_i32, b_i32)
            lo_i = emit_res(OP_COMPOSITE_EXTRACT, t_i32, mp, 0)
            hi_i = emit_res(OP_COMPOSITE_EXTRACT, t_i32, mp, 1)
            lo = emit_res(OP_BITCAST, t_u32, lo_i)
            hi = emit_res(OP_BITCAST, t_u32, hi_i)
            rp = emit_res(OP_I_ADD_CARRY, t_u32_pair, lo, c_u32_q_half)
            r_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, rp, 0)
            r_c = emit_res(OP_COMPOSITE_EXTRACT, t_u32, rp, 1)
            r_hi = emit_res(OP_I_ADD, t_u32, hi, r_c)
            sh_lo = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, r_lo, c_u32_16)
            sh_hi = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, r_hi, c_u32_16)
            res_u32 = emit_res(OP_BITWISE_OR, t_u32, sh_lo, sh_hi)
            return emit_res(OP_BITCAST, t_i32, res_u32)

        def emit_div96_by_u32(denom: int) -> None:
            """Exact 64-iteration restoring division of (v_rem_lo=n2, v_div_n1, v_div_n0)
            by 32-bit `denom` (n2 < denom), half-up rounded into (v_q_hi, v_q_lo).
            """
            b_hdr = alloc_id()
            b_cond = alloc_id()
            b_body = alloc_id()
            b_sub = alloc_id()
            b_nosub = alloc_id()
            b_merge = alloc_id()
            b_latch = alloc_id()
            b_exit = alloc_id()
            b_round = alloc_id()
            b_after_round = alloc_id()

            emit_op(OP_STORE, v_rem_hi, c_u32_0)
            emit_op(OP_STORE, v_q_lo, c_u32_0)
            emit_op(OP_STORE, v_q_hi, c_u32_0)
            emit_op(OP_STORE, v_iter, c_u32_0)
            emit_op(OP_BRANCH, b_hdr)

            emit_op(OP_LABEL, b_hdr)
            emit_op(OP_LOOP_MERGE, b_exit, b_latch, 0)
            emit_op(OP_BRANCH, b_cond)

            emit_op(OP_LABEL, b_cond)
            it = emit_res(OP_LOAD, t_u32, v_iter)
            cmp_it = emit_res(OP_U_LESS_THAN, t_bool, it, c_u32_64)
            emit_op(OP_BRANCH_CONDITIONAL, cmp_it, b_body, b_exit)

            emit_op(OP_LABEL, b_body)
            n1 = emit_res(OP_LOAD, t_u32, v_div_n1)
            n0 = emit_res(OP_LOAD, t_u32, v_div_n0)
            top_bit = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, n1, c_u32_31)
            n1_sh = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, n1, c_u32_1)
            n0_msb = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, n0, c_u32_31)
            n1_next = emit_res(OP_BITWISE_OR, t_u32, n1_sh, n0_msb)
            n0_next = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, n0, c_u32_1)
            emit_op(OP_STORE, v_div_n1, n1_next)
            emit_op(OP_STORE, v_div_n0, n0_next)

            r_lo = emit_res(OP_LOAD, t_u32, v_rem_lo)
            r_hi = emit_res(OP_LOAD, t_u32, v_rem_hi)
            r_hi_sh = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, r_hi, c_u32_1)
            r_lo_msb = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, r_lo, c_u32_31)
            r2_hi = emit_res(OP_BITWISE_OR, t_u32, r_hi_sh, r_lo_msb)
            r_lo_sh = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, r_lo, c_u32_1)
            r2_lo = emit_res(OP_BITWISE_OR, t_u32, r_lo_sh, top_bit)

            rhi_pos = emit_res(OP_U_GREATER_THAN, t_bool, r2_hi, c_u32_0)
            rlo_ge = emit_res(OP_U_GREATER_THAN_EQUAL, t_bool, r2_lo, denom)
            rem_ge = emit_res(OP_LOGICAL_OR, t_bool, rhi_pos, rlo_ge)

            ql = emit_res(OP_LOAD, t_u32, v_q_lo)
            qh = emit_res(OP_LOAD, t_u32, v_q_hi)
            qh_sh = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, qh, c_u32_1)
            ql_msb = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, ql, c_u32_31)
            qh_next = emit_res(OP_BITWISE_OR, t_u32, qh_sh, ql_msb)
            ql_sh = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, ql, c_u32_1)

            emit_op(OP_SELECTION_MERGE, b_merge, 0)
            emit_op(OP_BRANCH_CONDITIONAL, rem_ge, b_sub, b_nosub)

            emit_op(OP_LABEL, b_sub)
            sub_pair = emit_res(OP_I_SUB_BORROW, t_u32_pair, r2_lo, denom)
            sub_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, sub_pair, 0)
            sub_borrow = emit_res(OP_COMPOSITE_EXTRACT, t_u32, sub_pair, 1)
            sub_hi = emit_res(OP_I_SUB, t_u32, r2_hi, sub_borrow)
            ql_one = emit_res(OP_BITWISE_OR, t_u32, ql_sh, c_u32_1)
            emit_op(OP_STORE, v_rem_lo, sub_lo)
            emit_op(OP_STORE, v_rem_hi, sub_hi)
            emit_op(OP_STORE, v_q_lo, ql_one)
            emit_op(OP_STORE, v_q_hi, qh_next)
            emit_op(OP_BRANCH, b_merge)

            emit_op(OP_LABEL, b_nosub)
            emit_op(OP_STORE, v_rem_lo, r2_lo)
            emit_op(OP_STORE, v_rem_hi, r2_hi)
            emit_op(OP_STORE, v_q_lo, ql_sh)
            emit_op(OP_STORE, v_q_hi, qh_next)
            emit_op(OP_BRANCH, b_merge)

            emit_op(OP_LABEL, b_merge)
            emit_op(OP_BRANCH, b_latch)

            emit_op(OP_LABEL, b_latch)
            it_next = emit_res(OP_I_ADD, t_u32, it, c_u32_1)
            emit_op(OP_STORE, v_iter, it_next)
            emit_op(OP_BRANCH, b_hdr)

            emit_op(OP_LABEL, b_exit)
            rf_lo = emit_res(OP_LOAD, t_u32, v_rem_lo)
            rf_hi = emit_res(OP_LOAD, t_u32, v_rem_hi)
            rf_hi_sh = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, rf_hi, c_u32_1)
            rf_lo_msb = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, rf_lo, c_u32_31)
            rf2_hi = emit_res(OP_BITWISE_OR, t_u32, rf_hi_sh, rf_lo_msb)
            rf2_lo = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, rf_lo, c_u32_1)

            rf_pos = emit_res(OP_U_GREATER_THAN, t_bool, rf2_hi, c_u32_0)
            rf_ge = emit_res(OP_U_GREATER_THAN_EQUAL, t_bool, rf2_lo, denom)
            need_rnd = emit_res(OP_LOGICAL_OR, t_bool, rf_pos, rf_ge)

            emit_op(OP_SELECTION_MERGE, b_after_round, 0)
            emit_op(OP_BRANCH_CONDITIONAL, need_rnd, b_round, b_after_round)

            emit_op(OP_LABEL, b_round)
            qrl = emit_res(OP_LOAD, t_u32, v_q_lo)
            qrh = emit_res(OP_LOAD, t_u32, v_q_hi)
            inc_pair = emit_res(OP_I_ADD_CARRY, t_u32_pair, qrl, c_u32_1)
            inc_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, inc_pair, 0)
            inc_c = emit_res(OP_COMPOSITE_EXTRACT, t_u32, inc_pair, 1)
            inc_hi = emit_res(OP_I_ADD, t_u32, qrh, inc_c)
            emit_op(OP_STORE, v_q_lo, inc_lo)
            emit_op(OP_STORE, v_q_hi, inc_hi)
            emit_op(OP_BRANCH, b_after_round)

            emit_op(OP_LABEL, b_after_round)

        def emit_div_by_rms(
            val_i32: int, r_final: int, shift_s_final: int, inv_s: int, s_is_nz: int
        ) -> int:
            """Returns i32(sign(val) * round_half_up((|val| * 2^(16 + s)) / r))."""
            val_u32 = emit_res(OP_BITCAST, t_u32, val_i32)
            is_neg = emit_res(OP_S_LESS_THAN, t_bool, val_i32, c_i32_0)
            neg_val = emit_res(OP_I_SUB, t_u32, c_u32_0, val_u32)
            abs_val = emit_res(OP_SELECT, t_u32, is_neg, neg_val, val_u32)

            mag_pair = emit_res(OP_U_MUL_EXTENDED, t_u32_pair, abs_val, c_u32_q_one)
            mag_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, mag_pair, 0)
            mag_hi = emit_res(OP_COMPOSITE_EXTRACT, t_u32, mag_pair, 1)

            b_sh_nz = alloc_id()
            b_sh_merge = alloc_id()
            emit_op(OP_STORE, v_rem_lo, c_u32_0)
            emit_op(OP_STORE, v_div_n1, mag_hi)
            emit_op(OP_STORE, v_div_n0, mag_lo)
            emit_op(OP_SELECTION_MERGE, b_sh_merge, 0)
            emit_op(OP_BRANCH_CONDITIONAL, s_is_nz, b_sh_nz, b_sh_merge)

            emit_op(OP_LABEL, b_sh_nz)
            en2 = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, mag_hi, inv_s)
            en1_a = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, mag_hi, shift_s_final)
            en1_b = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, mag_lo, inv_s)
            en1 = emit_res(OP_BITWISE_OR, t_u32, en1_a, en1_b)
            en0 = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, mag_lo, shift_s_final)
            emit_op(OP_STORE, v_rem_lo, en2)
            emit_op(OP_STORE, v_div_n1, en1)
            emit_op(OP_STORE, v_div_n0, en0)
            emit_op(OP_BRANCH, b_sh_merge)

            emit_op(OP_LABEL, b_sh_merge)
            emit_div96_by_u32(r_final)

            eq_lo = emit_res(OP_LOAD, t_u32, v_q_lo)
            neg_eq = emit_res(OP_I_SUB, t_u32, c_u32_0, eq_lo)
            out_u32 = emit_res(OP_SELECT, t_u32, is_neg, neg_eq, eq_lo)
            return emit_res(OP_BITCAST, t_i32, out_u32)

        # --- Function body ---
        emit_op(OP_FUNCTION, t_void, fn_main, 0, t_fn_void)
        emit_op(OP_LABEL, b_entry)
        for v_id in (
            v_c,
            v_s0,
            v_s1,
            v_s2,
            v_div_n0,
            v_div_n1,
            v_rem_lo,
            v_rem_hi,
            v_q_lo,
            v_q_hi,
            v_iter,
            v_ms_lo,
            v_ms_hi,
            v_shift_s,
            v_sqrt_r,
            v_dot_lo,
            v_dot_hi,
            v_cmean_u32,
        ):
            emit_op(OP_VARIABLE, t_ptr_fn_u32, v_id, STORAGE_CLASS_FUNCTION)

        gid_vec = emit_res(OP_LOAD, t_u32_vec3, v_gl_invoc_id)
        row = emit_res(OP_COMPOSITE_EXTRACT, t_u32, gid_vec, 0)

        ptr_m = emit_res(OP_ACCESS_CHAIN, t_ptr_push_u32, v_push_dims, c_u32_0)
        m_dim = emit_res(OP_LOAD, t_u32, ptr_m)
        ptr_n = emit_res(OP_ACCESS_CHAIN, t_ptr_push_u32, v_push_dims, c_u32_1)
        n_dim = emit_res(OP_LOAD, t_u32, ptr_n)
        ptr_eps = emit_res(OP_ACCESS_CHAIN, t_ptr_push_u32, v_push_dims, c_u32_2)
        eps_raw = emit_res(OP_LOAD, t_u32, ptr_eps)
        eps_is_zero = emit_res(OP_I_EQUAL, t_bool, eps_raw, c_u32_0)
        eps_q32 = emit_res(OP_SELECT, t_u32, eps_is_zero, c_u32_1, eps_raw)

        cmp_row = emit_res(OP_U_LESS_THAN, t_bool, row, m_dim)
        cmp_n_pos = emit_res(OP_U_GREATER_THAN, t_bool, n_dim, c_u32_0)
        in_bounds = emit_res(OP_LOGICAL_AND, t_bool, cmp_row, cmp_n_pos)
        emit_op(OP_SELECTION_MERGE, b_return, 0)
        emit_op(OP_BRANCH_CONDITIONAL, in_bounds, b_in_bounds, b_return)

        # --- Step 1: 96-bit sum_sq ---
        emit_op(OP_LABEL, b_in_bounds)
        row_base = emit_res(OP_I_MUL, t_u32, row, n_dim)
        emit_op(OP_STORE, v_s0, c_u32_0)
        emit_op(OP_STORE, v_s1, c_u32_0)
        emit_op(OP_STORE, v_s2, c_u32_0)
        emit_op(OP_STORE, v_c, c_u32_0)

        b_sum_hdr = alloc_id()
        b_sum_cond = alloc_id()
        b_sum_body = alloc_id()
        b_sum_latch = alloc_id()
        b_sum_exit = alloc_id()
        emit_op(OP_BRANCH, b_sum_hdr)

        emit_op(OP_LABEL, b_sum_hdr)
        emit_op(OP_LOOP_MERGE, b_sum_exit, b_sum_latch, 0)
        emit_op(OP_BRANCH, b_sum_cond)

        emit_op(OP_LABEL, b_sum_cond)
        c_sum = emit_res(OP_LOAD, t_u32, v_c)
        cmp_c_sum = emit_res(OP_U_LESS_THAN, t_bool, c_sum, n_dim)
        emit_op(OP_BRANCH_CONDITIONAL, cmp_c_sum, b_sum_body, b_sum_exit)

        emit_op(OP_LABEL, b_sum_body)
        idx_sum = emit_res(OP_I_ADD, t_u32, row_base, c_sum)
        ptr_xs = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_x, c_u32_0, idx_sum)
        xs = emit_res(OP_LOAD, t_i32, ptr_xs)
        sq_pair = emit_res(OP_S_MUL_EXTENDED, t_i32_pair, xs, xs)
        sq_lo_i = emit_res(OP_COMPOSITE_EXTRACT, t_i32, sq_pair, 0)
        sq_hi_i = emit_res(OP_COMPOSITE_EXTRACT, t_i32, sq_pair, 1)
        sq_lo = emit_res(OP_BITCAST, t_u32, sq_lo_i)
        sq_hi = emit_res(OP_BITCAST, t_u32, sq_hi_i)

        cur_s0 = emit_res(OP_LOAD, t_u32, v_s0)
        cur_s1 = emit_res(OP_LOAD, t_u32, v_s1)
        cur_s2 = emit_res(OP_LOAD, t_u32, v_s2)

        a0 = emit_res(OP_I_ADD_CARRY, t_u32_pair, cur_s0, sq_lo)
        next_s0 = emit_res(OP_COMPOSITE_EXTRACT, t_u32, a0, 0)
        carry0 = emit_res(OP_COMPOSITE_EXTRACT, t_u32, a0, 1)

        a1 = emit_res(OP_I_ADD_CARRY, t_u32_pair, cur_s1, sq_hi)
        s1_tmp = emit_res(OP_COMPOSITE_EXTRACT, t_u32, a1, 0)
        carry1 = emit_res(OP_COMPOSITE_EXTRACT, t_u32, a1, 1)

        a2 = emit_res(OP_I_ADD_CARRY, t_u32_pair, s1_tmp, carry0)
        next_s1 = emit_res(OP_COMPOSITE_EXTRACT, t_u32, a2, 0)
        carry2 = emit_res(OP_COMPOSITE_EXTRACT, t_u32, a2, 1)

        s2_tmp = emit_res(OP_I_ADD, t_u32, cur_s2, carry1)
        next_s2 = emit_res(OP_I_ADD, t_u32, s2_tmp, carry2)

        emit_op(OP_STORE, v_s0, next_s0)
        emit_op(OP_STORE, v_s1, next_s1)
        emit_op(OP_STORE, v_s2, next_s2)
        emit_op(OP_BRANCH, b_sum_latch)

        emit_op(OP_LABEL, b_sum_latch)
        c_sum_next = emit_res(OP_I_ADD, t_u32, c_sum, c_u32_1)
        emit_op(OP_STORE, v_c, c_sum_next)
        emit_op(OP_BRANCH, b_sum_hdr)

        # --- Step 2: mean_sq = round_half_up(sum_sq / N) + eps_q32 ---
        emit_op(OP_LABEL, b_sum_exit)
        s0_f = emit_res(OP_LOAD, t_u32, v_s0)
        s1_f = emit_res(OP_LOAD, t_u32, v_s1)
        s2_f = emit_res(OP_LOAD, t_u32, v_s2)
        emit_op(OP_STORE, v_rem_lo, s2_f)
        emit_op(OP_STORE, v_div_n1, s1_f)
        emit_op(OP_STORE, v_div_n0, s0_f)
        emit_div96_by_u32(n_dim)

        mean_lo = emit_res(OP_LOAD, t_u32, v_q_lo)
        mean_hi = emit_res(OP_LOAD, t_u32, v_q_hi)
        eps_pair = emit_res(OP_I_ADD_CARRY, t_u32_pair, mean_lo, eps_q32)
        ms_lo0 = emit_res(OP_COMPOSITE_EXTRACT, t_u32, eps_pair, 0)
        eps_c = emit_res(OP_COMPOSITE_EXTRACT, t_u32, eps_pair, 1)
        ms_hi0 = emit_res(OP_I_ADD, t_u32, mean_hi, eps_c)
        emit_op(OP_STORE, v_ms_lo, ms_lo0)
        emit_op(OP_STORE, v_ms_hi, ms_hi0)
        emit_op(OP_STORE, v_shift_s, c_u32_0)

        # --- Step 3: Normalize ms_eps << (2*s) into [2^62, 2^64) ---
        b_norm_hdr = alloc_id()
        b_norm_cond = alloc_id()
        b_norm_body = alloc_id()
        b_norm_latch = alloc_id()
        b_norm_exit = alloc_id()
        emit_op(OP_BRANCH, b_norm_hdr)

        emit_op(OP_LABEL, b_norm_hdr)
        emit_op(OP_LOOP_MERGE, b_norm_exit, b_norm_latch, 0)
        emit_op(OP_BRANCH, b_norm_cond)

        emit_op(OP_LABEL, b_norm_cond)
        nh_cur = emit_res(OP_LOAD, t_u32, v_ms_hi)
        top2_bits = emit_res(OP_BITWISE_AND, t_u32, nh_cur, c_u32_top2_mask)
        need_norm = emit_res(OP_I_EQUAL, t_bool, top2_bits, c_u32_0)
        emit_op(OP_BRANCH_CONDITIONAL, need_norm, b_norm_body, b_norm_exit)

        emit_op(OP_LABEL, b_norm_body)
        nl_cur = emit_res(OP_LOAD, t_u32, v_ms_lo)
        nh_sh2 = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, nh_cur, c_u32_2)
        nl_top2 = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, nl_cur, c_u32_30)
        nh_next = emit_res(OP_BITWISE_OR, t_u32, nh_sh2, nl_top2)
        nl_next = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, nl_cur, c_u32_2)
        emit_op(OP_STORE, v_ms_hi, nh_next)
        emit_op(OP_STORE, v_ms_lo, nl_next)
        emit_op(OP_BRANCH, b_norm_latch)

        emit_op(OP_LABEL, b_norm_latch)
        s_cur = emit_res(OP_LOAD, t_u32, v_shift_s)
        s_next = emit_res(OP_I_ADD, t_u32, s_cur, c_u32_1)
        emit_op(OP_STORE, v_shift_s, s_next)
        emit_op(OP_BRANCH, b_norm_hdr)

        # --- Step 4: Exact 32-iteration restoring binary isqrt(ms_norm) ---
        emit_op(OP_LABEL, b_norm_exit)
        shift_s_final = emit_res(OP_LOAD, t_u32, v_shift_s)
        emit_op(OP_STORE, v_rem_lo, c_u32_0)
        emit_op(OP_STORE, v_rem_hi, c_u32_0)
        emit_op(OP_STORE, v_sqrt_r, c_u32_0)
        emit_op(OP_STORE, v_iter, c_u32_0)

        b_sqrt_hdr = alloc_id()
        b_sqrt_cond = alloc_id()
        b_sqrt_body = alloc_id()
        b_sqrt_sub = alloc_id()
        b_sqrt_nosub = alloc_id()
        b_sqrt_merge = alloc_id()
        b_sqrt_latch = alloc_id()
        b_sqrt_exit = alloc_id()
        emit_op(OP_BRANCH, b_sqrt_hdr)

        emit_op(OP_LABEL, b_sqrt_hdr)
        emit_op(OP_LOOP_MERGE, b_sqrt_exit, b_sqrt_latch, 0)
        emit_op(OP_BRANCH, b_sqrt_cond)

        emit_op(OP_LABEL, b_sqrt_cond)
        sit = emit_res(OP_LOAD, t_u32, v_iter)
        cmp_sit = emit_res(OP_U_LESS_THAN, t_bool, sit, c_u32_32)
        emit_op(OP_BRANCH_CONDITIONAL, cmp_sit, b_sqrt_body, b_sqrt_exit)

        emit_op(OP_LABEL, b_sqrt_body)
        cur_nh = emit_res(OP_LOAD, t_u32, v_ms_hi)
        cur_nl = emit_res(OP_LOAD, t_u32, v_ms_lo)
        in_top2 = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, cur_nh, c_u32_30)
        cnh_sh = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, cur_nh, c_u32_2)
        cnl_top2 = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, cur_nl, c_u32_30)
        cnh_next = emit_res(OP_BITWISE_OR, t_u32, cnh_sh, cnl_top2)
        cnl_next = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, cur_nl, c_u32_2)
        emit_op(OP_STORE, v_ms_hi, cnh_next)
        emit_op(OP_STORE, v_ms_lo, cnl_next)

        sr_lo = emit_res(OP_LOAD, t_u32, v_rem_lo)
        sr_hi = emit_res(OP_LOAD, t_u32, v_rem_hi)
        sr_hi_sh = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, sr_hi, c_u32_2)
        sr_lo_top2 = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, sr_lo, c_u32_30)
        sr2_hi = emit_res(OP_BITWISE_OR, t_u32, sr_hi_sh, sr_lo_top2)
        sr_lo_sh = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, sr_lo, c_u32_2)
        sr2_lo = emit_res(OP_BITWISE_OR, t_u32, sr_lo_sh, in_top2)

        r_cur = emit_res(OP_LOAD, t_u32, v_sqrt_r)
        t_hi = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, r_cur, c_u32_30)
        r_sh2 = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, r_cur, c_u32_2)
        t_lo = emit_res(OP_BITWISE_OR, t_u32, r_sh2, c_u32_1)

        s_hi_gt = emit_res(OP_U_GREATER_THAN, t_bool, sr2_hi, t_hi)
        s_hi_eq = emit_res(OP_I_EQUAL, t_bool, sr2_hi, t_hi)
        s_lo_ge = emit_res(OP_U_GREATER_THAN_EQUAL, t_bool, sr2_lo, t_lo)
        s_eq_ge = emit_res(OP_LOGICAL_AND, t_bool, s_hi_eq, s_lo_ge)
        s_ge = emit_res(OP_LOGICAL_OR, t_bool, s_hi_gt, s_eq_ge)
        r_sh1 = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, r_cur, c_u32_1)

        emit_op(OP_SELECTION_MERGE, b_sqrt_merge, 0)
        emit_op(OP_BRANCH_CONDITIONAL, s_ge, b_sqrt_sub, b_sqrt_nosub)

        emit_op(OP_LABEL, b_sqrt_sub)
        ssub = emit_res(OP_I_SUB_BORROW, t_u32_pair, sr2_lo, t_lo)
        ssub_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, ssub, 0)
        ssub_b = emit_res(OP_COMPOSITE_EXTRACT, t_u32, ssub, 1)
        ssub_hi0 = emit_res(OP_I_SUB, t_u32, sr2_hi, t_hi)
        ssub_hi = emit_res(OP_I_SUB, t_u32, ssub_hi0, ssub_b)
        r_one = emit_res(OP_BITWISE_OR, t_u32, r_sh1, c_u32_1)
        emit_op(OP_STORE, v_rem_lo, ssub_lo)
        emit_op(OP_STORE, v_rem_hi, ssub_hi)
        emit_op(OP_STORE, v_sqrt_r, r_one)
        emit_op(OP_BRANCH, b_sqrt_merge)

        emit_op(OP_LABEL, b_sqrt_nosub)
        emit_op(OP_STORE, v_rem_lo, sr2_lo)
        emit_op(OP_STORE, v_rem_hi, sr2_hi)
        emit_op(OP_STORE, v_sqrt_r, r_sh1)
        emit_op(OP_BRANCH, b_sqrt_merge)

        emit_op(OP_LABEL, b_sqrt_merge)
        emit_op(OP_BRANCH, b_sqrt_latch)

        emit_op(OP_LABEL, b_sqrt_latch)
        sit_next = emit_res(OP_I_ADD, t_u32, sit, c_u32_1)
        emit_op(OP_STORE, v_iter, sit_next)
        emit_op(OP_BRANCH, b_sqrt_hdr)

        # --- Step 5: Compute xhat[r, c] and accumulate c_dot = sum_c i64(u_c) * i64(xhat_c) ---
        emit_op(OP_LABEL, b_sqrt_exit)
        r_final = emit_res(OP_LOAD, t_u32, v_sqrt_r)
        s_is_nz = emit_res(OP_U_GREATER_THAN, t_bool, shift_s_final, c_u32_0)
        inv_s = emit_res(OP_I_SUB, t_u32, c_u32_32, shift_s_final)

        emit_op(OP_STORE, v_dot_lo, c_u32_0)
        emit_op(OP_STORE, v_dot_hi, c_u32_0)
        emit_op(OP_STORE, v_c, c_u32_0)

        b_xh_hdr = alloc_id()
        b_xh_cond = alloc_id()
        b_xh_body = alloc_id()
        b_xh_latch = alloc_id()
        b_xh_exit = alloc_id()
        emit_op(OP_BRANCH, b_xh_hdr)

        emit_op(OP_LABEL, b_xh_hdr)
        emit_op(OP_LOOP_MERGE, b_xh_exit, b_xh_latch, 0)
        emit_op(OP_BRANCH, b_xh_cond)

        emit_op(OP_LABEL, b_xh_cond)
        c_xh = emit_res(OP_LOAD, t_u32, v_c)
        cmp_c_xh = emit_res(OP_U_LESS_THAN, t_bool, c_xh, n_dim)
        emit_op(OP_BRANCH_CONDITIONAL, cmp_c_xh, b_xh_body, b_xh_exit)

        emit_op(OP_LABEL, b_xh_body)
        idx_xh = emit_res(OP_I_ADD, t_u32, row_base, c_xh)
        ptr_xx = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_x, c_u32_0, idx_xh)
        x_val = emit_res(OP_LOAD, t_i32, ptr_xx)
        xhat_i32 = emit_div_by_rms(x_val, r_final, shift_s_final, inv_s, s_is_nz)
        ptr_xh_out = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_xhat, c_u32_0, idx_xh)
        emit_op(OP_STORE, ptr_xh_out, xhat_i32)

        ptr_dy1 = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_dy, c_u32_0, idx_xh)
        dy1_val = emit_res(OP_LOAD, t_i32, ptr_dy1)
        ptr_g1 = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_g, c_u32_0, c_xh)
        g1_val = emit_res(OP_LOAD, t_i32, ptr_g1)
        u1_i32 = emit_q16_mul(dy1_val, g1_val)

        dp = emit_res(OP_S_MUL_EXTENDED, t_i32_pair, u1_i32, xhat_i32)
        dp_lo = emit_res(OP_BITCAST, t_u32, emit_res(OP_COMPOSITE_EXTRACT, t_i32, dp, 0))
        dp_hi = emit_res(OP_BITCAST, t_u32, emit_res(OP_COMPOSITE_EXTRACT, t_i32, dp, 1))

        cur_dlo = emit_res(OP_LOAD, t_u32, v_dot_lo)
        cur_dhi = emit_res(OP_LOAD, t_u32, v_dot_hi)
        da = emit_res(OP_I_ADD_CARRY, t_u32_pair, cur_dlo, dp_lo)
        nxt_dlo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, da, 0)
        dc = emit_res(OP_COMPOSITE_EXTRACT, t_u32, da, 1)
        dhi_tmp = emit_res(OP_I_ADD, t_u32, cur_dhi, dp_hi)
        nxt_dhi = emit_res(OP_I_ADD, t_u32, dhi_tmp, dc)
        emit_op(OP_STORE, v_dot_lo, nxt_dlo)
        emit_op(OP_STORE, v_dot_hi, nxt_dhi)
        emit_op(OP_BRANCH, b_xh_latch)

        emit_op(OP_LABEL, b_xh_latch)
        c_xh_next = emit_res(OP_I_ADD, t_u32, c_xh, c_u32_1)
        emit_op(OP_STORE, v_c, c_xh_next)
        emit_op(OP_BRANCH, b_xh_hdr)

        # --- Step 6: c_mean_q16 = sign(c_dot) * ((round_half_up(|c_dot| / N) + 0x8000) >> 16) ---
        emit_op(OP_LABEL, b_xh_exit)
        dlo_f = emit_res(OP_LOAD, t_u32, v_dot_lo)
        dhi_f = emit_res(OP_LOAD, t_u32, v_dot_hi)
        dhi_i32 = emit_res(OP_BITCAST, t_i32, dhi_f)
        dot_neg = emit_res(OP_S_LESS_THAN, t_bool, dhi_i32, c_i32_0)

        # Two's complement 64-bit negate: (0, 0) - (dhi_f, dlo_f)
        neg_lo_pair = emit_res(OP_I_SUB_BORROW, t_u32_pair, c_u32_0, dlo_f)
        neg_dlo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, neg_lo_pair, 0)
        neg_b = emit_res(OP_COMPOSITE_EXTRACT, t_u32, neg_lo_pair, 1)
        neg_dhi0 = emit_res(OP_I_SUB, t_u32, c_u32_0, dhi_f)
        neg_dhi = emit_res(OP_I_SUB, t_u32, neg_dhi0, neg_b)

        abs_dlo = emit_res(OP_SELECT, t_u32, dot_neg, neg_dlo, dlo_f)
        abs_dhi = emit_res(OP_SELECT, t_u32, dot_neg, neg_dhi, dhi_f)

        emit_op(OP_STORE, v_rem_lo, c_u32_0)
        emit_op(OP_STORE, v_div_n1, abs_dhi)
        emit_op(OP_STORE, v_div_n0, abs_dlo)
        emit_div96_by_u32(n_dim)

        mq_lo = emit_res(OP_LOAD, t_u32, v_q_lo)
        mq_hi = emit_res(OP_LOAD, t_u32, v_q_hi)
        mr_pair = emit_res(OP_I_ADD_CARRY, t_u32_pair, mq_lo, c_u32_q_half)
        mr_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, mr_pair, 0)
        mr_c = emit_res(OP_COMPOSITE_EXTRACT, t_u32, mr_pair, 1)
        mr_hi = emit_res(OP_I_ADD, t_u32, mq_hi, mr_c)
        cm_lo = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, mr_lo, c_u32_16)
        cm_hi = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, mr_hi, c_u32_16)
        cm_mag = emit_res(OP_BITWISE_OR, t_u32, cm_lo, cm_hi)
        cm_neg = emit_res(OP_I_SUB, t_u32, c_u32_0, cm_mag)
        cmean_u32 = emit_res(OP_SELECT, t_u32, dot_neg, cm_neg, cm_mag)
        emit_op(OP_STORE, v_cmean_u32, cmean_u32)

        # --- Step 7: dx[r, c] = (u_c - xhat[r, c] * c_mean_q16) / rms ---
        cmean_i32 = emit_res(OP_BITCAST, t_i32, emit_res(OP_LOAD, t_u32, v_cmean_u32))
        emit_op(OP_STORE, v_c, c_u32_0)

        b_dx_hdr = alloc_id()
        b_dx_cond = alloc_id()
        b_dx_body = alloc_id()
        b_dx_latch = alloc_id()
        b_dx_exit = alloc_id()
        emit_op(OP_BRANCH, b_dx_hdr)

        emit_op(OP_LABEL, b_dx_hdr)
        emit_op(OP_LOOP_MERGE, b_dx_exit, b_dx_latch, 0)
        emit_op(OP_BRANCH, b_dx_cond)

        emit_op(OP_LABEL, b_dx_cond)
        c_dx = emit_res(OP_LOAD, t_u32, v_c)
        cmp_c_dx = emit_res(OP_U_LESS_THAN, t_bool, c_dx, n_dim)
        emit_op(OP_BRANCH_CONDITIONAL, cmp_c_dx, b_dx_body, b_dx_exit)

        emit_op(OP_LABEL, b_dx_body)
        idx_dx = emit_res(OP_I_ADD, t_u32, row_base, c_dx)
        ptr_dy2 = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_dy, c_u32_0, idx_dx)
        dy2_val = emit_res(OP_LOAD, t_i32, ptr_dy2)
        ptr_g2 = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_g, c_u32_0, c_dx)
        g2_val = emit_res(OP_LOAD, t_i32, ptr_g2)
        u2_i32 = emit_q16_mul(dy2_val, g2_val)

        ptr_xh2 = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_xhat, c_u32_0, idx_dx)
        xh2_val = emit_res(OP_LOAD, t_i32, ptr_xh2)
        proj_i32 = emit_q16_mul(xh2_val, cmean_i32)
        diff_i32 = emit_res(OP_I_SUB, t_i32, u2_i32, proj_i32)
        dx_i32 = emit_div_by_rms(diff_i32, r_final, shift_s_final, inv_s, s_is_nz)

        ptr_dx_out = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_dx, c_u32_0, idx_dx)
        emit_op(OP_STORE, ptr_dx_out, dx_i32)
        emit_op(OP_BRANCH, b_dx_latch)

        emit_op(OP_LABEL, b_dx_latch)
        c_dx_next = emit_res(OP_I_ADD, t_u32, c_dx, c_u32_1)
        emit_op(OP_STORE, v_c, c_dx_next)
        emit_op(OP_BRANCH, b_dx_hdr)

        emit_op(OP_LABEL, b_dx_exit)
        emit_op(OP_BRANCH, b_return)

        emit_op(OP_LABEL, b_return)
        emit_op(OP_RETURN)
        emit_op(OP_FUNCTION_END)

        # --- Assemble SPIR-V ---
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
        for buf_type in (t_buf_x, t_buf_g, t_buf_dy, t_buf_dx, t_buf_xhat):
            decors += _inst(OP_DECORATE, buf_type, DECOR_BLOCK)
            decors += _inst(OP_MEMBER_DECORATE, buf_type, 0, DECOR_OFFSET, 0)
        decors += _inst(OP_DECORATE, t_dims_struct, DECOR_BLOCK)
        decors += _inst(OP_MEMBER_DECORATE, t_dims_struct, 0, DECOR_OFFSET, 0)
        decors += _inst(OP_MEMBER_DECORATE, t_dims_struct, 1, DECOR_OFFSET, 4)
        decors += _inst(OP_MEMBER_DECORATE, t_dims_struct, 2, DECOR_OFFSET, 8)
        for binding_idx, var_id in enumerate(
            (v_ssbo_x, v_ssbo_g, v_ssbo_dy, v_ssbo_dx, v_ssbo_xhat)
        ):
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
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_buf_g, t_rt_arr_i32)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_buf_dy, t_rt_arr_i32)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_buf_dx, t_rt_arr_i32)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_buf_xhat, t_rt_arr_i32)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_dims_struct, t_u32, t_u32, t_u32)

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
            OP_TYPE_POINTER, t_ptr_ssbo_buf_g, STORAGE_CLASS_STORAGE_BUFFER, t_buf_g
        )
        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_ssbo_buf_dy, STORAGE_CLASS_STORAGE_BUFFER, t_buf_dy
        )
        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_ssbo_buf_dx, STORAGE_CLASS_STORAGE_BUFFER, t_buf_dx
        )
        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_ssbo_buf_xhat, STORAGE_CLASS_STORAGE_BUFFER, t_buf_xhat
        )
        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_ssbo_i32, STORAGE_CLASS_STORAGE_BUFFER, t_i32
        )
        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_fn_u32, STORAGE_CLASS_FUNCTION, t_u32
        )

        for const_val, const_id in u32_consts.items():
            types_consts_globals += _inst(OP_CONSTANT, t_u32, const_id, const_val)
        types_consts_globals += _inst(OP_CONSTANT, t_i32, c_i32_0, 0)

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
            OP_VARIABLE, t_ptr_ssbo_buf_g, v_ssbo_g, STORAGE_CLASS_STORAGE_BUFFER
        )
        types_consts_globals += _inst(
            OP_VARIABLE, t_ptr_ssbo_buf_dy, v_ssbo_dy, STORAGE_CLASS_STORAGE_BUFFER
        )
        types_consts_globals += _inst(
            OP_VARIABLE, t_ptr_ssbo_buf_dx, v_ssbo_dx, STORAGE_CLASS_STORAGE_BUFFER
        )
        types_consts_globals += _inst(
            OP_VARIABLE, t_ptr_ssbo_buf_xhat, v_ssbo_xhat, STORAGE_CLASS_STORAGE_BUFFER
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


class SpirvQ16RmsNormBwdDgammaEmitter:
    """Emits pure-integer SPIR-V 1.3 for Pass 2 of RMSNorm backward: dgamma reduction.

    Bindings:
      0: dy     (<i4, M*N)
      1: xhat   (<i4, M*N)
      2: dgamma (<i4, N)

    Push constants: [m, n]

    For each column c in [0, N):
      acc = sum_{r=0}^{M-1} i64(dy[r, c]) * i64(xhat[r, c])  (signed 64-bit Q32.32, fixed order)
      dgamma[c] = i32(((acc + 0x8000) >> 16) & 0xFFFFFFFF)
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
        t_buf_dy = alloc_id()
        t_buf_xhat = alloc_id()
        t_buf_dg = alloc_id()
        t_dims_struct = alloc_id()

        t_ptr_in_u32_vec3 = alloc_id()
        t_ptr_push_dims = alloc_id()
        t_ptr_push_u32 = alloc_id()
        t_ptr_ssbo_buf_dy = alloc_id()
        t_ptr_ssbo_buf_xhat = alloc_id()
        t_ptr_ssbo_buf_dg = alloc_id()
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
        v_ssbo_dy = alloc_id()
        v_ssbo_xhat = alloc_id()
        v_ssbo_dg = alloc_id()

        fn_main = alloc_id()
        b_entry = alloc_id()
        b_in_bounds = alloc_id()
        b_hdr = alloc_id()
        b_cond = alloc_id()
        b_body = alloc_id()
        b_latch = alloc_id()
        b_exit = alloc_id()
        b_return = alloc_id()

        v_r = alloc_id()
        v_idx = alloc_id()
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
        for v_id in (v_r, v_idx, v_acc_lo, v_acc_hi):
            emit_op(OP_VARIABLE, t_ptr_fn_u32, v_id, STORAGE_CLASS_FUNCTION)

        gid_vec = emit_res(OP_LOAD, t_u32_vec3, v_gl_invoc_id)
        col = emit_res(OP_COMPOSITE_EXTRACT, t_u32, gid_vec, 0)

        ptr_m = emit_res(OP_ACCESS_CHAIN, t_ptr_push_u32, v_push_dims, c_u32_0)
        m_dim = emit_res(OP_LOAD, t_u32, ptr_m)
        ptr_n = emit_res(OP_ACCESS_CHAIN, t_ptr_push_u32, v_push_dims, c_u32_1)
        n_dim = emit_res(OP_LOAD, t_u32, ptr_n)

        in_bounds = emit_res(OP_U_LESS_THAN, t_bool, col, n_dim)
        emit_op(OP_SELECTION_MERGE, b_return, 0)
        emit_op(OP_BRANCH_CONDITIONAL, in_bounds, b_in_bounds, b_return)

        emit_op(OP_LABEL, b_in_bounds)
        emit_op(OP_STORE, v_acc_lo, c_u32_0)
        emit_op(OP_STORE, v_acc_hi, c_u32_0)
        emit_op(OP_STORE, v_r, c_u32_0)
        emit_op(OP_STORE, v_idx, col)
        emit_op(OP_BRANCH, b_hdr)

        emit_op(OP_LABEL, b_hdr)
        emit_op(OP_LOOP_MERGE, b_exit, b_latch, 0)
        emit_op(OP_BRANCH, b_cond)

        emit_op(OP_LABEL, b_cond)
        r_cur = emit_res(OP_LOAD, t_u32, v_r)
        cmp_r = emit_res(OP_U_LESS_THAN, t_bool, r_cur, m_dim)
        emit_op(OP_BRANCH_CONDITIONAL, cmp_r, b_body, b_exit)

        emit_op(OP_LABEL, b_body)
        idx_cur = emit_res(OP_LOAD, t_u32, v_idx)
        ptr_dy = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_dy, c_u32_0, idx_cur)
        dy_val = emit_res(OP_LOAD, t_i32, ptr_dy)
        ptr_xh = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_xhat, c_u32_0, idx_cur)
        xh_val = emit_res(OP_LOAD, t_i32, ptr_xh)

        mp = emit_res(OP_S_MUL_EXTENDED, t_i32_pair, dy_val, xh_val)
        p_lo = emit_res(OP_BITCAST, t_u32, emit_res(OP_COMPOSITE_EXTRACT, t_i32, mp, 0))
        p_hi = emit_res(OP_BITCAST, t_u32, emit_res(OP_COMPOSITE_EXTRACT, t_i32, mp, 1))

        cur_lo = emit_res(OP_LOAD, t_u32, v_acc_lo)
        cur_hi = emit_res(OP_LOAD, t_u32, v_acc_hi)
        ap = emit_res(OP_I_ADD_CARRY, t_u32_pair, cur_lo, p_lo)
        nxt_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, ap, 0)
        c0 = emit_res(OP_COMPOSITE_EXTRACT, t_u32, ap, 1)
        hi_tmp = emit_res(OP_I_ADD, t_u32, cur_hi, p_hi)
        nxt_hi = emit_res(OP_I_ADD, t_u32, hi_tmp, c0)
        emit_op(OP_STORE, v_acc_lo, nxt_lo)
        emit_op(OP_STORE, v_acc_hi, nxt_hi)
        emit_op(OP_BRANCH, b_latch)

        emit_op(OP_LABEL, b_latch)
        r_next = emit_res(OP_I_ADD, t_u32, r_cur, c_u32_1)
        idx_next = emit_res(OP_I_ADD, t_u32, idx_cur, n_dim)
        emit_op(OP_STORE, v_r, r_next)
        emit_op(OP_STORE, v_idx, idx_next)
        emit_op(OP_BRANCH, b_hdr)

        emit_op(OP_LABEL, b_exit)
        alo = emit_res(OP_LOAD, t_u32, v_acc_lo)
        ahi = emit_res(OP_LOAD, t_u32, v_acc_hi)
        rp = emit_res(OP_I_ADD_CARRY, t_u32_pair, alo, c_u32_half)
        r_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, rp, 0)
        rc = emit_res(OP_COMPOSITE_EXTRACT, t_u32, rp, 1)
        r_hi = emit_res(OP_I_ADD, t_u32, ahi, rc)
        sh_lo = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, r_lo, c_u32_16)
        sh_hi = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, r_hi, c_u32_16)
        dg_u32 = emit_res(OP_BITWISE_OR, t_u32, sh_lo, sh_hi)
        dg_i32 = emit_res(OP_BITCAST, t_i32, dg_u32)

        ptr_dg = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_dg, c_u32_0, col)
        emit_op(OP_STORE, ptr_dg, dg_i32)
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
        for buf_type in (t_buf_dy, t_buf_xhat, t_buf_dg):
            decors += _inst(OP_DECORATE, buf_type, DECOR_BLOCK)
            decors += _inst(OP_MEMBER_DECORATE, buf_type, 0, DECOR_OFFSET, 0)
        decors += _inst(OP_DECORATE, t_dims_struct, DECOR_BLOCK)
        decors += _inst(OP_MEMBER_DECORATE, t_dims_struct, 0, DECOR_OFFSET, 0)
        decors += _inst(OP_MEMBER_DECORATE, t_dims_struct, 1, DECOR_OFFSET, 4)
        for binding_idx, var_id in enumerate((v_ssbo_dy, v_ssbo_xhat, v_ssbo_dg)):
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
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_buf_dy, t_rt_arr_i32)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_buf_xhat, t_rt_arr_i32)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_buf_dg, t_rt_arr_i32)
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
            OP_TYPE_POINTER, t_ptr_ssbo_buf_dy, STORAGE_CLASS_STORAGE_BUFFER, t_buf_dy
        )
        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_ssbo_buf_xhat, STORAGE_CLASS_STORAGE_BUFFER, t_buf_xhat
        )
        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_ssbo_buf_dg, STORAGE_CLASS_STORAGE_BUFFER, t_buf_dg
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
            OP_VARIABLE, t_ptr_ssbo_buf_dy, v_ssbo_dy, STORAGE_CLASS_STORAGE_BUFFER
        )
        types_consts_globals += _inst(
            OP_VARIABLE, t_ptr_ssbo_buf_xhat, v_ssbo_xhat, STORAGE_CLASS_STORAGE_BUFFER
        )
        types_consts_globals += _inst(
            OP_VARIABLE, t_ptr_ssbo_buf_dg, v_ssbo_dg, STORAGE_CLASS_STORAGE_BUFFER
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
    dx_words = SpirvQ16RmsNormBwdDxEmitter(local_size_x=64).emit()
    dg_words = SpirvQ16RmsNormBwdDgammaEmitter(local_size_x=64).emit()
    print(f"Emitted rmsnorm_bwd_dx    : {dx_words.size} uint32 words ({dx_words.nbytes} bytes)")
    print(f"Emitted rmsnorm_bwd_dgamma: {dg_words.size} uint32 words ({dg_words.nbytes} bytes)")
    with open("q16_rmsnorm_bwd_dx.spv", "wb") as f:
        f.write(dx_words.astype("<u4").tobytes())
    with open("q16_rmsnorm_bwd_dgamma.spv", "wb") as f:
        f.write(dg_words.astype("<u4").tobytes())

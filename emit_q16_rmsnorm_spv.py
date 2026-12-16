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
OP_I_SUB_BORROW = 150
OP_U_MUL_EXTENDED = 151
OP_S_MUL_EXTENDED = 152

OP_LOGICAL_NOT_EQUAL = 165
OP_LOGICAL_OR = 166
OP_LOGICAL_AND = 167
OP_SELECT = 169
OP_I_EQUAL = 170
OP_U_GREATER_THAN = 172
OP_U_GREATER_THAN_EQUAL = 174
OP_U_LESS_THAN = 176
OP_S_LESS_THAN = 177

OP_SHIFT_RIGHT_LOGICAL = 194
OP_SHIFT_LEFT_LOGICAL = 196
OP_BITWISE_OR = 197
OP_BITWISE_AND = 199

OP_LOOP_MERGE = 246
OP_SELECTION_MERGE = 247
OP_LABEL = 248
OP_BRANCH = 249
OP_BRANCH_CONDITIONAL = 250
OP_RETURN = 253

# Fixed-point RMSNorm constants (exact integer contract shared by CPU & SPIR-V)
Q_SHIFT = 16
Q_ONE = 1 << Q_SHIFT  # 65536 (1.0 in Q16.16)
# Default epsilon in Q32.32: round(1e-5 * 2^32) = 42950
DEFAULT_EPS_Q32 = 42950


def _inst(opcode: int, *operands: int) -> list[int]:
    word_count = 1 + len(operands)
    return [((word_count & 0xFFFF) << 16) | (opcode & 0xFFFF), *operands]


def _encode_utf8_words(text: str) -> list[int]:
    raw = text.encode("utf-8") + b"\x00"
    while len(raw) % 4 != 0:
        raw += b"\x00"
    return list(struct.unpack(f"<{len(raw) // 4}I", raw))


class SpirvQ16RmsNormEmitter:
    """Emits raw uint32 SPIR-V words for deterministic row-wise Q16.16 RMSNorm.

    Algorithm per row r in [0, M):
      1. sum_sq = sum_{c=0}^{N-1} int64(X[r, c])^2  in 96-bit unsigned (s2, s1, s0).
      2. mean_sq = round_half_up(sum_sq / N) in Q32.32 (64-bit unsigned, <= 2^62).
      3. ms_eps = mean_sq + eps_q32 (64-bit unsigned, >= 1).
      4. Range reduction: find s in [0..31] such that ms_norm = ms_eps << (2*s)
         lies in [2^62, 2^64 - 1].
      5. Exact 32-bit binary restoring integer square root:
           r = isqrt(ms_norm) in [2^31, 2^32 - 1]  (32 significant bits of RMS * 2^(16+s)).
      6. For each c in [0, N):
           mag = |X[r, c]| * |gamma[c]|  (64-bit unsigned)
           num96 = mag << s              (96-bit unsigned, top limb n2 < r)
           q = round_half_up(num96 / r)  (exact 64-bit quotient)
           Y[r, c] = i32((-q if sign(X[r,c]) != sign(gamma[c]) else q) & 0xFFFFFFFF)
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

        # --- Types ---
        t_void = self.alloc_id()
        t_bool = self.alloc_id()
        t_u32 = self.alloc_id()
        t_i32 = self.alloc_id()
        t_u32_vec3 = self.alloc_id()
        t_fn_void = self.alloc_id()
        t_u32_pair = self.alloc_id()
        t_i32_pair = self.alloc_id()

        t_rt_arr_i32 = self.alloc_id()
        t_buf_x = self.alloc_id()
        t_buf_g = self.alloc_id()
        t_buf_y = self.alloc_id()
        t_dims_struct = self.alloc_id()

        t_ptr_in_u32_vec3 = self.alloc_id()
        t_ptr_push_dims = self.alloc_id()
        t_ptr_push_u32 = self.alloc_id()
        t_ptr_ssbo_buf_x = self.alloc_id()
        t_ptr_ssbo_buf_g = self.alloc_id()
        t_ptr_ssbo_buf_y = self.alloc_id()
        t_ptr_ssbo_i32 = self.alloc_id()
        t_ptr_fn_u32 = self.alloc_id()

        # --- Constants ---
        u32_consts: dict[int, int] = {}

        def get_u32_const(val: int) -> int:
            v = int(val) & 0xFFFFFFFF
            if v not in u32_consts:
                u32_consts[v] = self.alloc_id()
            return u32_consts[v]

        c_u32_0 = get_u32_const(0)
        c_u32_1 = get_u32_const(1)
        c_u32_2 = get_u32_const(2)
        c_u32_30 = get_u32_const(30)
        c_u32_31 = get_u32_const(31)
        c_u32_32 = get_u32_const(32)
        c_u32_64 = get_u32_const(64)
        c_u32_top2_mask = get_u32_const(0xC0000000)

        c_i32_0 = self.alloc_id()

        # --- Global variables ---
        v_gl_invoc_id = self.alloc_id()
        v_push_dims = self.alloc_id()
        v_ssbo_x = self.alloc_id()
        v_ssbo_g = self.alloc_id()
        v_ssbo_y = self.alloc_id()

        # --- Function & Block IDs ---
        fn_main = self.alloc_id()
        b_entry = self.alloc_id()
        b_in_bounds = self.alloc_id()

        # Pass 1: 96-bit sum_sq
        b_sum_hdr = self.alloc_id()
        b_sum_cond = self.alloc_id()
        b_sum_body = self.alloc_id()
        b_sum_latch = self.alloc_id()
        b_sum_exit = self.alloc_id()

        # Pass 2: 96-bit / 32-bit exact rounded mean_sq
        b_mdiv_hdr = self.alloc_id()
        b_mdiv_cond = self.alloc_id()
        b_mdiv_body = self.alloc_id()
        b_mdiv_sub = self.alloc_id()
        b_mdiv_nosub = self.alloc_id()
        b_mdiv_merge = self.alloc_id()
        b_mdiv_latch = self.alloc_id()
        b_mdiv_exit = self.alloc_id()
        b_mdiv_round = self.alloc_id()
        b_mdiv_after_round = self.alloc_id()

        # Pass 3: Range reduction ms_eps << (2*s) into [2^62, 2^64)
        b_norm_hdr = self.alloc_id()
        b_norm_cond = self.alloc_id()
        b_norm_body = self.alloc_id()
        b_norm_latch = self.alloc_id()
        b_norm_exit = self.alloc_id()

        # Pass 4: Exact 32-iteration binary restoring isqrt(ms_norm)
        b_sqrt_hdr = self.alloc_id()
        b_sqrt_cond = self.alloc_id()
        b_sqrt_body = self.alloc_id()
        b_sqrt_sub = self.alloc_id()
        b_sqrt_nosub = self.alloc_id()
        b_sqrt_merge = self.alloc_id()
        b_sqrt_latch = self.alloc_id()
        b_sqrt_exit = self.alloc_id()

        # Pass 5: Per-element normalize & scale
        b_out_hdr = self.alloc_id()
        b_out_cond = self.alloc_id()
        b_out_body = self.alloc_id()
        b_absx_neg = self.alloc_id()
        b_absx_merge = self.alloc_id()
        b_absg_neg = self.alloc_id()
        b_absg_merge = self.alloc_id()
        b_shift_nz = self.alloc_id()
        b_shift_merge = self.alloc_id()

        b_ediv_hdr = self.alloc_id()
        b_ediv_cond = self.alloc_id()
        b_ediv_body = self.alloc_id()
        b_ediv_sub = self.alloc_id()
        b_ediv_nosub = self.alloc_id()
        b_ediv_merge = self.alloc_id()
        b_ediv_latch = self.alloc_id()
        b_ediv_exit = self.alloc_id()
        b_ediv_round = self.alloc_id()
        b_ediv_after_round = self.alloc_id()
        b_sign_neg = self.alloc_id()
        b_sign_merge = self.alloc_id()
        b_out_latch = self.alloc_id()
        b_out_exit = self.alloc_id()

        b_return = self.alloc_id()

        # --- Function-scope local variables ---
        v_c = self.alloc_id()
        v_s0 = self.alloc_id()
        v_s1 = self.alloc_id()
        v_s2 = self.alloc_id()

        v_div_n0 = self.alloc_id()
        v_div_n1 = self.alloc_id()
        v_rem_lo = self.alloc_id()
        v_rem_hi = self.alloc_id()
        v_q_lo = self.alloc_id()
        v_q_hi = self.alloc_id()
        v_iter = self.alloc_id()

        v_ms_lo = self.alloc_id()
        v_ms_hi = self.alloc_id()
        v_shift_s = self.alloc_id()
        v_sqrt_r = self.alloc_id()

        v_abs_x = self.alloc_id()
        v_abs_g = self.alloc_id()
        v_out_u32 = self.alloc_id()

        fn_body: list[int] = []

        def emit_op(opcode: int, *operands: int) -> None:
            nonlocal fn_body
            fn_body += _inst(opcode, *operands)

        def emit_res(opcode: int, res_type: int, *operands: int) -> int:
            rid = self.alloc_id()
            emit_op(opcode, res_type, rid, *operands)
            return rid

        def emit_div96_by_u32(
            denom: int,
            b_hdr: int,
            b_cond: int,
            b_body: int,
            b_sub: int,
            b_nosub: int,
            b_merge: int,
            b_latch: int,
            b_exit: int,
            b_round: int,
            b_after_round: int,
        ) -> None:
            """Emits exact 64-iteration restoring division of (v_rem_lo=n2, v_div_n1, v_div_n0)
            by 32-bit `denom` (where n2 < denom), with half-up rounding into (v_q_hi, v_q_lo).
            """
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

            # rem >= denom ? (denom is 32-bit, so denom_hi = 0)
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

            # Half-up rounding: if (rem << 1) >= denom, q += 1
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

        # --- Build function body ---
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
            v_abs_x,
            v_abs_g,
            v_out_u32,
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

        # --- Pass 1: 96-bit unsigned sum_sq ---
        emit_op(OP_LABEL, b_in_bounds)
        row_base = emit_res(OP_I_MUL, t_u32, row, n_dim)
        emit_op(OP_STORE, v_s0, c_u32_0)
        emit_op(OP_STORE, v_s1, c_u32_0)
        emit_op(OP_STORE, v_s2, c_u32_0)
        emit_op(OP_STORE, v_c, c_u32_0)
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

        a0_pair = emit_res(OP_I_ADD_CARRY, t_u32_pair, cur_s0, sq_lo)
        next_s0 = emit_res(OP_COMPOSITE_EXTRACT, t_u32, a0_pair, 0)
        carry0 = emit_res(OP_COMPOSITE_EXTRACT, t_u32, a0_pair, 1)

        a1_pair = emit_res(OP_I_ADD_CARRY, t_u32_pair, cur_s1, sq_hi)
        s1_tmp = emit_res(OP_COMPOSITE_EXTRACT, t_u32, a1_pair, 0)
        carry1 = emit_res(OP_COMPOSITE_EXTRACT, t_u32, a1_pair, 1)

        a2_pair = emit_res(OP_I_ADD_CARRY, t_u32_pair, s1_tmp, carry0)
        next_s1 = emit_res(OP_COMPOSITE_EXTRACT, t_u32, a2_pair, 0)
        carry2 = emit_res(OP_COMPOSITE_EXTRACT, t_u32, a2_pair, 1)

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

        # --- Pass 2: mean_sq = round_half_up(sum_sq / N) + eps_q32 ---
        emit_op(OP_LABEL, b_sum_exit)
        s0_f = emit_res(OP_LOAD, t_u32, v_s0)
        s1_f = emit_res(OP_LOAD, t_u32, v_s1)
        s2_f = emit_res(OP_LOAD, t_u32, v_s2)
        emit_op(OP_STORE, v_rem_lo, s2_f)
        emit_op(OP_STORE, v_div_n1, s1_f)
        emit_op(OP_STORE, v_div_n0, s0_f)

        emit_div96_by_u32(
            denom=n_dim,
            b_hdr=b_mdiv_hdr,
            b_cond=b_mdiv_cond,
            b_body=b_mdiv_body,
            b_sub=b_mdiv_sub,
            b_nosub=b_mdiv_nosub,
            b_merge=b_mdiv_merge,
            b_latch=b_mdiv_latch,
            b_exit=b_mdiv_exit,
            b_round=b_mdiv_round,
            b_after_round=b_mdiv_after_round,
        )

        # ms_eps = mean_sq + eps_q32 (guaranteed >= 1 and < 2^63)
        mean_lo = emit_res(OP_LOAD, t_u32, v_q_lo)
        mean_hi = emit_res(OP_LOAD, t_u32, v_q_hi)
        eps_pair = emit_res(OP_I_ADD_CARRY, t_u32_pair, mean_lo, eps_q32)
        ms_lo0 = emit_res(OP_COMPOSITE_EXTRACT, t_u32, eps_pair, 0)
        eps_c = emit_res(OP_COMPOSITE_EXTRACT, t_u32, eps_pair, 1)
        ms_hi0 = emit_res(OP_I_ADD, t_u32, mean_hi, eps_c)
        emit_op(OP_STORE, v_ms_lo, ms_lo0)
        emit_op(OP_STORE, v_ms_hi, ms_hi0)
        emit_op(OP_STORE, v_shift_s, c_u32_0)
        emit_op(OP_BRANCH, b_norm_hdr)

        # --- Pass 3: Normalize ms_eps << (2*s) into [2^62, 2^64) ---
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

        # --- Pass 4: Exact 32-iteration restoring binary isqrt(ms_norm) ---
        emit_op(OP_LABEL, b_norm_exit)
        shift_s_final = emit_res(OP_LOAD, t_u32, v_shift_s)
        emit_op(OP_STORE, v_rem_lo, c_u32_0)
        emit_op(OP_STORE, v_rem_hi, c_u32_0)
        emit_op(OP_STORE, v_sqrt_r, c_u32_0)
        emit_op(OP_STORE, v_iter, c_u32_0)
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

        # --- Pass 5: Per-element y = round_half_away(x * gamma * 2^s / r) ---
        emit_op(OP_LABEL, b_sqrt_exit)
        r_final = emit_res(OP_LOAD, t_u32, v_sqrt_r)
        s_is_nz = emit_res(OP_U_GREATER_THAN, t_bool, shift_s_final, c_u32_0)
        inv_s = emit_res(OP_I_SUB, t_u32, c_u32_32, shift_s_final)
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
        ptr_xo = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_x, c_u32_0, idx_out)
        xo = emit_res(OP_LOAD, t_i32, ptr_xo)
        ptr_go = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_g, c_u32_0, c_out)
        go = emit_res(OP_LOAD, t_i32, ptr_go)

        neg_x = emit_res(OP_S_LESS_THAN, t_bool, xo, c_i32_0)
        neg_g = emit_res(OP_S_LESS_THAN, t_bool, go, c_i32_0)
        out_neg = emit_res(OP_LOGICAL_NOT_EQUAL, t_bool, neg_x, neg_g)

        xo_u32 = emit_res(OP_BITCAST, t_u32, xo)
        emit_op(OP_STORE, v_abs_x, xo_u32)
        emit_op(OP_SELECTION_MERGE, b_absx_merge, 0)
        emit_op(OP_BRANCH_CONDITIONAL, neg_x, b_absx_neg, b_absx_merge)

        emit_op(OP_LABEL, b_absx_neg)
        ax_neg = emit_res(OP_I_SUB, t_u32, c_u32_0, xo_u32)
        emit_op(OP_STORE, v_abs_x, ax_neg)
        emit_op(OP_BRANCH, b_absx_merge)

        emit_op(OP_LABEL, b_absx_merge)
        go_u32 = emit_res(OP_BITCAST, t_u32, go)
        emit_op(OP_STORE, v_abs_g, go_u32)
        emit_op(OP_SELECTION_MERGE, b_absg_merge, 0)
        emit_op(OP_BRANCH_CONDITIONAL, neg_g, b_absg_neg, b_absg_merge)

        emit_op(OP_LABEL, b_absg_neg)
        ag_neg = emit_res(OP_I_SUB, t_u32, c_u32_0, go_u32)
        emit_op(OP_STORE, v_abs_g, ag_neg)
        emit_op(OP_BRANCH, b_absg_merge)

        emit_op(OP_LABEL, b_absg_merge)
        ax_val = emit_res(OP_LOAD, t_u32, v_abs_x)
        ag_val = emit_res(OP_LOAD, t_u32, v_abs_g)
        mag_pair = emit_res(OP_U_MUL_EXTENDED, t_u32_pair, ax_val, ag_val)
        mag_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, mag_pair, 0)
        mag_hi = emit_res(OP_COMPOSITE_EXTRACT, t_u32, mag_pair, 1)

        # Default s == 0: (n2=0, n1=mag_hi, n0=mag_lo)
        emit_op(OP_STORE, v_rem_lo, c_u32_0)
        emit_op(OP_STORE, v_div_n1, mag_hi)
        emit_op(OP_STORE, v_div_n0, mag_lo)
        emit_op(OP_SELECTION_MERGE, b_shift_merge, 0)
        emit_op(OP_BRANCH_CONDITIONAL, s_is_nz, b_shift_nz, b_shift_merge)

        emit_op(OP_LABEL, b_shift_nz)
        en2 = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, mag_hi, inv_s)
        en1_a = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, mag_hi, shift_s_final)
        en1_b = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, mag_lo, inv_s)
        en1 = emit_res(OP_BITWISE_OR, t_u32, en1_a, en1_b)
        en0 = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, mag_lo, shift_s_final)
        emit_op(OP_STORE, v_rem_lo, en2)
        emit_op(OP_STORE, v_div_n1, en1)
        emit_op(OP_STORE, v_div_n0, en0)
        emit_op(OP_BRANCH, b_shift_merge)

        emit_op(OP_LABEL, b_shift_merge)
        emit_div96_by_u32(
            denom=r_final,
            b_hdr=b_ediv_hdr,
            b_cond=b_ediv_cond,
            b_body=b_ediv_body,
            b_sub=b_ediv_sub,
            b_nosub=b_ediv_nosub,
            b_merge=b_ediv_merge,
            b_latch=b_ediv_latch,
            b_exit=b_ediv_exit,
            b_round=b_ediv_round,
            b_after_round=b_ediv_after_round,
        )

        eq_lo = emit_res(OP_LOAD, t_u32, v_q_lo)
        emit_op(OP_STORE, v_out_u32, eq_lo)
        emit_op(OP_SELECTION_MERGE, b_sign_merge, 0)
        emit_op(OP_BRANCH_CONDITIONAL, out_neg, b_sign_neg, b_sign_merge)

        emit_op(OP_LABEL, b_sign_neg)
        eq_neg = emit_res(OP_I_SUB, t_u32, c_u32_0, eq_lo)
        emit_op(OP_STORE, v_out_u32, eq_neg)
        emit_op(OP_BRANCH, b_sign_merge)

        emit_op(OP_LABEL, b_sign_merge)
        y_u32 = emit_res(OP_LOAD, t_u32, v_out_u32)
        y_i32 = emit_res(OP_BITCAST, t_i32, y_u32)
        ptr_yo = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_y, c_u32_0, idx_out)
        emit_op(OP_STORE, ptr_yo, y_i32)
        emit_op(OP_BRANCH, b_out_latch)

        emit_op(OP_LABEL, b_out_latch)
        c_out_next = emit_res(OP_I_ADD, t_u32, c_out, c_u32_1)
        emit_op(OP_STORE, v_c, c_out_next)
        emit_op(OP_BRANCH, b_out_hdr)

        emit_op(OP_LABEL, b_out_exit)
        emit_op(OP_BRANCH, b_return)

        # Return block
        emit_op(OP_LABEL, b_return)
        emit_op(OP_RETURN)
        emit_op(OP_FUNCTION_END)

        # --- Assemble SPIR-V sections ---
        caps: list[int] = []
        caps += _inst(OP_CAPABILITY, CAP_SHADER)

        mem_model: list[int] = []
        mem_model += _inst(OP_MEMORY_MODEL, ADDR_LOGICAL, MEM_GLSL450)

        entry_name_words = _encode_utf8_words("main")
        entry_points: list[int] = []
        entry_points += _inst(
            OP_ENTRY_POINT,
            EXEC_GLCOMPUTE,
            fn_main,
            *entry_name_words,
            v_gl_invoc_id,
        )

        exec_modes: list[int] = []
        exec_modes += _inst(
            OP_EXECUTION_MODE,
            fn_main,
            EXEC_MODE_LOCAL_SIZE,
            self.local_size_x,
            1,
            1,
        )

        decors: list[int] = []
        decors += _inst(
            OP_DECORATE, v_gl_invoc_id, DECOR_BUILT_IN, BUILT_IN_GLOBAL_INVOCATION_ID
        )
        decors += _inst(OP_DECORATE, t_rt_arr_i32, DECOR_ARRAY_STRIDE, 4)

        for buf_type in (t_buf_x, t_buf_g, t_buf_y):
            decors += _inst(OP_DECORATE, buf_type, DECOR_BLOCK)
            decors += _inst(OP_MEMBER_DECORATE, buf_type, 0, DECOR_OFFSET, 0)

        decors += _inst(OP_DECORATE, t_dims_struct, DECOR_BLOCK)
        decors += _inst(OP_MEMBER_DECORATE, t_dims_struct, 0, DECOR_OFFSET, 0)
        decors += _inst(OP_MEMBER_DECORATE, t_dims_struct, 1, DECOR_OFFSET, 4)
        decors += _inst(OP_MEMBER_DECORATE, t_dims_struct, 2, DECOR_OFFSET, 8)

        for binding_idx, var_id in enumerate((v_ssbo_x, v_ssbo_g, v_ssbo_y)):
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
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_buf_y, t_rt_arr_i32)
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
            OP_TYPE_POINTER, t_ptr_ssbo_buf_y, STORAGE_CLASS_STORAGE_BUFFER, t_buf_y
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

        header = [
            SPIRV_MAGIC,
            SPIRV_VERSION_1_3,
            0,  # generator magic
            self._next_id,  # bound
            0,  # schema
        ]
        return np.asarray(header + body, dtype=np.uint32)


if __name__ == "__main__":
    words = SpirvQ16RmsNormEmitter(local_size_x=64).emit()
    print(f"Emitted {words.size} uint32 words ({words.nbytes} bytes)")
    print("First 8 words (hex):", [hex(int(w)) for w in words[:8]])
    with open("q16_rmsnorm.spv", "wb") as f:
        f.write(words.astype("<u4").tobytes())

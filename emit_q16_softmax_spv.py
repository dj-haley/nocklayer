from __future__ import annotations

import math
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
STORAGE_CLASS_PRIVATE = 6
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
OP_TYPE_ARRAY = 28
OP_TYPE_RUNTIME_ARRAY = 29
OP_TYPE_STRUCT = 30
OP_TYPE_POINTER = 32
OP_TYPE_FUNCTION = 33

OP_CONSTANT = 43
OP_CONSTANT_COMPOSITE = 44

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

OP_LOGICAL_OR = 166
OP_LOGICAL_AND = 167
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

# Fixed-point softmax constants (exact integer contract shared by CPU & SPIR-V)
Q_SHIFT = 16
Q_ONE = 1 << Q_SHIFT  # 65536 (1.0 in Q16.16)
EXP_FRAC_BITS = 24
EXP_ONE = 1 << EXP_FRAC_BITS  # 16777216 (1.0 in Q0.24)
# round(log2(e) * 2^30) = 1549082005 (0x5C551D95)
LOG2E_Q30 = 1549082005
# If unsigned Q16.16 delta d >= 2^21 (32.0), exp(-32) < 1.3e-14 << 2^-25 -> 0
DELTA_CUTOFF_Q16 = 1 << 21
EXP_MAX_K = 25  # 2^-25 * 2^24 = 0.5 -> rounds to 0; clamp k >= 25 to 0
LUT_BITS = 8
LUT_SIZE = 1 << LUT_BITS  # 256 intervals -> 257 entries

# 257-entry Q0.24 lookup table for 2^(-i / 256), i in [0..256]
EXP2_NEG_LUT_Q24: tuple[int, ...] = tuple(
    int(round((2.0 ** (-i / float(LUT_SIZE))) * EXP_ONE)) for i in range(LUT_SIZE + 1)
)


def _inst(opcode: int, *operands: int) -> list[int]:
    word_count = 1 + len(operands)
    return [((word_count & 0xFFFF) << 16) | (opcode & 0xFFFF), *operands]


def _encode_utf8_words(text: str) -> list[int]:
    raw = text.encode("utf-8") + b"\x00"
    while len(raw) % 4 != 0:
        raw += b"\x00"
    return list(struct.unpack(f"<{len(raw) // 4}I", raw))


class SpirvQ16SoftmaxEmitter:
    """Emits raw uint32 SPIR-V words for deterministic row-wise Q16.16 softmax.

    Algorithm per row r in [0, M):
      1. row_max = max_{c in [0, N)} X[r, c]  (signed int32)
      2. For each c in [0, N):
           d = u32(row_max) - u32(X[r, c])  (exact unsigned Q16.16 diff in [0, 2^32-1])
           exp_q24 = approx_exp_neg_q24(d)  (range reduction via log2(e) + 257-entry LUT
                                             + linear interpolation + rounded bit-shift)
           Store exp_q24 temporarily in Y[r, c] and accumulate 64-bit unsigned sum_q24.
      3. For each c in [0, N):
           Y[r, c] = i32(round_half_up((exp_q24 * 2^16) / sum_q24))
           computed via exact 16-bit restoring binary division on 64-bit remainders.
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

        t_rt_arr_i32 = self.alloc_id()
        t_buf_x = self.alloc_id()
        t_buf_y = self.alloc_id()
        t_dims_struct = self.alloc_id()

        t_ptr_in_u32_vec3 = self.alloc_id()
        t_ptr_push_dims = self.alloc_id()
        t_ptr_push_u32 = self.alloc_id()
        t_ptr_ssbo_buf_x = self.alloc_id()
        t_ptr_ssbo_buf_y = self.alloc_id()
        t_ptr_ssbo_i32 = self.alloc_id()
        t_ptr_fn_u32 = self.alloc_id()
        t_ptr_fn_i32 = self.alloc_id()
        t_ptr_priv_u32 = self.alloc_id()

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
        c_u32_8 = get_u32_const(8)
        c_u32_14 = get_u32_const(14)
        c_u32_16 = get_u32_const(16)
        c_u32_25 = get_u32_const(EXP_MAX_K)
        c_u32_30 = get_u32_const(30)
        c_u32_31 = get_u32_const(31)
        c_u32_128 = get_u32_const(128)
        c_u32_255 = get_u32_const(0xFF)
        c_u32_257 = get_u32_const(LUT_SIZE + 1)
        c_u32_3fff = get_u32_const(0x3FFF)
        c_u32_q_one = get_u32_const(Q_ONE)
        c_u32_log2e = get_u32_const(LOG2E_Q30)
        c_u32_cutoff = get_u32_const(DELTA_CUTOFF_Q16)

        lut_const_ids = [get_u32_const(v) for v in EXP2_NEG_LUT_Q24]

        t_lut_arr = self.alloc_id()
        t_ptr_priv_lut = self.alloc_id()
        c_lut_composite = self.alloc_id()

        # --- Global variables ---
        v_gl_invoc_id = self.alloc_id()
        v_push_dims = self.alloc_id()
        v_ssbo_x = self.alloc_id()
        v_ssbo_y = self.alloc_id()
        v_lut = self.alloc_id()

        # --- Function & Block IDs ---
        fn_main = self.alloc_id()
        b_entry = self.alloc_id()
        b_in_bounds = self.alloc_id()

        # Pass 1: row_max
        b_max_hdr = self.alloc_id()
        b_max_cond = self.alloc_id()
        b_max_body = self.alloc_id()
        b_max_update = self.alloc_id()
        b_max_merge = self.alloc_id()
        b_max_latch = self.alloc_id()
        b_max_exit = self.alloc_id()

        # Pass 2: exp_q24 + 64-bit sum_q24
        b_exp_hdr = self.alloc_id()
        b_exp_cond = self.alloc_id()
        b_exp_body = self.alloc_id()
        b_exp_in_range = self.alloc_id()
        b_exp_valid_k = self.alloc_id()
        b_exp_shift_nonzero = self.alloc_id()
        b_exp_shift_merge = self.alloc_id()
        b_exp_after_k = self.alloc_id()
        b_exp_store = self.alloc_id()
        b_exp_latch = self.alloc_id()
        b_exp_exit = self.alloc_id()

        # Pass 3: exact 64-bit restoring division + half-up rounding
        b_div_hdr = self.alloc_id()
        b_div_cond = self.alloc_id()
        b_div_body = self.alloc_id()
        b_div_eq = self.alloc_id()
        b_div_lt = self.alloc_id()
        b_bit_hdr = self.alloc_id()
        b_bit_cond = self.alloc_id()
        b_bit_body = self.alloc_id()
        b_bit_sub = self.alloc_id()
        b_bit_nosub = self.alloc_id()
        b_bit_merge = self.alloc_id()
        b_bit_latch = self.alloc_id()
        b_bit_exit = self.alloc_id()
        b_round_inc = self.alloc_id()
        b_round_merge = self.alloc_id()
        b_div_store = self.alloc_id()
        b_div_latch = self.alloc_id()
        b_div_exit = self.alloc_id()

        b_return = self.alloc_id()

        # --- Function-scope local variables ---
        v_c = self.alloc_id()
        v_row_max = self.alloc_id()
        v_sum_lo = self.alloc_id()
        v_sum_hi = self.alloc_id()
        v_exp_val = self.alloc_id()
        v_rem_lo = self.alloc_id()
        v_rem_hi = self.alloc_id()
        v_quot = self.alloc_id()
        v_bit = self.alloc_id()

        # --- Helper to emit instructions cleanly ---
        fn_body: list[int] = []

        def emit_op(opcode: int, *operands: int) -> None:
            nonlocal fn_body
            fn_body += _inst(opcode, *operands)

        def emit_res(opcode: int, res_type: int, *operands: int) -> int:
            rid = self.alloc_id()
            emit_op(opcode, res_type, rid, *operands)
            return rid

        # --- Build function body ---
        emit_op(OP_FUNCTION, t_void, fn_main, 0, t_fn_void)
        emit_op(OP_LABEL, b_entry)
        emit_op(OP_VARIABLE, t_ptr_fn_u32, v_c, STORAGE_CLASS_FUNCTION)
        emit_op(OP_VARIABLE, t_ptr_fn_i32, v_row_max, STORAGE_CLASS_FUNCTION)
        emit_op(OP_VARIABLE, t_ptr_fn_u32, v_sum_lo, STORAGE_CLASS_FUNCTION)
        emit_op(OP_VARIABLE, t_ptr_fn_u32, v_sum_hi, STORAGE_CLASS_FUNCTION)
        emit_op(OP_VARIABLE, t_ptr_fn_u32, v_exp_val, STORAGE_CLASS_FUNCTION)
        emit_op(OP_VARIABLE, t_ptr_fn_u32, v_rem_lo, STORAGE_CLASS_FUNCTION)
        emit_op(OP_VARIABLE, t_ptr_fn_u32, v_rem_hi, STORAGE_CLASS_FUNCTION)
        emit_op(OP_VARIABLE, t_ptr_fn_u32, v_quot, STORAGE_CLASS_FUNCTION)
        emit_op(OP_VARIABLE, t_ptr_fn_u32, v_bit, STORAGE_CLASS_FUNCTION)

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

        # --- In-bounds: Pass 1 init ---
        emit_op(OP_LABEL, b_in_bounds)
        row_base = emit_res(OP_I_MUL, t_u32, row, n_dim)
        ptr_x0 = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_x, c_u32_0, row_base)
        x0 = emit_res(OP_LOAD, t_i32, ptr_x0)
        emit_op(OP_STORE, v_row_max, x0)
        emit_op(OP_STORE, v_c, c_u32_1)
        emit_op(OP_BRANCH, b_max_hdr)

        # Pass 1 loop: find row_max
        emit_op(OP_LABEL, b_max_hdr)
        emit_op(OP_LOOP_MERGE, b_max_exit, b_max_latch, 0)
        emit_op(OP_BRANCH, b_max_cond)

        emit_op(OP_LABEL, b_max_cond)
        c_max = emit_res(OP_LOAD, t_u32, v_c)
        cmp_c_max = emit_res(OP_U_LESS_THAN, t_bool, c_max, n_dim)
        emit_op(OP_BRANCH_CONDITIONAL, cmp_c_max, b_max_body, b_max_exit)

        emit_op(OP_LABEL, b_max_body)
        idx_max = emit_res(OP_I_ADD, t_u32, row_base, c_max)
        ptr_xm = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_x, c_u32_0, idx_max)
        xm = emit_res(OP_LOAD, t_i32, ptr_xm)
        cur_max = emit_res(OP_LOAD, t_i32, v_row_max)
        is_gt = emit_res(OP_S_LESS_THAN, t_bool, cur_max, xm)
        emit_op(OP_SELECTION_MERGE, b_max_merge, 0)
        emit_op(OP_BRANCH_CONDITIONAL, is_gt, b_max_update, b_max_merge)

        emit_op(OP_LABEL, b_max_update)
        emit_op(OP_STORE, v_row_max, xm)
        emit_op(OP_BRANCH, b_max_merge)

        emit_op(OP_LABEL, b_max_merge)
        emit_op(OP_BRANCH, b_max_latch)

        emit_op(OP_LABEL, b_max_latch)
        c_max_next = emit_res(OP_I_ADD, t_u32, c_max, c_u32_1)
        emit_op(OP_STORE, v_c, c_max_next)
        emit_op(OP_BRANCH, b_max_hdr)

        # --- Pass 2 init: exp_q24 + 64-bit sum_q24 ---
        emit_op(OP_LABEL, b_max_exit)
        row_max_final = emit_res(OP_LOAD, t_i32, v_row_max)
        row_max_u32 = emit_res(OP_BITCAST, t_u32, row_max_final)
        emit_op(OP_STORE, v_sum_lo, c_u32_0)
        emit_op(OP_STORE, v_sum_hi, c_u32_0)
        emit_op(OP_STORE, v_c, c_u32_0)
        emit_op(OP_BRANCH, b_exp_hdr)

        emit_op(OP_LABEL, b_exp_hdr)
        emit_op(OP_LOOP_MERGE, b_exp_exit, b_exp_latch, 0)
        emit_op(OP_BRANCH, b_exp_cond)

        emit_op(OP_LABEL, b_exp_cond)
        c_exp = emit_res(OP_LOAD, t_u32, v_c)
        cmp_c_exp = emit_res(OP_U_LESS_THAN, t_bool, c_exp, n_dim)
        emit_op(OP_BRANCH_CONDITIONAL, cmp_c_exp, b_exp_body, b_exp_exit)

        emit_op(OP_LABEL, b_exp_body)
        idx_exp = emit_res(OP_I_ADD, t_u32, row_base, c_exp)
        ptr_xe = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_x, c_u32_0, idx_exp)
        xe = emit_res(OP_LOAD, t_i32, ptr_xe)
        xe_u32 = emit_res(OP_BITCAST, t_u32, xe)
        # Exact non-negative diff: u32(row_max) - u32(x) in [0, 2^32 - 1]
        delta = emit_res(OP_I_SUB, t_u32, row_max_u32, xe_u32)
        emit_op(OP_STORE, v_exp_val, c_u32_0)
        in_delta_range = emit_res(OP_U_LESS_THAN, t_bool, delta, c_u32_cutoff)
        emit_op(OP_SELECTION_MERGE, b_exp_store, 0)
        emit_op(OP_BRANCH_CONDITIONAL, in_delta_range, b_exp_in_range, b_exp_store)

        emit_op(OP_LABEL, b_exp_in_range)
        # p = delta * LOG2E_Q30 (64-bit unsigned, scale 2^46)
        p_pair = emit_res(OP_U_MUL_EXTENDED, t_u32_pair, delta, c_u32_log2e)
        p_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, p_pair, 0)
        p_hi = emit_res(OP_COMPOSITE_EXTRACT, t_u32, p_pair, 1)
        k_shift = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, p_hi, c_u32_14)
        k_valid = emit_res(OP_U_LESS_THAN, t_bool, k_shift, c_u32_25)
        emit_op(OP_SELECTION_MERGE, b_exp_after_k, 0)
        emit_op(OP_BRANCH_CONDITIONAL, k_valid, b_exp_valid_k, b_exp_after_k)

        emit_op(OP_LABEL, b_exp_valid_k)
        # frac16 = ((p_hi & 0x3FFF) << 2) | (p_lo >> 30)
        p_hi_masked = emit_res(OP_BITWISE_AND, t_u32, p_hi, c_u32_3fff)
        frac_hi = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, p_hi_masked, c_u32_2)
        frac_lo = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, p_lo, c_u32_30)
        frac16 = emit_res(OP_BITWISE_OR, t_u32, frac_hi, frac_lo)

        lut_idx = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, frac16, c_u32_8)
        lut_idx_next = emit_res(OP_I_ADD, t_u32, lut_idx, c_u32_1)
        sub_t = emit_res(OP_BITWISE_AND, t_u32, frac16, c_u32_255)

        ptr_y0 = emit_res(OP_ACCESS_CHAIN, t_ptr_priv_u32, v_lut, lut_idx)
        y0 = emit_res(OP_LOAD, t_u32, ptr_y0)
        ptr_y1 = emit_res(OP_ACCESS_CHAIN, t_ptr_priv_u32, v_lut, lut_idx_next)
        y1 = emit_res(OP_LOAD, t_u32, ptr_y1)

        # interp = y0 - (((y0 - y1) * sub_t + 128) >> 8)
        y_diff = emit_res(OP_I_SUB, t_u32, y0, y1)
        diff_mul_t = emit_res(OP_I_MUL, t_u32, y_diff, sub_t)
        diff_rounded = emit_res(OP_I_ADD, t_u32, diff_mul_t, c_u32_128)
        delta_y = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, diff_rounded, c_u32_8)
        interp = emit_res(OP_I_SUB, t_u32, y0, delta_y)
        emit_op(OP_STORE, v_exp_val, interp)

        k_nonzero = emit_res(OP_U_GREATER_THAN, t_bool, k_shift, c_u32_0)
        emit_op(OP_SELECTION_MERGE, b_exp_shift_merge, 0)
        emit_op(OP_BRANCH_CONDITIONAL, k_nonzero, b_exp_shift_nonzero, b_exp_shift_merge)

        emit_op(OP_LABEL, b_exp_shift_nonzero)
        k_minus_1 = emit_res(OP_I_SUB, t_u32, k_shift, c_u32_1)
        half_bit = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, c_u32_1, k_minus_1)
        interp_plus_half = emit_res(OP_I_ADD, t_u32, interp, half_bit)
        interp_shifted = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, interp_plus_half, k_shift)
        emit_op(OP_STORE, v_exp_val, interp_shifted)
        emit_op(OP_BRANCH, b_exp_shift_merge)

        emit_op(OP_LABEL, b_exp_shift_merge)
        emit_op(OP_BRANCH, b_exp_after_k)

        emit_op(OP_LABEL, b_exp_after_k)
        emit_op(OP_BRANCH, b_exp_store)

        emit_op(OP_LABEL, b_exp_store)
        exp_u32 = emit_res(OP_LOAD, t_u32, v_exp_val)
        exp_i32 = emit_res(OP_BITCAST, t_i32, exp_u32)
        ptr_ye = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_y, c_u32_0, idx_exp)
        emit_op(OP_STORE, ptr_ye, exp_i32)

        # 64-bit unsigned sum += exp_u32
        cur_sum_lo = emit_res(OP_LOAD, t_u32, v_sum_lo)
        cur_sum_hi = emit_res(OP_LOAD, t_u32, v_sum_hi)
        add_pair = emit_res(OP_I_ADD_CARRY, t_u32_pair, cur_sum_lo, exp_u32)
        next_sum_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, add_pair, 0)
        add_carry = emit_res(OP_COMPOSITE_EXTRACT, t_u32, add_pair, 1)
        next_sum_hi = emit_res(OP_I_ADD, t_u32, cur_sum_hi, add_carry)
        emit_op(OP_STORE, v_sum_lo, next_sum_lo)
        emit_op(OP_STORE, v_sum_hi, next_sum_hi)
        emit_op(OP_BRANCH, b_exp_latch)

        emit_op(OP_LABEL, b_exp_latch)
        c_exp_next = emit_res(OP_I_ADD, t_u32, c_exp, c_u32_1)
        emit_op(OP_STORE, v_c, c_exp_next)
        emit_op(OP_BRANCH, b_exp_hdr)

        # --- Pass 3 init: exact 64-bit restoring division + half-up rounding ---
        emit_op(OP_LABEL, b_exp_exit)
        sum_lo_final = emit_res(OP_LOAD, t_u32, v_sum_lo)
        sum_hi_final = emit_res(OP_LOAD, t_u32, v_sum_hi)
        emit_op(OP_STORE, v_c, c_u32_0)
        emit_op(OP_BRANCH, b_div_hdr)

        emit_op(OP_LABEL, b_div_hdr)
        emit_op(OP_LOOP_MERGE, b_div_exit, b_div_latch, 0)
        emit_op(OP_BRANCH, b_div_cond)

        emit_op(OP_LABEL, b_div_cond)
        c_div = emit_res(OP_LOAD, t_u32, v_c)
        cmp_c_div = emit_res(OP_U_LESS_THAN, t_bool, c_div, n_dim)
        emit_op(OP_BRANCH_CONDITIONAL, cmp_c_div, b_div_body, b_div_exit)

        emit_op(OP_LABEL, b_div_body)
        idx_div = emit_res(OP_I_ADD, t_u32, row_base, c_div)
        ptr_yd = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_y, c_u32_0, idx_div)
        yd_i32 = emit_res(OP_LOAD, t_i32, ptr_yd)
        yd_u32 = emit_res(OP_BITCAST, t_u32, yd_i32)

        # Fast-path exact equality: exp_q24 == sum_q24 -> q = 65536 (1.0 in Q16.16)
        sum_hi_is_zero = emit_res(OP_I_EQUAL, t_bool, sum_hi_final, c_u32_0)
        lo_eq = emit_res(OP_I_EQUAL, t_bool, yd_u32, sum_lo_final)
        is_exact_one = emit_res(OP_LOGICAL_AND, t_bool, sum_hi_is_zero, lo_eq)
        emit_op(OP_SELECTION_MERGE, b_div_store, 0)
        emit_op(OP_BRANCH_CONDITIONAL, is_exact_one, b_div_eq, b_div_lt)

        emit_op(OP_LABEL, b_div_eq)
        emit_op(OP_STORE, v_quot, c_u32_q_one)
        emit_op(OP_BRANCH, b_div_store)

        emit_op(OP_LABEL, b_div_lt)
        emit_op(OP_STORE, v_rem_lo, yd_u32)
        emit_op(OP_STORE, v_rem_hi, c_u32_0)
        emit_op(OP_STORE, v_quot, c_u32_0)
        emit_op(OP_STORE, v_bit, c_u32_0)
        emit_op(OP_BRANCH, b_bit_hdr)

        # 16-iteration restoring binary division for floor((exp_q24 << 16) / sum_q24)
        emit_op(OP_LABEL, b_bit_hdr)
        emit_op(OP_LOOP_MERGE, b_bit_exit, b_bit_latch, 0)
        emit_op(OP_BRANCH, b_bit_cond)

        emit_op(OP_LABEL, b_bit_cond)
        bit_cur = emit_res(OP_LOAD, t_u32, v_bit)
        cmp_bit = emit_res(OP_U_LESS_THAN, t_bool, bit_cur, c_u32_16)
        emit_op(OP_BRANCH_CONDITIONAL, cmp_bit, b_bit_body, b_bit_exit)

        emit_op(OP_LABEL, b_bit_body)
        r_lo = emit_res(OP_LOAD, t_u32, v_rem_lo)
        r_hi = emit_res(OP_LOAD, t_u32, v_rem_hi)
        # rem <<= 1
        r_hi_sh = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, r_hi, c_u32_1)
        r_lo_msb = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, r_lo, c_u32_31)
        r2_hi = emit_res(OP_BITWISE_OR, t_u32, r_hi_sh, r_lo_msb)
        r2_lo = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, r_lo, c_u32_1)

        # rem >= sum_q24 ?
        hi_gt = emit_res(OP_U_GREATER_THAN, t_bool, r2_hi, sum_hi_final)
        hi_eq = emit_res(OP_I_EQUAL, t_bool, r2_hi, sum_hi_final)
        lo_ge = emit_res(OP_U_GREATER_THAN_EQUAL, t_bool, r2_lo, sum_lo_final)
        hi_eq_lo_ge = emit_res(OP_LOGICAL_AND, t_bool, hi_eq, lo_ge)
        rem_ge_sum = emit_res(OP_LOGICAL_OR, t_bool, hi_gt, hi_eq_lo_ge)

        q_cur = emit_res(OP_LOAD, t_u32, v_quot)
        q_sh = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, q_cur, c_u32_1)

        emit_op(OP_SELECTION_MERGE, b_bit_merge, 0)
        emit_op(OP_BRANCH_CONDITIONAL, rem_ge_sum, b_bit_sub, b_bit_nosub)

        emit_op(OP_LABEL, b_bit_sub)
        sub_pair = emit_res(OP_I_SUB_BORROW, t_u32_pair, r2_lo, sum_lo_final)
        sub_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, sub_pair, 0)
        sub_borrow = emit_res(OP_COMPOSITE_EXTRACT, t_u32, sub_pair, 1)
        sub_hi_tmp = emit_res(OP_I_SUB, t_u32, r2_hi, sum_hi_final)
        sub_hi = emit_res(OP_I_SUB, t_u32, sub_hi_tmp, sub_borrow)
        q_one = emit_res(OP_BITWISE_OR, t_u32, q_sh, c_u32_1)
        emit_op(OP_STORE, v_rem_lo, sub_lo)
        emit_op(OP_STORE, v_rem_hi, sub_hi)
        emit_op(OP_STORE, v_quot, q_one)
        emit_op(OP_BRANCH, b_bit_merge)

        emit_op(OP_LABEL, b_bit_nosub)
        emit_op(OP_STORE, v_rem_lo, r2_lo)
        emit_op(OP_STORE, v_rem_hi, r2_hi)
        emit_op(OP_STORE, v_quot, q_sh)
        emit_op(OP_BRANCH, b_bit_merge)

        emit_op(OP_LABEL, b_bit_merge)
        emit_op(OP_BRANCH, b_bit_latch)

        emit_op(OP_LABEL, b_bit_latch)
        bit_next = emit_res(OP_I_ADD, t_u32, bit_cur, c_u32_1)
        emit_op(OP_STORE, v_bit, bit_next)
        emit_op(OP_BRANCH, b_bit_hdr)

        # Half-up rounding: if (rem << 1) >= sum_q24, q += 1
        emit_op(OP_LABEL, b_bit_exit)
        rf_lo = emit_res(OP_LOAD, t_u32, v_rem_lo)
        rf_hi = emit_res(OP_LOAD, t_u32, v_rem_hi)
        rf_hi_sh = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, rf_hi, c_u32_1)
        rf_lo_msb = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, rf_lo, c_u32_31)
        rf2_hi = emit_res(OP_BITWISE_OR, t_u32, rf_hi_sh, rf_lo_msb)
        rf2_lo = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, rf_lo, c_u32_1)

        rhi_gt = emit_res(OP_U_GREATER_THAN, t_bool, rf2_hi, sum_hi_final)
        rhi_eq = emit_res(OP_I_EQUAL, t_bool, rf2_hi, sum_hi_final)
        rlo_ge = emit_res(OP_U_GREATER_THAN_EQUAL, t_bool, rf2_lo, sum_lo_final)
        rhi_eq_lo_ge = emit_res(OP_LOGICAL_AND, t_bool, rhi_eq, rlo_ge)
        need_round = emit_res(OP_LOGICAL_OR, t_bool, rhi_gt, rhi_eq_lo_ge)

        emit_op(OP_SELECTION_MERGE, b_round_merge, 0)
        emit_op(OP_BRANCH_CONDITIONAL, need_round, b_round_inc, b_round_merge)

        emit_op(OP_LABEL, b_round_inc)
        q_pre_round = emit_res(OP_LOAD, t_u32, v_quot)
        q_rounded = emit_res(OP_I_ADD, t_u32, q_pre_round, c_u32_1)
        emit_op(OP_STORE, v_quot, q_rounded)
        emit_op(OP_BRANCH, b_round_merge)

        emit_op(OP_LABEL, b_round_merge)
        emit_op(OP_BRANCH, b_div_store)

        emit_op(OP_LABEL, b_div_store)
        q_final_u32 = emit_res(OP_LOAD, t_u32, v_quot)
        q_final_i32 = emit_res(OP_BITCAST, t_i32, q_final_u32)
        emit_op(OP_STORE, ptr_yd, q_final_i32)
        emit_op(OP_BRANCH, b_div_latch)

        emit_op(OP_LABEL, b_div_latch)
        c_div_next = emit_res(OP_I_ADD, t_u32, c_div, c_u32_1)
        emit_op(OP_STORE, v_c, c_div_next)
        emit_op(OP_BRANCH, b_div_hdr)

        emit_op(OP_LABEL, b_div_exit)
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

        for buf_type in (t_buf_x, t_buf_y):
            decors += _inst(OP_DECORATE, buf_type, DECOR_BLOCK)
            decors += _inst(OP_MEMBER_DECORATE, buf_type, 0, DECOR_OFFSET, 0)

        decors += _inst(OP_DECORATE, t_dims_struct, DECOR_BLOCK)
        decors += _inst(OP_MEMBER_DECORATE, t_dims_struct, 0, DECOR_OFFSET, 0)
        decors += _inst(OP_MEMBER_DECORATE, t_dims_struct, 1, DECOR_OFFSET, 4)

        for binding_idx, var_id in enumerate((v_ssbo_x, v_ssbo_y)):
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

        types_consts_globals += _inst(OP_TYPE_RUNTIME_ARRAY, t_rt_arr_i32, t_i32)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_buf_x, t_rt_arr_i32)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_buf_y, t_rt_arr_i32)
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
            OP_TYPE_POINTER, t_ptr_ssbo_buf_x, STORAGE_CLASS_STORAGE_BUFFER, t_buf_x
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
        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_fn_i32, STORAGE_CLASS_FUNCTION, t_i32
        )
        types_consts_globals += _inst(
            OP_TYPE_POINTER, t_ptr_priv_u32, STORAGE_CLASS_PRIVATE, t_u32
        )

        # Scalar u32 constants (must precede OpTypeArray using c_u32_257 and OpConstantComposite)
        for const_val, const_id in u32_consts.items():
            types_consts_globals += _inst(OP_CONSTANT, t_u32, const_id, const_val)

        types_consts_globals += _inst(OP_TYPE_ARRAY, t_lut_arr, t_u32, c_u32_257)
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
            OP_VARIABLE, t_ptr_ssbo_buf_y, v_ssbo_y, STORAGE_CLASS_STORAGE_BUFFER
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

        header = [
            SPIRV_MAGIC,
            SPIRV_VERSION_1_3,
            0,  # generator magic
            self._next_id,  # bound
            0,  # schema
        ]
        return np.asarray(header + body, dtype=np.uint32)


if __name__ == "__main__":
    words = SpirvQ16SoftmaxEmitter(local_size_x=64).emit()
    print(f"Emitted {words.size} uint32 words ({words.nbytes} bytes)")
    print("First 8 words (hex):", [hex(int(w)) for w in words[:8]])
    with open("q16_softmax.spv", "wb") as f:
        f.write(words.astype("<u4").tobytes())

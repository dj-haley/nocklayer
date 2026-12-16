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

OP_ENTRY_POINT = 15
OP_EXECUTION_MODE = 16
OP_CAPABILITY = 17
OP_MEMORY_MODEL = 14
OP_DECORATE = 71
OP_MEMBER_DECORATE = 72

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
OP_LABEL = 248
OP_VARIABLE = 59
OP_ACCESS_CHAIN = 65
OP_LOAD = 61
OP_STORE = 62
OP_COMPOSITE_EXTRACT = 81
OP_BITCAST = 124
OP_I_ADD = 128
OP_I_MUL = 132
OP_I_ADD_CARRY = 149
OP_S_MUL_EXTENDED = 152
OP_LOGICAL_AND = 167
OP_U_LESS_THAN = 176
OP_SHIFT_RIGHT_LOGICAL = 194
OP_SHIFT_RIGHT_ARITHMETIC = 195
OP_SHIFT_LEFT_LOGICAL = 196
OP_BITWISE_OR = 197
OP_LOOP_MERGE = 246
OP_SELECTION_MERGE = 247
OP_BRANCH = 249
OP_BRANCH_CONDITIONAL = 250
OP_RETURN = 253


def _inst(opcode: int, *operands: int) -> list[int]:
    word_count = 1 + len(operands)
    return [((word_count & 0xFFFF) << 16) | (opcode & 0xFFFF), *operands]


def _encode_utf8_words(text: str) -> list[int]:
    raw = text.encode("utf-8") + b"\x00"
    while len(raw) % 4 != 0:
        raw += b"\x00"
    return list(struct.unpack(f"<{len(raw) // 4}I", raw))


class SpirvQ16MatmulEmitter:
    """Emits raw uint32 SPIR-V words for C[row, col] = i32((sum_k (i64(A[row, k]) * i64(B[k, col]))) >> q_shift)."""

    def __init__(self, local_size_x: int = 8, local_size_y: int = 8, q_shift: int = 16) -> None:
        if local_size_x <= 0 or local_size_y <= 0:
            raise ValueError("Workgroup local sizes must be positive")
        if not (0 <= q_shift <= 32):
            raise ValueError("q_shift must be in [0, 32]")
        self.local_size_x = local_size_x
        self.local_size_y = local_size_y
        self.q_shift = q_shift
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

        t_i32_pair = self.alloc_id()
        t_u32_pair = self.alloc_id()

        t_rt_arr_i32 = self.alloc_id()
        t_buf_a = self.alloc_id()
        t_buf_b = self.alloc_id()
        t_buf_c = self.alloc_id()
        t_dims_struct = self.alloc_id()

        t_ptr_in_u32_vec3 = self.alloc_id()
        t_ptr_push_dims = self.alloc_id()
        t_ptr_push_u32 = self.alloc_id()
        t_ptr_ssbo_buf_a = self.alloc_id()
        t_ptr_ssbo_buf_b = self.alloc_id()
        t_ptr_ssbo_buf_c = self.alloc_id()
        t_ptr_ssbo_i32 = self.alloc_id()
        t_ptr_fn_u32 = self.alloc_id()

        # --- Constants ---
        u32_consts: dict[int, int] = {}

        def get_u32_const(val: int) -> int:
            if val not in u32_consts:
                u32_consts[val] = self.alloc_id()
            return u32_consts[val]

        c_u32_0 = get_u32_const(0)
        c_u32_1 = get_u32_const(1)
        c_u32_2 = get_u32_const(2)
        c_u32_half = get_u32_const(1 << (self.q_shift - 1)) if self.q_shift >= 1 else 0
        c_u32_shift = get_u32_const(self.q_shift) if 1 <= self.q_shift <= 31 else 0
        c_u32_inv_shift = get_u32_const(32 - self.q_shift) if 1 <= self.q_shift <= 31 else 0

        # --- Global variables ---
        v_gl_invoc_id = self.alloc_id()
        v_push_dims = self.alloc_id()
        v_ssbo_a = self.alloc_id()
        v_ssbo_b = self.alloc_id()
        v_ssbo_c = self.alloc_id()

        # --- Function & Block IDs ---
        fn_main = self.alloc_id()
        b_entry = self.alloc_id()
        b_in_bounds = self.alloc_id()
        b_loop_hdr = self.alloc_id()
        b_loop_cond = self.alloc_id()
        b_loop_body = self.alloc_id()
        b_loop_latch = self.alloc_id()
        b_loop_exit = self.alloc_id()
        b_return = self.alloc_id()

        # --- SSA Local / Loop IDs ---
        v_acc_lo_var = self.alloc_id()
        v_acc_hi_var = self.alloc_id()
        v_k_var = self.alloc_id()
        v_b_idx_var = self.alloc_id()

        gid_vec = self.alloc_id()
        row = self.alloc_id()
        col = self.alloc_id()

        ptr_m = self.alloc_id()
        m_dim = self.alloc_id()
        ptr_k = self.alloc_id()
        k_dim = self.alloc_id()
        ptr_n = self.alloc_id()
        n_dim = self.alloc_id()

        cmp_row = self.alloc_id()
        cmp_col = self.alloc_id()
        in_bounds = self.alloc_id()

        k_cur = self.alloc_id()
        acc_lo_cur = self.alloc_id()
        acc_hi_cur = self.alloc_id()
        cmp_k = self.alloc_id()

        idx_a = self.alloc_id()
        mul_rk = self.alloc_id()
        ptr_a_elem = self.alloc_id()
        a_val = self.alloc_id()

        idx_b = self.alloc_id()
        b_idx_next = self.alloc_id()
        ptr_b_elem = self.alloc_id()
        b_val = self.alloc_id()

        mul_pair = self.alloc_id()
        prod_lo_i32 = self.alloc_id()
        prod_hi_i32 = self.alloc_id()
        prod_lo = self.alloc_id()
        prod_hi = self.alloc_id()
        add_lo_pair = self.alloc_id()
        acc_lo_next = self.alloc_id()
        carry = self.alloc_id()
        hi_tmp = self.alloc_id()
        acc_hi_next = self.alloc_id()
        k_next = self.alloc_id()

        acc_lo_final = self.alloc_id()
        acc_hi_final = self.alloc_id()
        rnd_pair = self.alloc_id() if self.q_shift >= 1 else 0
        rnd_lo = self.alloc_id() if self.q_shift >= 1 else 0
        rnd_carry = self.alloc_id() if self.q_shift >= 1 else 0
        rnd_hi = self.alloc_id() if self.q_shift >= 1 else 0
        lo_part = self.alloc_id() if 1 <= self.q_shift <= 31 else 0
        hi_part = self.alloc_id() if 1 <= self.q_shift <= 31 else 0
        shifted_u32 = self.alloc_id() if 1 <= self.q_shift <= 31 else 0
        shifted = self.alloc_id()
        row_mul_n = self.alloc_id()
        c_idx = self.alloc_id()
        ptr_c_elem = self.alloc_id()

        # Assemble sections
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
            self.local_size_y,
            1,
        )

        decors: list[int] = []
        decors += _inst(OP_DECORATE, v_gl_invoc_id, DECOR_BUILT_IN, BUILT_IN_GLOBAL_INVOCATION_ID)
        decors += _inst(OP_DECORATE, t_rt_arr_i32, DECOR_ARRAY_STRIDE, 4)

        for buf_type in (t_buf_a, t_buf_b, t_buf_c):
            decors += _inst(OP_DECORATE, buf_type, DECOR_BLOCK)
            decors += _inst(OP_MEMBER_DECORATE, buf_type, 0, DECOR_OFFSET, 0)

        decors += _inst(OP_DECORATE, t_dims_struct, DECOR_BLOCK)
        decors += _inst(OP_MEMBER_DECORATE, t_dims_struct, 0, DECOR_OFFSET, 0)
        decors += _inst(OP_MEMBER_DECORATE, t_dims_struct, 1, DECOR_OFFSET, 4)
        decors += _inst(OP_MEMBER_DECORATE, t_dims_struct, 2, DECOR_OFFSET, 8)

        for binding_idx, var_id in enumerate((v_ssbo_a, v_ssbo_b, v_ssbo_c)):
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
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_buf_c, t_rt_arr_i32)
        types_consts_globals += _inst(OP_TYPE_STRUCT, t_dims_struct, t_u32, t_u32, t_u32)

        types_consts_globals += _inst(OP_TYPE_POINTER, t_ptr_in_u32_vec3, STORAGE_CLASS_INPUT, t_u32_vec3)
        types_consts_globals += _inst(OP_TYPE_POINTER, t_ptr_push_dims, STORAGE_CLASS_PUSH_CONSTANT, t_dims_struct)
        types_consts_globals += _inst(OP_TYPE_POINTER, t_ptr_push_u32, STORAGE_CLASS_PUSH_CONSTANT, t_u32)
        types_consts_globals += _inst(OP_TYPE_POINTER, t_ptr_ssbo_buf_a, STORAGE_CLASS_STORAGE_BUFFER, t_buf_a)
        types_consts_globals += _inst(OP_TYPE_POINTER, t_ptr_ssbo_buf_b, STORAGE_CLASS_STORAGE_BUFFER, t_buf_b)
        types_consts_globals += _inst(OP_TYPE_POINTER, t_ptr_ssbo_buf_c, STORAGE_CLASS_STORAGE_BUFFER, t_buf_c)
        types_consts_globals += _inst(OP_TYPE_POINTER, t_ptr_ssbo_i32, STORAGE_CLASS_STORAGE_BUFFER, t_i32)
        types_consts_globals += _inst(OP_TYPE_POINTER, t_ptr_fn_u32, STORAGE_CLASS_FUNCTION, t_u32)

        for const_val, const_id in u32_consts.items():
            types_consts_globals += _inst(OP_CONSTANT, t_u32, const_id, const_val)

        types_consts_globals += _inst(OP_VARIABLE, t_ptr_in_u32_vec3, v_gl_invoc_id, STORAGE_CLASS_INPUT)
        types_consts_globals += _inst(OP_VARIABLE, t_ptr_push_dims, v_push_dims, STORAGE_CLASS_PUSH_CONSTANT)
        types_consts_globals += _inst(OP_VARIABLE, t_ptr_ssbo_buf_a, v_ssbo_a, STORAGE_CLASS_STORAGE_BUFFER)
        types_consts_globals += _inst(OP_VARIABLE, t_ptr_ssbo_buf_b, v_ssbo_b, STORAGE_CLASS_STORAGE_BUFFER)
        types_consts_globals += _inst(OP_VARIABLE, t_ptr_ssbo_buf_c, v_ssbo_c, STORAGE_CLASS_STORAGE_BUFFER)

        # --- Function body ---
        fn_body: list[int] = []
        fn_body += _inst(OP_FUNCTION, t_void, fn_main, 0, t_fn_void)
        fn_body += _inst(OP_LABEL, b_entry)
        fn_body += _inst(OP_VARIABLE, t_ptr_fn_u32, v_acc_lo_var, STORAGE_CLASS_FUNCTION)
        fn_body += _inst(OP_VARIABLE, t_ptr_fn_u32, v_acc_hi_var, STORAGE_CLASS_FUNCTION)
        fn_body += _inst(OP_VARIABLE, t_ptr_fn_u32, v_k_var, STORAGE_CLASS_FUNCTION)
        fn_body += _inst(OP_VARIABLE, t_ptr_fn_u32, v_b_idx_var, STORAGE_CLASS_FUNCTION)

        fn_body += _inst(OP_LOAD, t_u32_vec3, gid_vec, v_gl_invoc_id)
        fn_body += _inst(OP_COMPOSITE_EXTRACT, t_u32, row, gid_vec, 1)  # y -> row (M)
        fn_body += _inst(OP_COMPOSITE_EXTRACT, t_u32, col, gid_vec, 0)  # x -> col (N)

        fn_body += _inst(OP_ACCESS_CHAIN, t_ptr_push_u32, ptr_m, v_push_dims, c_u32_0)
        fn_body += _inst(OP_LOAD, t_u32, m_dim, ptr_m)
        fn_body += _inst(OP_ACCESS_CHAIN, t_ptr_push_u32, ptr_k, v_push_dims, c_u32_1)
        fn_body += _inst(OP_LOAD, t_u32, k_dim, ptr_k)
        fn_body += _inst(OP_ACCESS_CHAIN, t_ptr_push_u32, ptr_n, v_push_dims, c_u32_2)
        fn_body += _inst(OP_LOAD, t_u32, n_dim, ptr_n)

        # row < M && col < N
        fn_body += _inst(OP_U_LESS_THAN, t_bool, cmp_row, row, m_dim)
        fn_body += _inst(OP_U_LESS_THAN, t_bool, cmp_col, col, n_dim)
        fn_body += _inst(OP_LOGICAL_AND, t_bool, in_bounds, cmp_row, cmp_col)
        fn_body += _inst(OP_SELECTION_MERGE, b_return, 0)
        fn_body += _inst(OP_BRANCH_CONDITIONAL, in_bounds, b_in_bounds, b_return)

        # In-bounds setup
        fn_body += _inst(OP_LABEL, b_in_bounds)
        fn_body += _inst(OP_I_MUL, t_u32, mul_rk, row, k_dim)
        fn_body += _inst(OP_STORE, v_acc_lo_var, c_u32_0)
        fn_body += _inst(OP_STORE, v_acc_hi_var, c_u32_0)
        fn_body += _inst(OP_STORE, v_k_var, c_u32_0)
        fn_body += _inst(OP_STORE, v_b_idx_var, col)
        fn_body += _inst(OP_BRANCH, b_loop_hdr)

        # Loop header: OpLoopMerge immediately precedes branch to condition block
        fn_body += _inst(OP_LABEL, b_loop_hdr)
        fn_body += _inst(OP_LOOP_MERGE, b_loop_exit, b_loop_latch, 0)
        fn_body += _inst(OP_BRANCH, b_loop_cond)

        # Loop condition block
        fn_body += _inst(OP_LABEL, b_loop_cond)
        fn_body += _inst(OP_LOAD, t_u32, k_cur, v_k_var)
        fn_body += _inst(OP_LOAD, t_u32, acc_lo_cur, v_acc_lo_var)
        fn_body += _inst(OP_LOAD, t_u32, acc_hi_cur, v_acc_hi_var)
        fn_body += _inst(OP_U_LESS_THAN, t_bool, cmp_k, k_cur, k_dim)
        fn_body += _inst(OP_BRANCH_CONDITIONAL, cmp_k, b_loop_body, b_loop_exit)

        # Loop body: 64-bit Q32.32 multiply-accumulate via OpSMulExtended + OpIAddCarry
        fn_body += _inst(OP_LABEL, b_loop_body)
        fn_body += _inst(OP_I_ADD, t_u32, idx_a, mul_rk, k_cur)
        fn_body += _inst(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, ptr_a_elem, v_ssbo_a, c_u32_0, idx_a)
        fn_body += _inst(OP_LOAD, t_i32, a_val, ptr_a_elem)

        fn_body += _inst(OP_LOAD, t_u32, idx_b, v_b_idx_var)
        fn_body += _inst(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, ptr_b_elem, v_ssbo_b, c_u32_0, idx_b)
        fn_body += _inst(OP_LOAD, t_i32, b_val, ptr_b_elem)

        fn_body += _inst(OP_S_MUL_EXTENDED, t_i32_pair, mul_pair, a_val, b_val)
        fn_body += _inst(OP_COMPOSITE_EXTRACT, t_i32, prod_lo_i32, mul_pair, 0)
        fn_body += _inst(OP_COMPOSITE_EXTRACT, t_i32, prod_hi_i32, mul_pair, 1)
        fn_body += _inst(OP_BITCAST, t_u32, prod_lo, prod_lo_i32)
        fn_body += _inst(OP_BITCAST, t_u32, prod_hi, prod_hi_i32)

        fn_body += _inst(OP_I_ADD_CARRY, t_u32_pair, add_lo_pair, acc_lo_cur, prod_lo)
        fn_body += _inst(OP_COMPOSITE_EXTRACT, t_u32, acc_lo_next, add_lo_pair, 0)
        fn_body += _inst(OP_COMPOSITE_EXTRACT, t_u32, carry, add_lo_pair, 1)
        fn_body += _inst(OP_I_ADD, t_u32, hi_tmp, acc_hi_cur, prod_hi)
        fn_body += _inst(OP_I_ADD, t_u32, acc_hi_next, hi_tmp, carry)

        fn_body += _inst(OP_STORE, v_acc_lo_var, acc_lo_next)
        fn_body += _inst(OP_STORE, v_acc_hi_var, acc_hi_next)
        fn_body += _inst(OP_BRANCH, b_loop_latch)

        # Loop latch: k = k + 1, b_idx = b_idx + N, then jump back to loop header
        fn_body += _inst(OP_LABEL, b_loop_latch)
        fn_body += _inst(OP_I_ADD, t_u32, k_next, k_cur, c_u32_1)
        fn_body += _inst(OP_STORE, v_k_var, k_next)
        fn_body += _inst(OP_I_ADD, t_u32, b_idx_next, idx_b, n_dim)
        fn_body += _inst(OP_STORE, v_b_idx_var, b_idx_next)
        fn_body += _inst(OP_BRANCH, b_loop_hdr)

        # Loop exit: C[row * N + col] = i32(((acc_i64 + half) >> q_shift) & 0xFFFFFFFF)
        fn_body += _inst(OP_LABEL, b_loop_exit)
        fn_body += _inst(OP_LOAD, t_u32, acc_lo_final, v_acc_lo_var)
        fn_body += _inst(OP_LOAD, t_u32, acc_hi_final, v_acc_hi_var)
        if self.q_shift == 0:
            fn_body += _inst(OP_BITCAST, t_i32, shifted, acc_lo_final)
        else:
            fn_body += _inst(OP_I_ADD_CARRY, t_u32_pair, rnd_pair, acc_lo_final, c_u32_half)
            fn_body += _inst(OP_COMPOSITE_EXTRACT, t_u32, rnd_lo, rnd_pair, 0)
            fn_body += _inst(OP_COMPOSITE_EXTRACT, t_u32, rnd_carry, rnd_pair, 1)
            fn_body += _inst(OP_I_ADD, t_u32, rnd_hi, acc_hi_final, rnd_carry)
            if self.q_shift == 32:
                fn_body += _inst(OP_BITCAST, t_i32, shifted, rnd_hi)
            else:
                fn_body += _inst(OP_SHIFT_RIGHT_LOGICAL, t_u32, lo_part, rnd_lo, c_u32_shift)
                fn_body += _inst(OP_SHIFT_LEFT_LOGICAL, t_u32, hi_part, rnd_hi, c_u32_inv_shift)
                fn_body += _inst(OP_BITWISE_OR, t_u32, shifted_u32, lo_part, hi_part)
                fn_body += _inst(OP_BITCAST, t_i32, shifted, shifted_u32)

        fn_body += _inst(OP_I_MUL, t_u32, row_mul_n, row, n_dim)
        fn_body += _inst(OP_I_ADD, t_u32, c_idx, row_mul_n, col)
        fn_body += _inst(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, ptr_c_elem, v_ssbo_c, c_u32_0, c_idx)
        fn_body += _inst(OP_STORE, ptr_c_elem, shifted)
        fn_body += _inst(OP_BRANCH, b_return)

        # Return block
        fn_body += _inst(OP_LABEL, b_return)
        fn_body += _inst(OP_RETURN)
        fn_body += _inst(OP_FUNCTION_END)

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


def emit_q16_matmul_gemv_spv(local_size_x: int = 64, q_shift: int = 16) -> np.ndarray:
    """Emit a 1D workgroup (local_size_x x 1) SPIR-V shader specialized for M=1 decode (GEMV)."""
    return SpirvQ16MatmulEmitter(
        local_size_x=local_size_x,
        local_size_y=1,
        q_shift=q_shift,
    ).emit()


if __name__ == "__main__":
    words = SpirvQ16MatmulEmitter(local_size_x=8, local_size_y=8, q_shift=16).emit()
    print(f"Emitted 2D matmul: {words.size} uint32 words ({words.nbytes} bytes)")
    print("First 8 words (hex):", [hex(int(w)) for w in words[:8]])
    with open("q16_matmul.spv", "wb") as f:
        f.write(words.astype("<u4").tobytes())

    gemv_words = emit_q16_matmul_gemv_spv(local_size_x=64, q_shift=16)
    print(f"Emitted M=1 GEMV : {gemv_words.size} uint32 words ({gemv_words.nbytes} bytes)")
    with open("q16_matmul_gemv.spv", "wb") as f:
        f.write(gemv_words.astype("<u4").tobytes())
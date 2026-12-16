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
OP_U_MUL_EXTENDED = 151

OP_SELECT = 169
OP_U_LESS_THAN = 176
OP_S_LESS_THAN = 177

OP_SHIFT_RIGHT_LOGICAL = 194
OP_SHIFT_LEFT_LOGICAL = 196
OP_BITWISE_OR = 197
OP_BITWISE_AND = 199

OP_SELECTION_MERGE = 247
OP_LABEL = 248
OP_BRANCH = 249
OP_BRANCH_CONDITIONAL = 250
OP_RETURN = 253

Q_SHIFT = 16
Q_ONE = 1 << Q_SHIFT  # 65536
GATE_FRAC_BITS = 24
GATE_ONE = 1 << GATE_FRAC_BITS  # 16777216 (1.0 in Q0.24)
GATE_HALF = 1 << (GATE_FRAC_BITS - 1)  # 0x00800000

# SiLU contract: 513-entry Q0.24 sigmoid LUT on [0, 16.0] (step = 1/32)
SILU_CUTOFF_Q16 = 16 << Q_SHIFT  # 16.0 in Q16.16 (2^20)
SILU_LUT_SIZE = 512
SILU_SUB_BITS = 11  # 2^20 / 512 = 2^11
SILU_SUB_MASK = (1 << SILU_SUB_BITS) - 1
SILU_SUB_HALF = 1 << (SILU_SUB_BITS - 1)

SILU_SIGMOID_LUT_Q24: tuple[int, ...] = tuple(
    int(round((1.0 / (1.0 + math.exp(-(i / 32.0)))) * GATE_ONE))
    for i in range(SILU_LUT_SIZE + 1)
)


def _inst(opcode: int, *operands: int) -> list[int]:
    word_count = 1 + len(operands)
    return [((word_count & 0xFFFF) << 16) | (opcode & 0xFFFF), *operands]


def _encode_utf8_words(text: str) -> list[int]:
    raw = text.encode("utf-8") + b"\x00"
    while len(raw) % 4 != 0:
        raw += b"\x00"
    return list(struct.unpack(f"<{len(raw) // 4}I", raw))


def _emit_symmetric_gated_activation_spv(
    lut_q24: tuple[int, ...],
    cutoff_q16: int,
    sub_bits: int,
    local_size_x: int = 64,
) -> np.ndarray:
    """Emits SPIR-V 1.3 for Y[i] = x * gate(x) where gate(-a) = 1 - gate(a) on [0, cutoff).

    For |x| >= cutoff_q16:
      Y[i] = x if x >= 0 else 0  (exact saturation, no overflow at INT32_MAX/INT32_MIN).
    For |x| < cutoff_q16:
      idx = |x| >> sub_bits, t = |x| & ((1 << sub_bits) - 1)
      gate_pos = LUT[idx] + (((LUT[idx + 1] - LUT[idx]) * t + (1 << (sub_bits - 1))) >> sub_bits)
      gate = gate_pos if x >= 0 else (2^24 - gate_pos)
      mag = round_half_up((|x| * gate) >> 24)
      Y[i] = -mag if x < 0 else mag
    """
    if local_size_x <= 0:
        raise ValueError("Workgroup local_size_x must be positive")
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

    t_rt_arr_i32 = alloc_id()
    t_buf_x = alloc_id()
    t_buf_y = alloc_id()
    t_dims_struct = alloc_id()

    t_ptr_in_u32_vec3 = alloc_id()
    t_ptr_push_dims = alloc_id()
    t_ptr_push_u32 = alloc_id()
    t_ptr_ssbo_buf_x = alloc_id()
    t_ptr_ssbo_buf_y = alloc_id()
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
    c_u32_24 = get_u32_const(GATE_FRAC_BITS)
    c_u32_gate_one = get_u32_const(GATE_ONE)
    c_u32_gate_half = get_u32_const(GATE_HALF)
    c_u32_cutoff = get_u32_const(cutoff_q16)
    c_u32_sub_bits = get_u32_const(sub_bits)
    c_u32_sub_mask = get_u32_const((1 << sub_bits) - 1)
    c_u32_sub_half = get_u32_const(1 << (sub_bits - 1))
    c_u32_lut_len = get_u32_const(len(lut_q24))
    lut_const_ids = [get_u32_const(v) for v in lut_q24]
    c_i32_0 = alloc_id()

    t_lut_arr = alloc_id()
    t_ptr_priv_lut = alloc_id()
    c_lut_composite = alloc_id()

    v_gl_invoc_id = alloc_id()
    v_push_dims = alloc_id()
    v_ssbo_x = alloc_id()
    v_ssbo_y = alloc_id()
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
    x_u32 = emit_res(OP_BITCAST, t_u32, x_val)
    is_neg = emit_res(OP_S_LESS_THAN, t_bool, x_val, c_i32_0)
    neg_x_u32 = emit_res(OP_I_SUB, t_u32, c_u32_0, x_u32)
    abs_x = emit_res(OP_SELECT, t_u32, is_neg, neg_x_u32, x_u32)

    in_lut_range = emit_res(OP_U_LESS_THAN, t_bool, abs_x, c_u32_cutoff)
    emit_op(OP_SELECTION_MERGE, b_store, 0)
    emit_op(OP_BRANCH_CONDITIONAL, in_lut_range, b_lut_branch, b_sat_branch)

    # Branch 1: |x| < cutoff -> LUT + linear interpolation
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
    gate_pos = emit_res(OP_I_ADD, t_u32, y0, delta_y)
    gate_neg = emit_res(OP_I_SUB, t_u32, c_u32_gate_one, gate_pos)
    gate_q24 = emit_res(OP_SELECT, t_u32, is_neg, gate_neg, gate_pos)

    prod_pair = emit_res(OP_U_MUL_EXTENDED, t_u32_pair, abs_x, gate_q24)
    p_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, prod_pair, 0)
    p_hi = emit_res(OP_COMPOSITE_EXTRACT, t_u32, prod_pair, 1)

    rnd_pair = emit_res(OP_I_ADD_CARRY, t_u32_pair, p_lo, c_u32_gate_half)
    r_lo = emit_res(OP_COMPOSITE_EXTRACT, t_u32, rnd_pair, 0)
    r_c = emit_res(OP_COMPOSITE_EXTRACT, t_u32, rnd_pair, 1)
    r_hi = emit_res(OP_I_ADD, t_u32, p_hi, r_c)

    lo_part = emit_res(OP_SHIFT_RIGHT_LOGICAL, t_u32, r_lo, c_u32_24)
    hi_part = emit_res(OP_SHIFT_LEFT_LOGICAL, t_u32, r_hi, c_u32_8)
    mag_q16 = emit_res(OP_BITWISE_OR, t_u32, lo_part, hi_part)

    neg_mag = emit_res(OP_I_SUB, t_u32, c_u32_0, mag_q16)
    res_u32 = emit_res(OP_SELECT, t_u32, is_neg, neg_mag, mag_q16)
    res_i32 = emit_res(OP_BITCAST, t_i32, res_u32)
    emit_op(OP_STORE, v_out_i32, res_i32)
    emit_op(OP_BRANCH, b_store)

    # Branch 2: |x| >= cutoff -> exact x if x >= 0 else 0
    emit_op(OP_LABEL, b_sat_branch)
    sat_i32 = emit_res(OP_SELECT, t_i32, is_neg, c_i32_0, x_val)
    emit_op(OP_STORE, v_out_i32, sat_i32)
    emit_op(OP_BRANCH, b_store)

    emit_op(OP_LABEL, b_store)
    out_val = emit_res(OP_LOAD, t_i32, v_out_i32)
    ptr_y = emit_res(OP_ACCESS_CHAIN, t_ptr_ssbo_i32, v_ssbo_y, c_u32_0, idx)
    emit_op(OP_STORE, ptr_y, out_val)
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
        OP_EXECUTION_MODE, fn_main, EXEC_MODE_LOCAL_SIZE, local_size_x, 1, 1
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
        OP_TYPE_POINTER, t_ptr_ssbo_buf_y, STORAGE_CLASS_STORAGE_BUFFER, t_buf_y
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
    header = [SPIRV_MAGIC, SPIRV_VERSION_1_3, 0, next_id, 0]
    return np.asarray(header + body, dtype=np.uint32)


class SpirvQ16SiluEmitter:
    """Emits raw uint32 SPIR-V words for deterministic Q16.16 SiLU(x) = x * sigmoid(x)."""

    def __init__(self, local_size_x: int = 64) -> None:
        if local_size_x <= 0:
            raise ValueError("Workgroup local_size_x must be positive")
        self.local_size_x = int(local_size_x)

    def emit(self) -> np.ndarray:
        return _emit_symmetric_gated_activation_spv(
            lut_q24=SILU_SIGMOID_LUT_Q24,
            cutoff_q16=SILU_CUTOFF_Q16,
            sub_bits=SILU_SUB_BITS,
            local_size_x=self.local_size_x,
        )


if __name__ == "__main__":
    words = SpirvQ16SiluEmitter(local_size_x=64).emit()
    print(f"Emitted {words.size} uint32 words ({words.nbytes} bytes)")
    with open("q16_silu.spv", "wb") as f:
        f.write(words.astype("<u4").tobytes())

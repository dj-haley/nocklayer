from __future__ import annotations

import argparse
import hashlib
import time
import numpy as np

from emit_q16_matmul_spv import SpirvQ16MatmulEmitter
from nock_matmul_jet import (
    JET_TAG_MATMUL,
    NockArena,
    NockEvaluator,
    _pack_i32_array,
    _unpack_i32_atom,
    make_matmul_jet,
)
from vk_matmul_runner import enumerate_gpus

Q_SHIFT = 16
Q_ONE = 1 << Q_SHIFT


def _wrap_i32_arr(arr: np.ndarray) -> np.ndarray:
    u32 = np.asarray(arr, dtype=np.int64) & 0xFFFFFFFF
    return u32.astype("<u4").view("<i4")


def _q16_add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _wrap_i32_arr(np.asarray(a, dtype=np.int64) + np.asarray(b, dtype=np.int64))


def _q16_relu(a: np.ndarray) -> np.ndarray:
    a_i32 = np.asarray(a, dtype="<i4")
    return np.where(a_i32 > 0, a_i32, np.int32(0)).astype("<i4")


def _q16_rshift(a: np.ndarray, shift: int) -> np.ndarray:
    a_i64 = np.asarray(a, dtype="<i4").astype(np.int64)
    return _wrap_i32_arr(a_i64 >> shift)


def _tensor_hash(arr: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(arr, dtype="<i4").tobytes()).hexdigest()


def nock_q16_matmul(
    arena: NockArena,
    ev: NockEvaluator,
    a: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    a_i32 = np.asarray(a, dtype="<i4")
    b_i32 = np.asarray(b, dtype="<i4")
    m, k = a_i32.shape
    k2, n = b_i32.shape
    if k != k2:
        raise ValueError(f"Inner dimensions mismatch: ({m}, {k}) vs ({k2}, {n})")

    a_atom_ref = _pack_i32_array(arena, a_i32)
    b_atom_ref = _pack_i32_array(arena, b_i32)

    m_ref = arena.atom_from_int(m)
    k_ref = arena.atom_from_int(k)
    n_ref = arena.atom_from_int(n)

    ab_cell = arena.cell(a_atom_ref, b_atom_ref)
    n_ab = arena.cell(n_ref, ab_cell)
    k_n_ab = arena.cell(k_ref, n_ab)
    arg_noun = arena.cell(m_ref, k_n_ab)

    formula_noun = [11, [JET_TAG_MATMUL, [0, 1]], [1, 0]]
    out_ref = ev.tar(arg_noun, arena.from_py(formula_noun))
    return _unpack_i32_atom(arena, out_ref, m * n).reshape((m, n))


def build_tiny_weights(
    vocab_size: int = 16,
    seq_len: int = 4,
    d_model: int = 8,
    d_ff: int = 16,
    seed: int = 1337,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    def rand_q16(shape: tuple[int, ...], scale: float = 0.25) -> np.ndarray:
        vals = rng.uniform(-scale, scale, size=shape)
        return np.round(vals * Q_ONE).astype("<i4")

    causal_float = np.tril(np.ones((seq_len, seq_len), dtype=np.float64))
    causal_mask = np.round(causal_float * Q_ONE).astype("<i4")

    return {
        "tok_emb": rand_q16((vocab_size, d_model), scale=0.5),
        "pos_emb": rand_q16((seq_len, d_model), scale=0.25),
        "wq": rand_q16((d_model, d_model), scale=0.25),
        "wk": rand_q16((d_model, d_model), scale=0.25),
        "wv": rand_q16((d_model, d_model), scale=0.25),
        "wo": rand_q16((d_model, d_model), scale=0.25),
        "causal_mask": causal_mask,
        "w1": rand_q16((d_model, d_ff), scale=0.25),
        "w2": rand_q16((d_ff, d_model), scale=0.25),
        "w_vocab": rand_q16((d_model, vocab_size), scale=0.25),
    }


def forward_1block_decoder_traced(
    tokens: list[int],
    weights: dict[str, np.ndarray],
    device_idx: int | None,
    spv_words: np.ndarray | None,
) -> tuple[np.ndarray, dict[str, str]]:
    seq_len = len(tokens)
    tok_emb = weights["tok_emb"]
    pos_emb = weights["pos_emb"]
    if seq_len != pos_emb.shape[0]:
        raise ValueError(f"Expected {pos_emb.shape[0]} tokens, got {seq_len}")

    step_hashes: dict[str, str] = {}
    arena = NockArena()
    ev = NockEvaluator(arena)
    jet_fn = make_matmul_jet(
        device_idx=device_idx,
        spv_words=spv_words,
        local_size_x=8,
        local_size_y=8,
        q_shift=Q_SHIFT,
    )
    ev.register_jet(JET_TAG_MATMUL, jet_fn)

    try:
        hidden = np.zeros_like(pos_emb)
        for pos, tid in enumerate(tokens):
            if tid < 0 or tid >= tok_emb.shape[0]:
                raise IndexError(f"Token id {tid} out of range for vocab {tok_emb.shape[0]}")
            hidden[pos] = _q16_add(tok_emb[tid], pos_emb[pos])
        step_hashes["01_emb"] = _tensor_hash(hidden)

        q = nock_q16_matmul(arena, ev, hidden, weights["wq"])
        step_hashes["02_q"] = _tensor_hash(q)

        k = nock_q16_matmul(arena, ev, hidden, weights["wk"])
        step_hashes["03_k"] = _tensor_hash(k)

        v = nock_q16_matmul(arena, ev, hidden, weights["wv"])
        step_hashes["04_v"] = _tensor_hash(v)

        scores = nock_q16_matmul(arena, ev, q, k.T)
        step_hashes["05_scores"] = _tensor_hash(scores)

        masked_scores = _wrap_i32_arr(
            (scores.astype(np.int64) * weights["causal_mask"].astype(np.int64))
            >> (Q_SHIFT + 2)
        )
        step_hashes["06_masked_scores"] = _tensor_hash(masked_scores)

        attn_out = nock_q16_matmul(arena, ev, masked_scores, v)
        step_hashes["07_attn_out"] = _tensor_hash(attn_out)

        proj_attn = nock_q16_matmul(arena, ev, attn_out, weights["wo"])
        step_hashes["08_proj_attn"] = _tensor_hash(proj_attn)

        hidden = _q16_add(hidden, proj_attn)
        step_hashes["09_hidden_post_attn"] = _tensor_hash(hidden)

        ff_pre = nock_q16_matmul(arena, ev, hidden, weights["w1"])
        step_hashes["10_ff_pre"] = _tensor_hash(ff_pre)

        ff_h = _q16_relu(ff_pre)
        step_hashes["11_ff_relu"] = _tensor_hash(ff_h)

        ff_out = nock_q16_matmul(arena, ev, ff_h, weights["w2"])
        step_hashes["12_ff_out"] = _tensor_hash(ff_out)

        hidden = _q16_add(hidden, ff_out)
        step_hashes["13_hidden_post_mlp"] = _tensor_hash(hidden)

        logits = nock_q16_matmul(arena, ev, hidden, weights["w_vocab"])
        step_hashes["14_logits"] = _tensor_hash(logits)

        return np.asarray(logits, dtype="<i4"), step_hashes
    finally:
        vk_ctx = getattr(jet_fn, "vk_ctx", None)
        if vk_ctx is not None:
            vk_ctx.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Trace intermediate tensor SHA-256 hashes across CPU and Vulkan GPUs."
    )
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=[1, 4, 2, 7],
        help="Input token IDs.",
    )
    args = parser.parse_args()

    gpus = enumerate_gpus()
    print("Detected Vulkan GPUs:", gpus)

    spv_words = (
        SpirvQ16MatmulEmitter(local_size_x=8, local_size_y=8, q_shift=Q_SHIFT).emit()
        if gpus
        else None
    )
    weights = build_tiny_weights(
        vocab_size=16,
        seq_len=len(args.tokens),
        d_model=8,
        d_ff=16,
    )

    targets: list[tuple[str, int | None]] = [("CPU (Q16.16 ref)", None)] + [
        (f"GPU {int(g['index'])} ({g['name']})", int(g["index"])) for g in gpus
    ]

    all_traces: dict[str, dict[str, str]] = {}
    print(f"\n=== Tracing 1-Block Decoder Steps (tokens={args.tokens}) ===")
    for name, dev_idx in targets:
        t0 = time.perf_counter()
        _, trace = forward_1block_decoder_traced(
            tokens=args.tokens,
            weights=weights,
            device_idx=dev_idx,
            spv_words=spv_words,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        all_traces[name] = trace
        print(f"  Completed {name:<38} in {dt_ms:7.2f} ms")

    step_names = list(next(iter(all_traces.values())).keys())
    first_mismatch: str | None = None
    print("\n=== Step-by-Step Parity ===")
    for step in step_names:
        step_map = {t_name: all_traces[t_name][step] for t_name, _ in targets}
        ok = len(set(step_map.values())) == 1
        status = "OK" if ok else "MISMATCH"
        print(f"  {step:<22} | {status}")
        if not ok and first_mismatch is None:
            first_mismatch = step
            for t_name, h in step_map.items():
                print(f"      {t_name:<38}: {h}")

    if first_mismatch is not None:
        raise AssertionError(f"First divergence occurred at step '{first_mismatch}'")
    print("\nAll steps matched bit-for-bit across all targets!")


if __name__ == "__main__":
    main()
import hashlib
import numpy as np

Q_SHIFT = 16
Q_ONE = 1 << Q_SHIFT  # 65536 in Q16.16


def _wrap_i32_arr(arr: np.ndarray) -> np.ndarray:
    u32 = np.asarray(arr, dtype=np.int64) & 0xFFFFFFFF
    return u32.astype("<u4").view("<i4")


def _wrap_i64(val: int) -> int:
    val &= 0xFFFFFFFFFFFFFFFF
    return val - (1 << 64) if (val & (1 << 63)) else val


def _q16_add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _wrap_i32_arr(np.asarray(a, dtype=np.int64) + np.asarray(b, dtype=np.int64))


# 1. Boundary conversion (floats -> Q16.16 int32, and back for debug)
def to_q16(arr: np.ndarray) -> np.ndarray:
    return _wrap_i32_arr(np.rint(np.asarray(arr, dtype=np.float64) * Q_ONE).astype(np.int64))


def from_q16(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=np.float64) / Q_ONE


# 2. Future %matmul jet target: [M, K] @ [K, N] -> [M, N] in Q16.16 (<i4)
def q16_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # Explicit nested loop keeps reduction order strictly deterministic
    # and mirrors how the SPIR-V integer compute shader accumulates Q32.32 products.
    a_i32 = np.asarray(a, dtype="<i4")
    b_i32 = np.asarray(b, dtype="<i4")
    m, k_dim = a_i32.shape
    k2, n = b_i32.shape
    assert k_dim == k2, f"Shape mismatch: {a_i32.shape} vs {b_i32.shape}"

    out = np.zeros((m, n), dtype="<i4")
    for i in range(m):
        for j in range(n):
            acc = 0
            for k in range(k_dim):
                acc = _wrap_i64(acc + int(a_i32[i, k]) * int(b_i32[k, j]))
            # Round-half-up shift right by 16 brings Q32.32 sum back to Q16.16, wrapped to <i4
            acc_rnd = _wrap_i64(acc + (1 << (Q_SHIFT - 1)))
            shifted = (acc_rnd >> Q_SHIFT) & 0xFFFFFFFF
            out[i, j] = np.uint32(shifted).view("<i4")
    return out


# 3. Token + positional embedding lookup: [seq_len, d_model]
def embed_tokens_and_pos(
    token_ids: list[int], wte: np.ndarray, wpe: np.ndarray
) -> np.ndarray:
    seq_len = len(token_ids)
    assert seq_len <= wpe.shape[0], "Sequence exceeds positional table length"

    x = np.zeros((seq_len, wte.shape[1]), dtype="<i4")
    for pos, tok_id in enumerate(token_ids):
        assert 0 <= tok_id < wte.shape[0], f"Token ID out of range: {tok_id}"
        x[pos] = _q16_add(wte[tok_id], wpe[pos])
    return x


# 4. Causal self-attention in fixed-point
def causal_self_attention(
    x: np.ndarray,
    wq: np.ndarray,
    wk: np.ndarray,
    wv: np.ndarray,
    wo: np.ndarray,
) -> np.ndarray:
    seq_len, d_model = x.shape

    q = q16_matmul(x, wq)  # [seq_len, d_model]
    k = q16_matmul(x, wk)  # [seq_len, d_model]
    v = q16_matmul(x, wv)  # [seq_len, d_model]

    # Raw attention scores: q @ k^T, scaled back to Q16.16 (<i4)
    scores = np.zeros((seq_len, seq_len), dtype="<i4")
    neg_inf_q16 = np.int32(-1000 * Q_ONE)

    for i in range(seq_len):
        for j in range(seq_len):
            if j > i:
                scores[i, j] = neg_inf_q16
            else:
                dot = 0
                for d in range(d_model):
                    dot = _wrap_i64(dot + int(q[i, d]) * int(k[j, d]))
                dot_rnd = _wrap_i64(dot + (1 << (Q_SHIFT - 1)))
                shifted = (dot_rnd >> Q_SHIFT) & 0xFFFFFFFF
                scores[i, j] = np.uint32(shifted).view("<i4")

    # Simple deterministic non-negative weights via shifted ReLU + row sum
    # (avoids float exp/division drift in the v1 prototype)
    weights = np.zeros((seq_len, seq_len), dtype="<i4")
    for i in range(seq_len):
        row = np.maximum(scores[i, : i + 1].astype(np.int64) + Q_ONE, np.int64(0))
        row_sum = int(np.sum(row, dtype=np.int64))
        if row_sum == 0:
            # Uniform fallback over causal positions [0..i]
            weights[i, i] = np.int32(Q_ONE)
        else:
            for j in range(i + 1):
                w_val = (int(row[j]) * Q_ONE) // row_sum
                weights[i, j] = np.uint32(w_val & 0xFFFFFFFF).view("<i4")

    # Context = weights @ v (already in Q16.16 since weights are Q16.16 fractions)
    ctx = q16_matmul(weights, v)
    return q16_matmul(ctx, wo)


# 5. Feed-forward (MLP) block with ReLU
def mlp_block(x: np.ndarray, w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    hidden = q16_matmul(x, w1)
    hidden_relu = np.maximum(hidden, np.int32(0)).astype("<i4")
    return q16_matmul(hidden_relu, w2)


# 6. Single decoder block with residual connections
def decoder_block(x: np.ndarray, params: dict[str, np.ndarray]) -> np.ndarray:
    attn_out = causal_self_attention(
        x,
        params["wq"],
        params["wk"],
        params["wv"],
        params["wo"],
    )
    x = _q16_add(x, attn_out)

    mlp_out = mlp_block(x, params["w1"], params["w2"])
    x = _q16_add(x, mlp_out)
    return x


# 7. Full forward pass + SHA-256 hash of raw fixed-point output bytes
def forward_and_hash(
    token_ids: list[int], params: dict[str, np.ndarray]
) -> tuple[np.ndarray, str]:
    x = embed_tokens_and_pos(token_ids, params["wte"], params["wpe"])
    x = decoder_block(x, params)
    logits = q16_matmul(x, params["w_out"])  # [seq_len, vocab_size]

    # Little-endian int32 bytes for stable cross-platform / cross-GPU hashing
    raw_bytes = logits.astype("<i4").tobytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    return logits, digest


def main() -> None:
    rng = np.random.default_rng(42)

    vocab_size = 8
    seq_len = 4
    d_model = 4
    d_ff = 8

    # Author weights/embeddings as small floats, then convert to Q16.16 upfront
    scale = 0.25
    params = {
        "wte": to_q16(rng.normal(0.0, scale, size=(vocab_size, d_model))),
        "wpe": to_q16(rng.normal(0.0, scale, size=(seq_len, d_model))),
        "wq": to_q16(rng.normal(0.0, scale, size=(d_model, d_model))),
        "wk": to_q16(rng.normal(0.0, scale, size=(d_model, d_model))),
        "wv": to_q16(rng.normal(0.0, scale, size=(d_model, d_model))),
        "wo": to_q16(rng.normal(0.0, scale, size=(d_model, d_model))),
        "w1": to_q16(rng.normal(0.0, scale, size=(d_model, d_ff))),
        "w2": to_q16(rng.normal(0.0, scale, size=(d_ff, d_model))),
        "w_out": to_q16(rng.normal(0.0, scale, size=(d_model, vocab_size))),
    }

    token_ids = [1, 3, 5, 2]
    logits, digest = forward_and_hash(token_ids, params)

    print("Logits shape:", logits.shape)
    print("SHA-256 hash:", digest)
    print("Logits (float view):\n", np.round(from_q16(logits), 4))


if __name__ == "__main__":
    main()
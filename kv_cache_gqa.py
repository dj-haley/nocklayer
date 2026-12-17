from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any
import numpy as np

from decoder_1block_parity import quantize_q16
from emit_q16_rmsnorm_spv import DEFAULT_EPS_Q32
from emit_q16_rope_spv import build_rope_tables_q24


@dataclass(frozen=True)
class DecoderConfig:
    """Hyperparameters for a multi-layer pre-norm GQA transformer decoder."""

    vocab_size: int = 32
    num_layers: int = 3
    d_model: int = 32
    n_heads: int = 4
    n_kv_heads: int = 2
    head_dim: int = 8
    d_ff: int = 64
    max_seq_len: int = 128
    mlp_act: str = "silu"
    eps_q32: int = DEFAULT_EPS_Q32
    rope_theta: float = 10000.0
    rope_layout: str = "adjacent"
    tie_word_embeddings: bool = False

    @property
    def group_size(self) -> int:
        return self.n_heads // self.n_kv_heads

    @property
    def q_dim(self) -> int:
        return self.n_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def inv_sqrt_head_dim_q16(self) -> int:
        """Exact pure-integer Q16.16 round(65536 / sqrt(head_dim)) with zero float ops."""
        q_one = 1 << 16
        target_sq = q_one * q_one
        k = math.isqrt(target_sq // self.head_dim)
        if (2 * k + 1) * (2 * k + 1) * self.head_dim <= 4 * target_sq:
            k += 1
        return k

    def validate(self) -> None:
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {self.num_layers}")
        if self.n_heads <= 0 or self.n_kv_heads <= 0:
            raise ValueError("n_heads and n_kv_heads must be positive")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.head_dim <= 0 or self.head_dim % 2 != 0:
            raise ValueError(f"head_dim must be positive and even for RoPE, got {self.head_dim}")
        if self.mlp_act not in ("silu", "gelu"):
            raise ValueError(f"Unsupported mlp_act: {self.mlp_act!r}")
        if self.rope_theta <= 0.0:
            raise ValueError(f"rope_theta must be positive, got {self.rope_theta}")
        if self.rope_layout not in ("adjacent", "half_split"):
            raise ValueError(
                f"Unsupported rope_layout: {self.rope_layout!r} (expected 'adjacent' or 'half_split')"
            )


class KVCache:
    """Per-layer K and V cache of shape (n_kv_heads, cached_len, head_dim) with position tracking."""

    def __init__(self, num_layers: int, dtype: Any = "<i4") -> None:
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        self.num_layers = int(num_layers)
        self.dtype = dtype
        self.k: list[np.ndarray | None] = [None] * self.num_layers
        self.v: list[np.ndarray | None] = [None] * self.num_layers

    @property
    def seq_len(self) -> int:
        return 0 if self.k[0] is None else int(self.k[0].shape[1])

    @property
    def next_pos_offset(self) -> int:
        return self.seq_len

    def reset(self) -> None:
        for i in range(self.num_layers):
            self.k[i] = None
            self.v[i] = None

    def get(self, layer_idx: int) -> tuple[np.ndarray | None, np.ndarray | None]:
        return self.k[layer_idx], self.v[layer_idx]

    def slice(
        self, layer_idx: int, start: int = 0, end: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        k_arr = self.k[layer_idx]
        v_arr = self.v[layer_idx]
        if k_arr is None or v_arr is None:
            raise ValueError(f"Layer {layer_idx} KV cache is empty")
        return (
            np.ascontiguousarray(k_arr[:, start:end, :], dtype=self.dtype),
            np.ascontiguousarray(v_arr[:, start:end, :], dtype=self.dtype),
        )

    def append(
        self, layer_idx: int, k_new: np.ndarray, v_new: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        k_c = np.ascontiguousarray(k_new, dtype=self.dtype)
        v_c = np.ascontiguousarray(v_new, dtype=self.dtype)
        if self.k[layer_idx] is None:
            self.k[layer_idx] = k_c
            self.v[layer_idx] = v_c
        else:
            self.k[layer_idx] = np.ascontiguousarray(
                np.concatenate([self.k[layer_idx], k_c], axis=1), dtype=self.dtype
            )
            self.v[layer_idx] = np.ascontiguousarray(
                np.concatenate([self.v[layer_idx], v_c], axis=1), dtype=self.dtype
            )
        return self.k[layer_idx], self.v[layer_idx]  # type: ignore[return-value]

    def sha256(self) -> str:
        h = hashlib.sha256()
        for layer_idx in range(self.num_layers):
            k_arr = self.k[layer_idx]
            v_arr = self.v[layer_idx]
            if k_arr is not None:
                h.update(np.ascontiguousarray(k_arr, dtype="<i4").tobytes())
            if v_arr is not None:
                h.update(np.ascontiguousarray(v_arr, dtype="<i4").tobytes())
        return h.hexdigest()


def kv_head_for_query(q_head: int, n_heads: int, n_kv_heads: int) -> int:
    """Maps query head index `q_head` in [0, n_heads) to its GQA KV head index."""
    group_size = n_heads // n_kv_heads
    return q_head // group_size


def expand_kv_heads(kv_tensor: np.ndarray, n_heads: int) -> np.ndarray:
    """Expands (n_kv_heads, seq_len, head_dim) -> (n_heads, seq_len, head_dim) for GQA."""
    n_kv_heads = int(kv_tensor.shape[0])
    if n_heads == n_kv_heads:
        return kv_tensor
    if n_heads % n_kv_heads != 0:
        raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")
    group_size = n_heads // n_kv_heads
    return np.ascontiguousarray(np.repeat(kv_tensor, group_size, axis=0))


def reshape_to_heads(flat: np.ndarray, seq_len: int, n_heads: int, head_dim: int) -> np.ndarray:
    """Reshapes (seq_len, n_heads * head_dim) -> contiguous (n_heads, seq_len, head_dim)."""
    return np.ascontiguousarray(flat.reshape(seq_len, n_heads, head_dim).transpose(1, 0, 2))


def reshape_from_heads(mh: np.ndarray, seq_len: int) -> np.ndarray:
    """Reshapes (n_heads, seq_len, head_dim) -> contiguous (seq_len, n_heads * head_dim)."""
    n_heads, _, head_dim = mh.shape
    return np.ascontiguousarray(mh.transpose(1, 0, 2).reshape(seq_len, n_heads * head_dim))


def build_causal_mask(q_len: int, kv_len: int, pos_offset: int) -> np.ndarray:
    """Boolean mask True where key position > query absolute position."""
    q_pos = (np.arange(q_len) + pos_offset)[:, None]
    k_pos = np.arange(kv_len)[None, :]
    return k_pos > q_pos


def build_multilayer_gqa_weights(
    cfg: DecoderConfig,
    seed: int = 2026,
    *,
    with_qkv_bias: bool = False,
) -> dict[str, Any]:
    """Generates deterministic Q16.16 weights and Q7.24 RoPE tables for a multi-layer GQA decoder."""
    cfg.validate()
    rng = np.random.default_rng(seed)

    proj_std = 1.0 / math.sqrt(cfg.d_model)
    o_std = 1.0 / math.sqrt(cfg.q_dim)
    ff_std = 1.0 / math.sqrt(cfg.d_ff)
    resid_scale = 1.0 / math.sqrt(2.0 * cfg.num_layers)

    def rand_q16(shape: tuple[int, ...], std: float) -> np.ndarray:
        return quantize_q16(rng.normal(0.0, std, size=shape))

    cos_q24, sin_q24 = build_rope_tables_q24(
        cfg.max_seq_len, cfg.head_dim, base=cfg.rope_theta
    )

    layers: list[dict[str, np.ndarray]] = []
    for _ in range(cfg.num_layers):
        lw: dict[str, np.ndarray] = {
            "attn_norm_g": quantize_q16(rng.uniform(0.85, 1.15, size=(cfg.d_model,))),
            "wq": rand_q16((cfg.d_model, cfg.q_dim), std=proj_std),
            "wk": rand_q16((cfg.d_model, cfg.kv_dim), std=proj_std),
            "wv": rand_q16((cfg.d_model, cfg.kv_dim), std=proj_std),
            "wo": rand_q16((cfg.q_dim, cfg.d_model), std=o_std * resid_scale),
            "mlp_norm_g": quantize_q16(rng.uniform(0.85, 1.15, size=(cfg.d_model,))),
            "w_gate": rand_q16((cfg.d_model, cfg.d_ff), std=proj_std),
            "w_up": rand_q16((cfg.d_model, cfg.d_ff), std=proj_std),
            "w_down": rand_q16((cfg.d_ff, cfg.d_model), std=ff_std * resid_scale),
        }
        if with_qkv_bias:
            lw["bq"] = rand_q16((cfg.q_dim,), std=0.05)
            lw["bk"] = rand_q16((cfg.kv_dim,), std=0.05)
            lw["bv"] = rand_q16((cfg.kv_dim,), std=0.05)
        layers.append(lw)

    weights: dict[str, Any] = {
        "tok_emb": rand_q16((cfg.vocab_size, cfg.d_model), std=0.5),
        "layers": layers,
        "final_norm_g": quantize_q16(rng.uniform(0.85, 1.15, size=(cfg.d_model,))),
        "cos_q24": cos_q24,
        "sin_q24": sin_q24,
    }
    if not cfg.tie_word_embeddings:
        weights["w_vocab"] = rand_q16((cfg.d_model, cfg.vocab_size), std=proj_std)
    return weights


__all__ = [
    "DecoderConfig",
    "KVCache",
    "build_causal_mask",
    "build_multilayer_gqa_weights",
    "expand_kv_heads",
    "kv_head_for_query",
    "reshape_from_heads",
    "reshape_to_heads",
]

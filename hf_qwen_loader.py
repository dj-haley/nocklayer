from __future__ import annotations

import json
import mmap
from pathlib import Path
import struct
from typing import Any
import numpy as np
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

from emit_q16_rope_spv import build_rope_tables_q24
from kv_cache_gqa import DecoderConfig

Q_ONE = 1 << 16  # 65536
Q16_MIN_INT = -0x80000000
Q16_MAX_INT = 0x7FFFFFFF


def resolve_checkpoint_dir(model_ref: str) -> Path:
    """Returns a local checkpoint directory, downloading via huggingface_hub if needed."""
    local_path = Path(model_ref).expanduser()
    if local_path.is_dir():
        return local_path
    cached = snapshot_download(
        repo_id=model_ref,
        allow_patterns=[
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "*.safetensors",
            "model.safetensors.index.json",
        ],
    )
    return Path(cached)


def parse_hf_config(
    ckpt_dir: Path,
    *,
    max_seq_len: int = 256,
    max_layers: int | None = None,
) -> tuple[DecoderConfig, list[int]]:
    """Parses HuggingFace config.json (+ optional generation_config.json) into DecoderConfig & EOS IDs."""
    cfg_json = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))

    total_layers = int(cfg_json["num_hidden_layers"])
    num_layers = total_layers if max_layers is None else min(total_layers, int(max_layers))
    d_model = int(cfg_json["hidden_size"])
    n_heads = int(cfg_json["num_attention_heads"])
    n_kv_heads = int(cfg_json.get("num_key_value_heads", n_heads))
    head_dim = int(cfg_json.get("head_dim", d_model // n_heads))
    d_ff = int(cfg_json["intermediate_size"])
    vocab_size = int(cfg_json["vocab_size"])

    hidden_act = str(cfg_json.get("hidden_act", "silu")).lower()
    mlp_act = "gelu" if "gelu" in hidden_act else "silu"

    rope_theta = float(cfg_json.get("rope_theta", 10000.0))
    tie_word_embeddings = bool(cfg_json.get("tie_word_embeddings", False))
    rms_norm_eps = float(cfg_json.get("rms_norm_eps", 1e-6))
    eps_q32 = max(1, int(round(rms_norm_eps * float(1 << 32))))

    cfg = DecoderConfig(
        vocab_size=vocab_size,
        num_layers=num_layers,
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        d_ff=d_ff,
        max_seq_len=int(max_seq_len),
        mlp_act=mlp_act,
        eps_q32=eps_q32,
        rope_theta=rope_theta,
        rope_layout="half_split",
        tie_word_embeddings=tie_word_embeddings,
    )
    cfg.validate()

    # Collect EOS token IDs from config.json and generation_config.json
    eos_ids: list[int] = []

    def _add_eos(val: Any) -> None:
        if isinstance(val, int):
            if val not in eos_ids:
                eos_ids.append(val)
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, int) and item not in eos_ids:
                    eos_ids.append(item)

    _add_eos(cfg_json.get("eos_token_id"))
    gen_cfg_path = ckpt_dir / "generation_config.json"
    if gen_cfg_path.is_file():
        gen_cfg = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
        _add_eos(gen_cfg.get("eos_token_id"))

    return cfg, eos_ids


class _SafetensorsReader:
    """Zero-torch, low-memory mmap safetensors reader supporting BF16, F16, and F32."""

    def __init__(self, ckpt_dir: Path) -> None:
        self.ckpt_dir = ckpt_dir
        self._files: dict[str, tuple[Any, mmap.mmap, int, dict[str, Any]]] = {}
        self._weight_map: dict[str, str] = {}

        index_path = ckpt_dir / "model.safetensors.index.json"
        single_path = ckpt_dir / "model.safetensors"
        if index_path.is_file():
            idx = json.loads(index_path.read_text(encoding="utf-8"))
            self._weight_map = dict(idx["weight_map"])
            shard_names = sorted(set(self._weight_map.values()))
        elif single_path.is_file():
            shard_names = ["model.safetensors"]
        else:
            shards = sorted(p.name for p in ckpt_dir.glob("*.safetensors"))
            if not shards:
                raise FileNotFoundError(f"No .safetensors files found in {ckpt_dir}")
            shard_names = shards

        for name in shard_names:
            f = (ckpt_dir / name).open("rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            header_len = struct.unpack("<Q", mm[:8])[0]
            header = json.loads(mm[8 : 8 + header_len].decode("utf-8"))
            data_offset = 8 + header_len
            self._files[name] = (f, mm, data_offset, header)
            if not self._weight_map:
                for tname in header:
                    if tname != "__metadata__":
                        self._weight_map[tname] = name

    def close(self) -> None:
        for f, mm, _, _ in self._files.values():
            mm.close()
            f.close()
        self._files.clear()

    def __enter__(self) -> _SafetensorsReader:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def has_tensor(self, name: str) -> bool:
        return name in self._weight_map

    def load_float32(self, name: str) -> np.ndarray:
        shard_name = self._weight_map[name]
        _, mm, data_offset, header = self._files[shard_name]
        meta = header[name]
        dtype_str = meta["dtype"]
        shape = tuple(int(d) for d in meta["shape"])
        start, end = meta["data_offsets"]
        raw = memoryview(mm)[data_offset + start : data_offset + end]

        if dtype_str == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            f32 = (u16.astype(np.uint32) << np.uint32(16)).view("<f4")
        elif dtype_str == "F16":
            f32 = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        elif dtype_str == "F32":
            f32 = np.frombuffer(raw, dtype="<f4").copy()
        else:
            raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for {name}")
        return f32.reshape(shape)


def _quantize_f32_to_q16(
    arr_f32: np.ndarray,
    *,
    transpose: bool = False,
    stats: dict[str, Any] | None = None,
) -> np.ndarray:
    """Quantizes float32 tensor to Q16.16 <i4, optionally transposing (out, in) -> (in, out)."""
    if transpose:
        arr_f32 = arr_f32.T
    if stats is not None and arr_f32.size > 0:
        max_abs = float(np.max(np.abs(arr_f32)))
        if max_abs > stats["max_abs_weight_f32"]:
            stats["max_abs_weight_f32"] = max_abs
    scaled = np.rint(arr_f32.astype(np.float64) * float(Q_ONE))
    if stats is not None:
        clamped = int(np.sum((scaled < Q16_MIN_INT) | (scaled > Q16_MAX_INT)))
        stats["clamped_weight_count"] += clamped
    q16 = np.clip(scaled, Q16_MIN_INT, Q16_MAX_INT).astype(np.int64).astype("<i4")
    return np.ascontiguousarray(q16, dtype="<i4")


def load_hf_qwen_weights(
    model_ref: str = "Qwen/Qwen2.5-0.5B-Instruct",
    *,
    max_seq_len: int = 256,
    max_layers: int | None = None,
) -> tuple[DecoderConfig, dict[str, Any], list[int], Path, dict[str, Any]]:
    """Loads a HuggingFace Qwen2.5/Qwen3/Llama checkpoint into Q16.16 weights tensor-by-tensor."""
    ckpt_dir = resolve_checkpoint_dir(model_ref)
    cfg, eos_ids = parse_hf_config(
        ckpt_dir, max_seq_len=max_seq_len, max_layers=max_layers
    )
    quant_stats: dict[str, Any] = {
        "max_abs_weight_f32": 0.0,
        "clamped_weight_count": 0,
        "loaded_tensors": 0,
    }

    with _SafetensorsReader(ckpt_dir) as reader:

        def load_q16(name: str, *, transpose: bool = False) -> np.ndarray:
            f32 = reader.load_float32(name)
            q16 = _quantize_f32_to_q16(f32, transpose=transpose, stats=quant_stats)
            del f32
            quant_stats["loaded_tensors"] += 1
            return q16

        tok_emb = load_q16("model.embed_tokens.weight", transpose=False)

        layers: list[dict[str, np.ndarray]] = []
        for i in range(cfg.num_layers):
            p = f"model.layers.{i}"
            lw: dict[str, np.ndarray] = {
                "attn_norm_g": load_q16(f"{p}.input_layernorm.weight"),
                "wq": load_q16(f"{p}.self_attn.q_proj.weight", transpose=True),
                "wk": load_q16(f"{p}.self_attn.k_proj.weight", transpose=True),
                "wv": load_q16(f"{p}.self_attn.v_proj.weight", transpose=True),
                "wo": load_q16(f"{p}.self_attn.o_proj.weight", transpose=True),
                "mlp_norm_g": load_q16(f"{p}.post_attention_layernorm.weight"),
                "w_gate": load_q16(f"{p}.mlp.gate_proj.weight", transpose=True),
                "w_up": load_q16(f"{p}.mlp.up_proj.weight", transpose=True),
                "w_down": load_q16(f"{p}.mlp.down_proj.weight", transpose=True),
            }
            for bias_key, hf_sub in (
                ("bq", "self_attn.q_proj.bias"),
                ("bk", "self_attn.k_proj.bias"),
                ("bv", "self_attn.v_proj.bias"),
            ):
                full_name = f"{p}.{hf_sub}"
                if reader.has_tensor(full_name):
                    lw[bias_key] = load_q16(full_name)
            layers.append(lw)

        final_norm_g = load_q16("model.norm.weight")

        weights: dict[str, Any] = {
            "tok_emb": tok_emb,
            "layers": layers,
            "final_norm_g": final_norm_g,
        }
        if not cfg.tie_word_embeddings and reader.has_tensor("lm_head.weight"):
            weights["w_vocab"] = load_q16("lm_head.weight", transpose=True)

    cos_q24, sin_q24 = build_rope_tables_q24(
        cfg.max_seq_len, cfg.head_dim, base=cfg.rope_theta
    )
    weights["cos_q24"] = cos_q24
    weights["sin_q24"] = sin_q24

    return cfg, weights, eos_ids, ckpt_dir, quant_stats


class QwenTokenizer:
    """Lightweight tokenizer wrapper around tokenizer.json using HuggingFace `tokenizers`."""

    def __init__(self, ckpt_dir: Path) -> None:
        tok_path = ckpt_dir / "tokenizer.json"
        if not tok_path.is_file():
            raise FileNotFoundError(f"tokenizer.json not found in {ckpt_dir}")
        raw_tok = Tokenizer.from_file(str(tok_path))
        self._tok = raw_tok.compile() if hasattr(raw_tok, "compile") else raw_tok

    @staticmethod
    def format_chat(prompt: str) -> str:
        return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

    def encode(self, text: str, *, chat: bool = False) -> list[int]:
        raw = self.format_chat(text) if chat else text
        return list(self._tok.encode(raw, add_special_tokens=False).ids)

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
        return self._tok.decode(token_ids, skip_special_tokens=skip_special_tokens)


__all__ = [
    "QwenTokenizer",
    "load_hf_qwen_weights",
    "parse_hf_config",
    "resolve_checkpoint_dir",
]

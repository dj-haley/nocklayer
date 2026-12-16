from __future__ import annotations

import argparse
import time
from typing import Any
import numpy as np

from decoder_1block_parity import (
    _f64_rmsnorm,
    _tensor_hash,
    dequantize_q16,
    emit_all_spv,
    nock_matmul,
    nock_rmsnorm,
    tensor_error_stats,
)
from decoder_gqa_block import forward_gqa_layer_f64, forward_gqa_layer_q16
from emit_q16_rmsnorm_spv import DEFAULT_EPS_Q32
from kv_cache_gqa import DecoderConfig, KVCache, build_multilayer_gqa_weights
from nock_add_jet import JET_TAG_ADD, make_add_jet
from nock_gelu_jet import JET_TAG_GELU, make_gelu_jet
from nock_matmul_jet import JET_TAG_MATMUL, NockArena, NockEvaluator, make_matmul_jet
from nock_mul_jet import JET_TAG_MUL, make_mul_jet
from nock_rmsnorm_jet import JET_TAG_RMSNORM, make_rmsnorm_jet
from nock_rope_jet import JET_TAG_ROPE, make_rope_jet
from nock_silu_jet import JET_TAG_SILU, make_silu_jet
from nock_softmax_jet import JET_TAG_SOFTMAX, make_softmax_jet
from vk_matmul_runner import enumerate_gpus


def _resolve_w_vocab_q16(cfg: DecoderConfig, weights: dict[str, Any]) -> np.ndarray:
    w_vocab = weights.get("w_vocab")
    if w_vocab is not None:
        return np.ascontiguousarray(w_vocab, dtype="<i4")
    if cfg.tie_word_embeddings:
        return np.ascontiguousarray(weights["tok_emb"].T, dtype="<i4")
    raise KeyError("Missing 'w_vocab' in weights and cfg.tie_word_embeddings is False")


class Float64GQADecoder:
    """Multi-layer float64 reference decoder stacking `forward_gqa_layer_f64`."""

    def __init__(self, cfg: DecoderConfig, weights: dict[str, Any]) -> None:
        self.cfg = cfg
        self.tok_emb = dequantize_q16(weights["tok_emb"])
        self.final_norm_g = dequantize_q16(weights["final_norm_g"])
        self.w_vocab = dequantize_q16(_resolve_w_vocab_q16(cfg, weights))
        self.layers = [
            {k: dequantize_q16(v) for k, v in layer.items()} for layer in weights["layers"]
        ]

    def forward_step(
        self,
        tokens: list[int],
        kv_cache: KVCache,
        pos_offset: int,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        layer_tensors: dict[str, np.ndarray] = {}
        hidden = self.tok_emb[tokens].copy()
        layer_tensors["emb"] = hidden

        for l_idx, lw in enumerate(self.layers):
            hidden = forward_gqa_layer_f64(
                hidden, lw, kv_cache, l_idx, self.cfg, pos_offset=pos_offset
            )
            layer_tensors[f"layer_{l_idx}"] = hidden

        final_norm = _f64_rmsnorm(hidden, self.final_norm_g, self.cfg.eps_q32)
        logits = final_norm @ self.w_vocab
        layer_tensors["final_norm"] = final_norm
        layer_tensors["logits"] = logits
        return logits, layer_tensors


class Q16GQADecoderRuntime:
    """Multi-layer Q16.16 GQA decoder runtime managing Nock jets and Vulkan context lifecycle."""

    def __init__(
        self,
        cfg: DecoderConfig,
        weights: dict[str, Any],
        device_idx: int | None,
        spv_bundle: dict[str, np.ndarray] | None,
        *,
        cache_gpu_weights: bool = True,
        max_b_cache_bytes: int | None = None,
    ) -> None:
        cfg.validate()
        self.cfg = cfg
        self.weights = weights
        self.device_idx = device_idx
        self.jets: list[Any] = []
        w_vocab_tmp = _resolve_w_vocab_q16(cfg, weights)
        self._w_vocab_shape = (int(w_vocab_tmp.shape[0]), int(w_vocab_tmp.shape[1]))

        # Pre-size arena limbs to exact weight footprint + activation headroom to avoid 2x overshoot
        weight_elems = (
            sum(int(v.size) for lw in weights["layers"] for v in lw.values())
            + int(weights["final_norm_g"].size)
            + int(w_vocab_tmp.size)
            + int(weights["cos_q24"].size)
            + int(weights["sin_q24"].size)
        )
        weight_limbs = (weight_elems + 1) // 2 + 1024
        act_headroom = max(65536, cfg.max_seq_len * max(cfg.d_model, cfg.d_ff) * 2)
        self.arena = NockArena(
            initial_slots=max(4096, cfg.num_layers * 256),
            initial_limbs=weight_limbs + act_headroom,
        )
        self.ev = NockEvaluator(self.arena)

        # Pre-pack immutable weights & trig tables once into the persistent arena
        self._layer_weight_refs: list[dict[str, int]] = [
            {k: self.arena.atom_from_i32_array(v) for k, v in lw.items()}
            for lw in weights["layers"]
        ]
        self._final_norm_g_ref = self.arena.atom_from_i32_array(weights["final_norm_g"])
        self._w_vocab_ref = self.arena.atom_from_i32_array(w_vocab_tmp)
        del w_vocab_tmp
        self._cos_ref = self.arena.atom_from_i32_array(weights["cos_q24"])
        self._sin_ref = self.arena.atom_from_i32_array(weights["sin_q24"])
        self._weight_checkpoint = self.arena.checkpoint()

        spv = spv_bundle or {}
        cache_limit = self._weight_checkpoint[0] if cache_gpu_weights else None
        try:
            jet_specs = [
                (
                    JET_TAG_MATMUL,
                    make_matmul_jet(
                        device_idx=device_idx,
                        spv_words=spv.get("matmul"),
                        gemv_spv_words=spv.get("matmul_gemv"),
                        cache_b_below_ref=cache_limit,
                        max_b_cache_bytes=max_b_cache_bytes,
                    ),
                ),
                (JET_TAG_SOFTMAX, make_softmax_jet(device_idx=device_idx, spv_words=spv.get("softmax"))),
                (JET_TAG_RMSNORM, make_rmsnorm_jet(device_idx=device_idx, spv_words=spv.get("rmsnorm"))),
                (JET_TAG_ADD, make_add_jet(device_idx=device_idx, spv_words=spv.get("add"))),
                (JET_TAG_MUL, make_mul_jet(device_idx=device_idx, spv_words=spv.get("mul"))),
                (JET_TAG_SILU, make_silu_jet(device_idx=device_idx, spv_words=spv.get("silu"))),
                (JET_TAG_GELU, make_gelu_jet(device_idx=device_idx, spv_words=spv.get("gelu"))),
                (
                    JET_TAG_ROPE,
                    make_rope_jet(
                        device_idx=device_idx,
                        spv_words=spv.get("rope"),
                        layout=cfg.rope_layout,
                    ),
                ),
            ]
            for tag, jet_fn in jet_specs:
                self.jets.append(jet_fn)
                self.ev.register_jet(tag, jet_fn)
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        for jet_fn in self.jets:
            vk_ctx = getattr(jet_fn, "vk_ctx", None)
            if vk_ctx is not None:
                vk_ctx.close()
        self.jets.clear()
        self.ev.jets.clear()

    def forward_step(
        self,
        tokens: list[int],
        kv_cache: KVCache,
        pos_offset: int,
        *,
        record_intermediates: bool = True,
        on_record: Any = None,
    ) -> tuple[np.ndarray, dict[str, str], dict[str, np.ndarray]]:
        cfg = self.cfg
        w = self.weights
        q_len = len(tokens)
        cos_q24 = w["cos_q24"]
        sin_q24 = w["sin_q24"]

        if pos_offset + q_len > cos_q24.shape[0]:
            raise ValueError(
                f"pos_offset + q_len ({pos_offset + q_len}) exceeds RoPE table ({cos_q24.shape[0]})"
            )

        arena = self.arena
        ev = self.ev
        arena.restore(self._weight_checkpoint)

        layer_hashes: dict[str, str] = {}
        layer_tensors: dict[str, np.ndarray] = {}

        def record(name: str, arr: np.ndarray) -> np.ndarray:
            arr_c = np.ascontiguousarray(arr, dtype="<i4")
            layer_hashes[name] = _tensor_hash(arr_c)
            if on_record is not None:
                on_record(name, arr_c)
            if record_intermediates:
                layer_tensors[name] = arr_c
            return arr_c

        try:
            tok_emb = w["tok_emb"]
            hidden = np.zeros((q_len, cfg.d_model), dtype="<i4")
            for pos, tid in enumerate(tokens):
                if tid < 0 or tid >= cfg.vocab_size:
                    raise IndexError(f"Token id {tid} out of range for vocab {cfg.vocab_size}")
                hidden[pos] = tok_emb[tid]
            hidden = record("emb", hidden)

            for l_idx, lw in enumerate(w["layers"]):
                hidden = record(
                    f"layer_{l_idx}",
                    forward_gqa_layer_q16(
                        arena=arena,
                        ev=ev,
                        hidden=hidden,
                        lw=lw,
                        kv_cache=kv_cache,
                        layer_idx=l_idx,
                        cfg=cfg,
                        cos_q24=cos_q24,
                        sin_q24=sin_q24,
                        pos_offset=pos_offset,
                        lw_refs=self._layer_weight_refs[l_idx],
                        cos_ref=self._cos_ref,
                        sin_ref=self._sin_ref,
                    ),
                )

            final_norm = record(
                "final_norm",
                nock_rmsnorm(
                    arena,
                    ev,
                    hidden,
                    gamma=w["final_norm_g"],
                    eps_q32=cfg.eps_q32,
                    gamma_ref=self._final_norm_g_ref,
                ),
            )
            logits = record(
                "logits",
                nock_matmul(
                    arena,
                    ev,
                    final_norm,
                    b_ref=self._w_vocab_ref,
                    b_shape=self._w_vocab_shape,
                ),
            )
            return logits, layer_hashes, layer_tensors
        finally:
            arena.restore(self._weight_checkpoint)

    def generate(
        self,
        prompt_tokens: list[int],
        max_new_tokens: int,
        *,
        record_intermediates: bool = True,
        verify_kv_equiv: bool = True,
    ) -> dict[str, Any]:
        if not prompt_tokens:
            raise ValueError("prompt_tokens must be non-empty")
        kv = KVCache(self.cfg.num_layers, dtype="<i4")

        prefill_logits, prefill_hashes, prefill_tensors = self.forward_step(
            prompt_tokens,
            kv,
            pos_offset=0,
            record_intermediates=record_intermediates,
        )
        next_tok = int(np.argmax(prefill_logits[-1]))
        generated: list[int] = [next_tok]
        last_logits0 = prefill_logits[-1:].copy()
        steps: list[dict[str, Any]] = [
            {
                "step": 0,
                "kind": "prefill",
                "pos_offset": 0,
                "input_tokens": list(prompt_tokens),
                "next_token": next_tok,
                "logits": prefill_logits if record_intermediates else last_logits0,
                "last_logits": last_logits0,
                "logits_hash": _tensor_hash(prefill_logits),
                "last_logits_hash": _tensor_hash(last_logits0),
                "layer_hashes": prefill_hashes,
                "layer_tensors": prefill_tensors,
                "kv_hash": kv.sha256(),
            }
        ]

        for step_idx in range(1, max_new_tokens):
            pos = kv.next_pos_offset
            tok_in = generated[-1]
            step_logits, step_hashes, step_tensors = self.forward_step(
                [tok_in],
                kv,
                pos_offset=pos,
                record_intermediates=record_intermediates,
            )
            next_tok = int(np.argmax(step_logits[-1]))
            generated.append(next_tok)
            last_logits_s = step_logits[-1:].copy()
            steps.append(
                {
                    "step": step_idx,
                    "kind": "decode",
                    "pos_offset": pos,
                    "input_tokens": [tok_in],
                    "next_token": next_tok,
                    "logits": step_logits if record_intermediates else last_logits_s,
                    "last_logits": last_logits_s,
                    "logits_hash": _tensor_hash(step_logits),
                    "last_logits_hash": _tensor_hash(last_logits_s),
                    "layer_hashes": step_hashes,
                    "layer_tensors": step_tensors,
                    "kv_hash": kv.sha256(),
                }
            )

        kv_equiv_hash: str | None = None
        if verify_kv_equiv:
            full_in = list(prompt_tokens) + generated[:-1]
            fresh_kv = KVCache(self.cfg.num_layers, dtype="<i4")
            full_logits, _, _ = self.forward_step(
                full_in, fresh_kv, pos_offset=0, record_intermediates=False
            )
            full_last_hash = _tensor_hash(full_logits[-1:])
            cached_last_hash = steps[-1]["last_logits_hash"]
            if full_last_hash != cached_last_hash:
                raise AssertionError(
                    f"KV-cache vs full-prefill mismatch: cached={cached_last_hash}, full={full_last_hash}"
                )
            kv_equiv_hash = full_last_hash

        return {
            "prompt_tokens": list(prompt_tokens),
            "generated_tokens": generated,
            "full_sequence": list(prompt_tokens) + generated,
            "steps": steps,
            "kv_equiv_hash": kv_equiv_hash,
        }


def run_float64_teacher_forced(
    cfg: DecoderConfig,
    weights: dict[str, Any],
    prompt_tokens: list[int],
    q16_generated: list[int],
) -> list[dict[str, Any]]:
    ref_model = Float64GQADecoder(cfg, weights)
    kv = KVCache(cfg.num_layers, dtype=np.float64)
    out_steps: list[dict[str, Any]] = []

    logits0, tensors0 = ref_model.forward_step(prompt_tokens, kv, pos_offset=0)
    out_steps.append(
        {
            "logits": logits0,
            "last_logits": logits0[-1:],
            "next_token": int(np.argmax(logits0[-1])),
            "layer_tensors": tensors0,
        }
    )

    for step_idx in range(1, len(q16_generated)):
        pos = kv.next_pos_offset
        tok_in = q16_generated[step_idx - 1]
        logits_s, tensors_s = ref_model.forward_step([tok_in], kv, pos_offset=pos)
        out_steps.append(
            {
                "logits": logits_s,
                "last_logits": logits_s[-1:],
                "next_token": int(np.argmax(logits_s[-1])),
                "layer_tensors": tensors_s,
            }
        )
    return out_steps


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-layer Q16.16 GQA decoder with KV cache and autoregressive parity verification."
    )
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--d-model", type=int, default=32)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-kv-heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=8)
    parser.add_argument("--d-ff", type=int, default=64)
    parser.add_argument("--vocab-size", type=int, default=32)
    parser.add_argument("--mlp-act", choices=("silu", "gelu"), default="silu")
    parser.add_argument("--rope-theta", type=float, default=10000.0)
    parser.add_argument("--rope-layout", choices=("adjacent", "half_split"), default="adjacent")
    parser.add_argument("--qkv-bias", action="store_true", help="Enable Q/K/V projection biases.")
    parser.add_argument("--eps-q32", type=int, default=DEFAULT_EPS_Q32)
    parser.add_argument(
        "--tie-word-embeddings",
        action="store_true",
        help="Tie output vocab projection to transposed tok_emb.",
    )
    parser.add_argument("--prompt", type=int, nargs="+", default=[1, 4, 2, 7])
    parser.add_argument("--max-new-tokens", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--no-record-intermediates",
        action="store_true",
        help="Skip retaining per-layer intermediate tensors in memory.",
    )
    parser.add_argument(
        "--no-verify-kv-equiv",
        action="store_true",
        help="Skip the end-of-generation full-prefill KV-cache equivalence pass.",
    )
    args = parser.parse_args()
    record_intermediates = not args.no_record_intermediates
    verify_kv_equiv = not args.no_verify_kv_equiv

    cfg = DecoderConfig(
        vocab_size=args.vocab_size,
        num_layers=args.num_layers,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        head_dim=args.head_dim,
        d_ff=args.d_ff,
        max_seq_len=max(128, len(args.prompt) + args.max_new_tokens + 16),
        mlp_act=args.mlp_act,
        eps_q32=args.eps_q32,
        rope_theta=args.rope_theta,
        rope_layout=args.rope_layout,
        tie_word_embeddings=args.tie_word_embeddings,
    )
    cfg.validate()

    gpus = enumerate_gpus()
    print("Detected Vulkan GPUs:", gpus)
    print(
        f"Config: layers={cfg.num_layers}, d_model={cfg.d_model}, "
        f"n_heads={cfg.n_heads}, n_kv_heads={cfg.n_kv_heads} "
        f"(group_size={cfg.group_size}), head_dim={cfg.head_dim}, "
        f"d_ff={cfg.d_ff}, mlp_act={cfg.mlp_act}, "
        f"rope=({cfg.rope_layout}, theta={cfg.rope_theta:g}), "
        f"eps_q32={cfg.eps_q32}, qkv_bias={args.qkv_bias}, tied_emb={cfg.tie_word_embeddings}"
    )

    spv_bundle = emit_all_spv(rope_layout=cfg.rope_layout) if gpus else None
    weights = build_multilayer_gqa_weights(
        cfg, seed=args.seed, with_qkv_bias=args.qkv_bias
    )

    targets: list[tuple[str, int | None]] = [("CPU (Q16.16 ref)", None)] + [
        (f"GPU {int(g['index'])} ({g['name']})", int(g["index"])) for g in gpus
    ]

    results: dict[str, dict[str, Any]] = {}
    print(
        f"\n=== Running Prefill + Autoregressive Decode (prompt={args.prompt}, new_tokens={args.max_new_tokens}) ==="
    )
    for name, dev_idx in targets:
        t0 = time.perf_counter()
        rt = Q16GQADecoderRuntime(cfg, weights, device_idx=dev_idx, spv_bundle=spv_bundle)
        try:
            res = rt.generate(
                args.prompt,
                max_new_tokens=args.max_new_tokens,
                record_intermediates=record_intermediates,
                verify_kv_equiv=verify_kv_equiv,
            )
        finally:
            rt.close()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        results[name] = res
        kv_eq_str = f"{res['kv_equiv_hash'][:12]}..." if res["kv_equiv_hash"] else "skipped"
        print(
            f"  Completed {name:<32} in {dt_ms:7.2f} ms | "
            f"generated={res['generated_tokens']} | kv_equiv={kv_eq_str}"
        )

    cpu_res = results[targets[0][0]]
    f64_steps = run_float64_teacher_forced(
        cfg, weights, args.prompt, cpu_res["generated_tokens"]
    )

    gen_seqs = {name: res["generated_tokens"] for name, res in results.items()}
    if len({tuple(v) for v in gen_seqs.values()}) != 1:
        raise AssertionError(f"Generated token sequence diverged across targets: {gen_seqs}")

    print("\n=== Prefill Per-Layer Parity & Float64 Error ===")
    prefill_keys = list(cpu_res["steps"][0]["layer_hashes"].keys())
    for key in prefill_keys:
        hashes = {name: res["steps"][0]["layer_hashes"][key] for name, res in results.items()}
        if len(set(hashes.values())) != 1:
            raise AssertionError(f"Prefill divergence at '{key}': {hashes}")
        if record_intermediates:
            st = tensor_error_stats(
                cpu_res["steps"][0]["layer_tensors"][key], f64_steps[0]["layer_tensors"][key]
            )
            print(
                f"  {key:<14} | OK | MSE={st['mse']:.3e} | MAE={st['mae']:.3e} | "
                f"MaxAbs={st['max_abs']:.3e} | MaxULP={st['max_ulp']:6.2f} | "
                f"Wrap={st['wrap']} NearSat={st['near_sat']}"
            )
        else:
            print(f"  {key:<14} | OK | (intermediates not retained)")

    print("\n=== Autoregressive Step-by-Step Parity & Float64 Telemetry ===")
    argmax_matches = 0
    for s_idx in range(len(cpu_res["steps"])):
        for key in prefill_keys:
            lh = {name: res["steps"][s_idx]["layer_hashes"][key] for name, res in results.items()}
            if len(set(lh.values())) != 1:
                raise AssertionError(f"Step {s_idx} layer '{key}' diverged: {lh}")
        kv_hashes = {name: res["steps"][s_idx]["kv_hash"] for name, res in results.items()}
        if len(set(kv_hashes.values())) != 1:
            raise AssertionError(f"Step {s_idx} KV cache diverged: {kv_hashes}")
        logit_hashes = {name: res["steps"][s_idx]["logits_hash"] for name, res in results.items()}
        if len(set(logit_hashes.values())) != 1:
            raise AssertionError(f"Step {s_idx} logits diverged: {logit_hashes}")

        cs = cpu_res["steps"][s_idx]
        fs = f64_steps[s_idx]
        st = tensor_error_stats(cs["last_logits"], fs["last_logits"])
        tok_ok = cs["next_token"] == fs["next_token"]
        if tok_ok:
            argmax_matches += 1
        print(
            f"  step {s_idx} ({cs['kind']:<7}, pos={cs['pos_offset']:<2}, in={str(cs['input_tokens']):<12}) "
            f"-> tok={cs['next_token']:<2} (f64={fs['next_token']:<2}, {'MATCH' if tok_ok else 'DIFF '}) | "
            f"CPU=GPU OK | MSE={st['mse']:.3e} | MAE={st['mae']:.3e} | "
            f"MaxAbs={st['max_abs']:.3e} | MaxULP={st['max_ulp']:6.2f} | "
            f"Wrap={st['wrap']} NearSat={st['near_sat']} | kv={cs['kv_hash'][:10]}..."
        )

    kv_eq_summary = (
        f"OK ({cpu_res['kv_equiv_hash'][:16]}...)" if cpu_res["kv_equiv_hash"] else "skipped"
    )
    print("\n=== Summary ===")
    print(f"  Prompt          : {args.prompt}")
    print(f"  Generated (all) : {cpu_res['generated_tokens']}")
    print(f"  KV==FullPrefill : {kv_eq_summary}")
    print(f"  Argmax vs f64   : {argmax_matches}/{len(cpu_res['steps'])} steps agreed")
    print("  CPU <-> GPU     : 100% SHA-256 bit-for-bit parity across all layers, KV caches, and steps!")


if __name__ == "__main__":
    main()

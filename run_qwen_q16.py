from __future__ import annotations

import argparse
import gc
import resource
import sys
import time
from typing import Any
import numpy as np

from decoder_1block_parity import NEAR_SAT_THRESH, Q_ONE, _tensor_hash, emit_all_spv
from decoder_gqa_kv import Q16GQADecoderRuntime
from hf_qwen_loader import QwenTokenizer, load_hf_qwen_weights
from kv_cache_gqa import DecoderConfig, KVCache
from vk_matmul_runner import enumerate_gpus


def _run_target(
    label: str,
    dev_idx: int | None,
    cfg: DecoderConfig,
    weights: dict[str, Any],
    spv_bundle: dict[str, np.ndarray] | None,
    prompt_ids: list[int],
    max_new_tokens: int,
    eos_ids: set[int],
    tokenizer: QwenTokenizer,
    *,
    telemetry: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    rt = Q16GQADecoderRuntime(cfg, weights, device_idx=dev_idx, spv_bundle=spv_bundle)
    kv = KVCache(cfg.num_layers, dtype="<i4")

    step_records: list[dict[str, Any]] = []
    prefill_telemetry: dict[str, dict[str, Any]] = {}
    generated_ids: list[int] = []

    def _make_recorder(dest: dict[str, dict[str, Any]]):
        def _cb(name: str, arr: np.ndarray) -> None:
            abs_i64 = np.abs(arr.astype(np.int64))
            max_abs_i = int(np.max(abs_i64)) if abs_i64.size else 0
            near_sat = int(np.sum(abs_i64 >= NEAR_SAT_THRESH))
            dest[name] = {
                "max_abs_q16": max_abs_i,
                "max_abs_f": max_abs_i / float(Q_ONE),
                "near_sat": near_sat,
            }

        return _cb

    try:
        # 1. Prefill
        t0 = time.perf_counter()
        logits0, hashes0, _ = rt.forward_step(
            prompt_ids,
            kv,
            pos_offset=0,
            record_intermediates=False,
            on_record=_make_recorder(prefill_telemetry) if telemetry else None,
        )
        prefill_ms = (time.perf_counter() - t0) * 1000.0
        last_logits0 = logits0[-1:].copy()
        next_tok = int(np.argmax(last_logits0[0]))
        last_hash0 = _tensor_hash(last_logits0)
        kv_hash0 = kv.sha256()

        step_records.append(
            {
                "step": 0,
                "kind": "prefill",
                "pos_offset": 0,
                "next_token": next_tok,
                "last_logits_hash": last_hash0,
                "layer_hashes": hashes0,
                "kv_hash": kv_hash0,
                "ms": prefill_ms,
            }
        )
        if verbose:
            piece = tokenizer.decode([next_tok], skip_special_tokens=False)
            print(
                f"  [{label}] step 0 (prefill, {len(prompt_ids)} toks) -> "
                f"tok={next_tok:<6} {piece!r:<14} | logits={last_hash0[:12]}... | {prefill_ms:7.1f} ms"
            )

        if next_tok not in eos_ids:
            generated_ids.append(next_tok)
        else:
            generated_ids.append(next_tok)
            return {
                "label": label,
                "generated_ids": generated_ids,
                "steps": step_records,
                "prefill_ms": prefill_ms,
                "decode_ms": [],
                "prefill_telemetry": prefill_telemetry,
            }

        # 2. Autoregressive token-by-token decode
        decode_ms_list: list[float] = []
        for step_idx in range(1, max_new_tokens):
            pos = kv.next_pos_offset
            tok_in = generated_ids[-1]
            step_tel: dict[str, dict[str, Any]] = {}
            t_s = time.perf_counter()
            logits_s, hashes_s, _ = rt.forward_step(
                [tok_in],
                kv,
                pos_offset=pos,
                record_intermediates=False,
                on_record=_make_recorder(step_tel) if telemetry else None,
            )
            dt_ms = (time.perf_counter() - t_s) * 1000.0
            decode_ms_list.append(dt_ms)

            last_logits_s = logits_s[-1:].copy()
            next_tok = int(np.argmax(last_logits_s[0]))
            last_hash_s = _tensor_hash(last_logits_s)
            kv_hash_s = kv.sha256()

            step_records.append(
                {
                    "step": step_idx,
                    "kind": "decode",
                    "pos_offset": pos,
                    "next_token": next_tok,
                    "last_logits_hash": last_hash_s,
                    "layer_hashes": hashes_s,
                    "kv_hash": kv_hash_s,
                    "ms": dt_ms,
                    "telemetry": step_tel,
                }
            )
            if verbose:
                piece = tokenizer.decode([next_tok], skip_special_tokens=False)
                print(
                    f"  [{label}] step {step_idx} (decode , pos={pos:<3}) -> "
                    f"tok={next_tok:<6} {piece!r:<14} | logits={last_hash_s[:12]}... | {dt_ms:7.1f} ms"
                )
            generated_ids.append(next_tok)
            if next_tok in eos_ids:
                break

        return {
            "label": label,
            "generated_ids": generated_ids,
            "steps": step_records,
            "prefill_ms": prefill_ms,
            "decode_ms": decode_ms_list,
            "prefill_telemetry": prefill_telemetry,
        }
    finally:
        mm_ctx = getattr(rt.jets[0], "vk_ctx", None) if rt.jets else None
        cache_stats = None
        if mm_ctx is not None and hasattr(mm_ctx, "b_cache_hits"):
            cache_stats = {
                "hits": mm_ctx.b_cache_hits,
                "misses": mm_ctx.b_cache_misses,
                "bytes": mm_ctx._b_cache_bytes,
            }
        rt.close()
        del rt, kv
        gc.collect()
        if cache_stats is not None and verbose:
            print(
                f"  [{label}] GPU B-cache: hits={cache_stats['hits']}, "
                f"misses={cache_stats['misses']}, "
                f"resident={cache_stats['bytes'] / (1024 * 1024):.1f} MB"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run pretrained Qwen2.5/Qwen3/Llama checkpoints deterministically in Q16.16 on nocklayer."
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="HuggingFace repo ID or local checkpoint directory.",
    )
    parser.add_argument(
        "--prompt",
        default="The capital of France is",
        help="Input prompt text.",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Wrap prompt in Qwen <|im_start|> chat template.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--max-layers", type=int, default=None)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "gpu", "both"),
        default="auto",
        help="Target device ('auto', 'cpu', 'gpu', or 'both' for CPU vs GPU SHA-256 parity).",
    )
    parser.add_argument(
        "--telemetry",
        action="store_true",
        help="Print per-layer max-abs Q16.16 value and near-saturation counts.",
    )
    args = parser.parse_args()

    t_load = time.perf_counter()
    cfg, weights, eos_ids_list, ckpt_dir, quant_stats = load_hf_qwen_weights(
        args.model,
        max_seq_len=args.max_seq_len,
        max_layers=args.max_layers,
    )
    load_s = time.perf_counter() - t_load
    tokenizer = QwenTokenizer(ckpt_dir)
    prompt_ids = tokenizer.encode(args.prompt, chat=args.chat)
    eos_ids = set(eos_ids_list)

    gpus = enumerate_gpus()
    print(f"Checkpoint : {ckpt_dir}")
    print(
        f"Config     : layers={cfg.num_layers}, d_model={cfg.d_model}, "
        f"n_heads={cfg.n_heads}, n_kv_heads={cfg.n_kv_heads}, head_dim={cfg.head_dim}, "
        f"d_ff={cfg.d_ff}, vocab={cfg.vocab_size}, act={cfg.mlp_act}, "
        f"rope=({cfg.rope_layout}, theta={cfg.rope_theta:g}), eps_q32={cfg.eps_q32}, "
        f"tied_emb={cfg.tie_word_embeddings}"
    )
    print(
        f"Loaded     : {quant_stats['loaded_tensors']} tensors in {load_s:.2f}s "
        f"(max |w|={quant_stats['max_abs_weight_f32']:.4f}, clamped={quant_stats['clamped_weight_count']})"
    )
    print(f"Prompt ({len(prompt_ids)} tokens): {args.prompt!r} -> {prompt_ids}")
    print(f"EOS IDs    : {eos_ids_list}")
    print(f"Vulkan GPUs: {gpus}")

    targets: list[tuple[str, int | None]] = []
    if args.device == "cpu":
        targets = [("CPU", None)]
    elif args.device == "gpu":
        if not gpus:
            raise RuntimeError("--device gpu requested but no Vulkan GPUs detected")
        targets = [(f"GPU {int(gpus[0]['index'])} ({gpus[0]['name']})", int(gpus[0]["index"]))]
    elif args.device == "auto":
        if gpus:
            targets = [(f"GPU {int(gpus[0]['index'])} ({gpus[0]['name']})", int(gpus[0]["index"]))]
        else:
            targets = [("CPU", None)]
    elif args.device == "both":
        if not gpus:
            raise RuntimeError(
                "--device both requested for CPU <-> GPU parity, but no Vulkan GPUs were detected"
            )
        targets = [("CPU", None)] + [
            (f"GPU {int(g['index'])} ({g['name']})", int(g["index"])) for g in gpus
        ]

    need_gpu = any(dev_idx is not None for _, dev_idx in targets)
    spv_bundle = emit_all_spv(rope_layout=cfg.rope_layout) if need_gpu else None

    results: list[dict[str, Any]] = []
    print("\n=== Generation ===")
    for label, dev_idx in targets:
        res = _run_target(
            label=label,
            dev_idx=dev_idx,
            cfg=cfg,
            weights=weights,
            spv_bundle=spv_bundle,
            prompt_ids=prompt_ids,
            max_new_tokens=args.max_new_tokens,
            eos_ids=eos_ids,
            tokenizer=tokenizer,
            telemetry=args.telemetry,
        )
        results.append(res)

    if args.telemetry:
        print("\n=== Per-Layer Q16.16 Dynamic Range Telemetry (Prefill) ===")
        tel = results[0]["prefill_telemetry"]
        total_near_sat = 0
        for name, info in tel.items():
            total_near_sat += info["near_sat"]
            print(
                f"  {name:<14} | max|x|={info['max_abs_f']:10.4f} "
                f"({info['max_abs_q16']:>10} / 2147483647) | near_sat={info['near_sat']}"
            )
        print(f"  Total near-saturation elements (>=90% INT32_MAX): {total_near_sat}")

    # Parity verification when multiple targets ran (--device both)
    if len(results) > 1:
        print("\n=== CPU <-> GPU Bit-for-Bit Parity Check ===")
        ref = results[0]
        for other in results[1:]:
            if ref["generated_ids"] != other["generated_ids"]:
                raise AssertionError(
                    f"Generated token IDs diverged: {ref['label']}={ref['generated_ids']} "
                    f"vs {other['label']}={other['generated_ids']}"
                )
            for s_ref, s_oth in zip(ref["steps"], other["steps"]):
                for k, h_ref in s_ref["layer_hashes"].items():
                    h_oth = s_oth["layer_hashes"][k]
                    if h_ref != h_oth:
                        raise AssertionError(
                            f"Divergence at step {s_ref['step']} layer '{k}': "
                            f"{ref['label']}={h_ref} vs {other['label']}={h_oth}"
                        )
                if s_ref["kv_hash"] != s_oth["kv_hash"]:
                    raise AssertionError(
                        f"KV cache divergence at step {s_ref['step']}: "
                        f"{ref['label']}={s_ref['kv_hash']} vs {other['label']}={s_oth['kv_hash']}"
                    )
                if s_ref["last_logits_hash"] != s_oth["last_logits_hash"]:
                    raise AssertionError(
                        f"Logits divergence at step {s_ref['step']}: "
                        f"{ref['label']}={s_ref['last_logits_hash']} vs {other['label']}={s_oth['last_logits_hash']}"
                    )
            print(
                f"  {ref['label']} == {other['label']} : 100% SHA-256 bit-for-bit parity "
                f"across all {len(ref['steps'])} steps, {cfg.num_layers} layers, and KV caches!"
            )

    primary = results[-1]
    out_text = tokenizer.decode(primary["generated_ids"], skip_special_tokens=True)
    avg_dec = (
        float(np.mean(primary["decode_ms"])) if primary["decode_ms"] else 0.0
    )
    print("\n=== Output Summary ===")
    print(f"  Prompt        : {args.prompt!r}")
    print(f"  Generated IDs : {primary['generated_ids']}")
    print(f"  Generated text: {out_text!r}")
    print(f"  Full text     : {(args.prompt + out_text)!r}")
    ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = ru_maxrss / (1024 * 1024) if sys.platform == "darwin" else ru_maxrss / 1024.0
    print(
        f"  Timing ({primary['label']}): prefill={primary['prefill_ms']:.1f} ms | "
        f"avg_decode={avg_dec:.1f} ms/tok | peak_rss={peak_mb:.1f} MB"
    )


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import platform
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any
import numpy as np

from decoder_1block_parity import NEAR_SAT_THRESH, emit_all_spv
from decoder_gqa_kv import Q16GQADecoderRuntime
from kv_cache_gqa import DecoderConfig, KVCache, build_multilayer_gqa_weights
from q32_optimizer import Float64AdamW, Q32AdamW
from train_gqa_block import Float64GQATrainer, Q16GQATrainRuntime, emit_all_train_spv
from vk_matmul_runner import enumerate_gpus

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def _get_cpu_brand() -> str:
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or platform.machine()


def load_tiny_shakespeare(data_path: Path) -> str:
    if not data_path.is_file():
        data_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading TinyShakespeare to {data_path} ...")
        urllib.request.urlretrieve(TINY_SHAKESPEARE_URL, str(data_path))
    text = data_path.read_text(encoding="utf-8")
    if len(text) < 1000:
        raise ValueError(f"Dataset at {data_path} looks too short ({len(text)} chars)")
    return text


class CharTokenizer:
    """Deterministic sorted character-level tokenizer."""

    def __init__(self, text: str) -> None:
        self.chars = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, s: str) -> list[int]:
        return [self.stoi[ch] for ch in s]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)


def sample_batches(
    data_ids: np.ndarray, seq_len: int, num_batches: int, seed: int
) -> list[tuple[list[int], list[int]]]:
    rng = np.random.default_rng(seed)
    max_start = len(data_ids) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"Data length ({len(data_ids)}) too small for seq_len={seq_len}")
    starts = rng.integers(0, max_start, size=num_batches)
    out: list[tuple[list[int], list[int]]] = []
    for s in starts:
        s_i = int(s)
        chunk = data_ids[s_i : s_i + seq_len + 1]
        out.append((chunk[:-1].tolist(), chunk[1:].tolist()))
    return out


def _count_near_sat_in_dict(obj: dict[str, Any]) -> tuple[int, int]:
    """Returns (near_sat_count, max_abs_q16) across all <i4 tensors in weights/grads dict."""
    near_sat = 0
    max_abs = 0

    def _scan(arr: np.ndarray) -> None:
        nonlocal near_sat, max_abs
        a = np.abs(np.asarray(arr, dtype="<i4").astype(np.int64))
        if a.size:
            m = int(np.max(a))
            if m > max_abs:
                max_abs = m
            near_sat += int(np.sum(a >= NEAR_SAT_THRESH))

    for k, v in obj.items():
        if k == "layers":
            for lw in v:
                for arr in lw.values():
                    _scan(arr)
        elif isinstance(v, np.ndarray) and v.dtype == np.dtype("<i4") and k not in ("cos_q24", "sin_q24"):
            _scan(v)
    return near_sat, max_abs


def _eval_val_ppl(
    rt_q16: Q16GQATrainRuntime,
    f64_trainer: Float64GQATrainer,
    val_batches: list[tuple[list[int], list[int]]],
) -> tuple[float, float, float, float]:
    q16_losses = [rt_q16.forward_eval_loss(inp, tgt) for inp, tgt in val_batches]
    f64_losses = [f64_trainer.forward_loss(inp, tgt) for inp, tgt in val_batches]
    q16_vl = float(np.mean(q16_losses))
    f64_vl = float(np.mean(f64_losses))
    return q16_vl, float(math.exp(min(q16_vl, 50.0))), f64_vl, float(math.exp(min(f64_vl, 50.0)))


def _greedy_generate_and_verify(
    cfg: DecoderConfig,
    trained_weights: dict[str, Any],
    tokenizer: CharTokenizer,
    prompt_str: str,
    max_new_tokens: int,
    gpu_idx: int | None,
) -> dict[str, Any]:
    prompt_ids = tokenizer.encode(prompt_str)
    spv_inf = emit_all_spv(rope_layout=cfg.rope_layout) if gpu_idx is not None else None

    targets: list[tuple[str, int | None]] = [("CPU", None)]
    if gpu_idx is not None:
        targets.append((f"GPU {gpu_idx}", gpu_idx))

    gen_by_target: dict[str, dict[str, Any]] = {}
    for label, dev in targets:
        rt = Q16GQADecoderRuntime(cfg, trained_weights, device_idx=dev, spv_bundle=spv_inf)
        try:
            res = rt.generate(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                record_intermediates=False,
                verify_kv_equiv=False,
            )
        finally:
            rt.close()
        gen_by_target[label] = {
            "tokens": res["generated_tokens"],
            "last_logits_hash": res["steps"][-1]["last_logits_hash"],
            "kv_hash": res["steps"][-1]["kv_hash"],
        }

    cpu_gen = gen_by_target["CPU"]
    parity_ok = True
    for label, info in gen_by_target.items():
        if label == "CPU":
            continue
        if (
            info["tokens"] != cpu_gen["tokens"]
            or info["last_logits_hash"] != cpu_gen["last_logits_hash"]
            or info["kv_hash"] != cpu_gen["kv_hash"]
        ):
            parity_ok = False
            raise AssertionError(f"Post-training inference parity failed on {label}: {info} vs {cpu_gen}")

    gen_text = tokenizer.decode(cpu_gen["tokens"])
    return {
        "prompt": prompt_str,
        "generated_text": gen_text,
        "full_text": prompt_str + gen_text,
        "generated_tokens": cpu_gen["tokens"],
        "cpu_gpu_parity": parity_ok,
        "final_logits_sha256": cpu_gen["last_logits_hash"],
        "final_kv_sha256": cpu_gen["kv_hash"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a small GQA LM from scratch on TinyShakespeare in deterministic Q16.16 vs Float64."
    )
    parser.add_argument("--data-path", type=str, default="data/tiny_shakespeare.txt")
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-kv-heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=16)
    parser.add_argument("--d-ff", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--rope-layout", choices=("adjacent", "half_split"), default="half_split")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--grad-scale-shift", type=int, default=4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--verify-cpu-steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--report-path", type=str, default="train_perplexity_report.json")
    args = parser.parse_args()

    gpus = enumerate_gpus()
    gpu0 = gpus[0] if gpus else None
    gpu_idx = int(gpu0["index"]) if gpu0 is not None else None
    gpu_name = str(gpu0["name"]) if gpu0 is not None else "None (CPU fallback)"

    text = load_tiny_shakespeare(Path(args.data_path))
    tok = CharTokenizer(text)
    all_ids = np.asarray(tok.encode(text), dtype=np.int32)
    split_idx = int(len(all_ids) * 0.9)
    train_ids = all_ids[:split_idx]
    val_ids = all_ids[split_idx:]

    cfg = DecoderConfig(
        vocab_size=tok.vocab_size,
        num_layers=args.num_layers,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        head_dim=args.head_dim,
        d_ff=args.d_ff,
        max_seq_len=max(256, args.seq_len + 128),
        mlp_act="silu",
        rope_theta=10000.0,
        rope_layout=args.rope_layout,
        tie_word_embeddings=False,
    )
    cfg.validate()

    init_weights = build_multilayer_gqa_weights(cfg, seed=args.seed, with_qkv_bias=True)
    total_params = (
        int(init_weights["tok_emb"].size)
        + int(init_weights["final_norm_g"].size)
        + int(init_weights["w_vocab"].size)
        + sum(int(v.size) for lw in init_weights["layers"] for v in lw.values())
    )

    train_batches = sample_batches(train_ids, args.seq_len, args.steps, seed=args.seed + 10)
    val_batches = sample_batches(val_ids, args.seq_len, args.eval_batches, seed=args.seed + 20)

    print(
        f"Dataset    : TinyShakespeare ({len(text):,} chars, vocab={tok.vocab_size}, "
        f"train={len(train_ids):,}, val={len(val_ids):,})"
    )
    print(
        f"Model      : layers={cfg.num_layers}, d_model={cfg.d_model}, heads={cfg.n_heads}/{cfg.n_kv_heads}, "
        f"head_dim={cfg.head_dim}, d_ff={cfg.d_ff}, rope={cfg.rope_layout}, params={total_params:,}"
    )
    print(f"Hardware   : CPU={_get_cpu_brand()} | Vulkan GPU={gpu_name}")

    spv_bundle = emit_all_train_spv(rope_layout=cfg.rope_layout) if gpu_idx is not None else None

    # -------------------------------------------------------------------------
    # 1. CPU <-> GPU Training Determinism Check (first N steps)
    # -------------------------------------------------------------------------
    parity_steps = min(args.verify_cpu_steps, args.steps) if gpu_idx is not None else 0
    parity_hashes: list[str] = []
    if parity_steps > 0:
        print(f"\n=== 1. CPU <-> GPU Training Parity Check (first {parity_steps} steps) ===")
        w_p_cpu = copy.deepcopy(init_weights)
        w_p_gpu = copy.deepcopy(init_weights)
        rt_p_cpu = Q16GQATrainRuntime(cfg, w_p_cpu, device_idx=None, spv_bundle=None)
        rt_p_gpu = Q16GQATrainRuntime(cfg, w_p_gpu, device_idx=gpu_idx, spv_bundle=spv_bundle)
        opt_p_cpu = Q32AdamW(
            w_p_cpu, lr=args.lr, weight_decay=args.weight_decay, tie_word_embeddings=cfg.tie_word_embeddings
        )
        opt_p_gpu = Q32AdamW(
            w_p_gpu, lr=args.lr, weight_decay=args.weight_decay, tie_word_embeddings=cfg.tie_word_embeddings
        )
        try:
            for s in range(parity_steps):
                inp, tgt = train_batches[s]
                lc, _, _, gc, hc = rt_p_cpu.forward_backward(
                    inp, tgt, grad_scale_shift=args.grad_scale_shift
                )
                lg, _, _, gg, hg = rt_p_gpu.forward_backward(
                    inp, tgt, grad_scale_shift=args.grad_scale_shift
                )
                if hc != hg or lc != lg:
                    raise AssertionError(f"Training parity divergence at step {s + 1}")
                opt_p_cpu.step(gc, grad_scale_shift=args.grad_scale_shift)
                opt_p_gpu.step(gg, grad_scale_shift=args.grad_scale_shift)
                rt_p_cpu.sync_weights()
                rt_p_gpu.sync_weights()
                sc = opt_p_cpu.weights_sha256()
                sg = opt_p_gpu.weights_sha256()
                if sc != sg:
                    raise AssertionError(f"Weight SHA-256 diverged at step {s + 1}: {sc} vs {sg}")
                parity_hashes.append(sc)
                print(f"  step {s + 1:>2} | loss={lc:.6f} | CPU == GPU MATCH ({sc[:16]}...)")
        finally:
            rt_p_cpu.close()
            rt_p_gpu.close()

    # -------------------------------------------------------------------------
    # 2. Full Training Run: Nock/Q16.16 (GPU) vs. Float64 Reference
    # -------------------------------------------------------------------------
    print(f"\n=== 2. Training ({args.steps} steps, lr={args.lr}, scale=2^{args.grad_scale_shift}) ===")
    print(
        f"  {'step':>4} | {'q16_train':>10} | {'f64_train':>10} | "
        f"{'q16_val_ppl':>11} | {'f64_val_ppl':>11} | {'ppl_ratio':>9} | {'weight_sha256'}"
    )
    print("  " + "-" * 84)

    w_q16 = copy.deepcopy(init_weights)
    rt_q16 = Q16GQATrainRuntime(cfg, w_q16, device_idx=gpu_idx, spv_bundle=spv_bundle)
    opt_q16 = Q32AdamW(
        w_q16, lr=args.lr, weight_decay=args.weight_decay, tie_word_embeddings=cfg.tie_word_embeddings
    )
    f64_trainer = Float64GQATrainer(cfg, copy.deepcopy(init_weights))
    f64_opt = Float64AdamW(f64_trainer, lr=args.lr, weight_decay=args.weight_decay)

    curve: list[dict[str, Any]] = []
    total_grad_near_sat = 0
    total_weight_near_sat = 0
    max_grad_abs_q16 = 0
    max_weight_abs_q16 = 0

    t_train_start = time.perf_counter()
    try:
        # Step 0 evaluation before any gradient updates
        q16_vl0, q16_ppl0, f64_vl0, f64_ppl0 = _eval_val_ppl(rt_q16, f64_trainer, val_batches)
        sha0 = opt_q16.weights_sha256()
        ratio0 = q16_ppl0 / f64_ppl0
        print(
            f"  {0:>4} | {'---':>10} | {'---':>10} | "
            f"{q16_ppl0:11.3f} | {f64_ppl0:11.3f} | {ratio0:9.5f} | {sha0[:12]}..."
        )
        curve.append(
            {
                "step": 0,
                "q16_train_loss": None,
                "f64_train_loss": None,
                "q16_val_loss": round(q16_vl0, 6),
                "f64_val_loss": round(f64_vl0, 6),
                "q16_val_ppl": round(q16_ppl0, 4),
                "f64_val_ppl": round(f64_ppl0, 4),
                "ppl_ratio": round(ratio0, 6),
                "weights_sha256": sha0,
            }
        )

        for step_idx in range(1, args.steps + 1):
            inp, tgt = train_batches[step_idx - 1]
            q16_tl, _, _, q16_grads, _ = rt_q16.forward_backward(
                inp, tgt, grad_scale_shift=args.grad_scale_shift
            )
            g_ns, g_max = _count_near_sat_in_dict(q16_grads)
            total_grad_near_sat += g_ns
            max_grad_abs_q16 = max(max_grad_abs_q16, g_max)

            opt_q16.step(q16_grads, grad_scale_shift=args.grad_scale_shift)
            rt_q16.sync_weights()

            w_ns, w_max = _count_near_sat_in_dict(w_q16)
            total_weight_near_sat += w_ns
            max_weight_abs_q16 = max(max_weight_abs_q16, w_max)

            f64_tl, _, f64_grads = f64_trainer.forward_backward(inp, tgt)
            f64_opt.step(f64_grads)

            if step_idx % args.eval_every == 0 or step_idx == args.steps:
                q16_vl, q16_ppl, f64_vl, f64_ppl = _eval_val_ppl(rt_q16, f64_trainer, val_batches)
                w_sha = opt_q16.weights_sha256()
                ratio = q16_ppl / f64_ppl
                print(
                    f"  {step_idx:>4} | {q16_tl:10.6f} | {f64_tl:10.6f} | "
                    f"{q16_ppl:11.3f} | {f64_ppl:11.3f} | {ratio:9.5f} | {w_sha[:12]}..."
                )
                curve.append(
                    {
                        "step": step_idx,
                        "q16_train_loss": round(q16_tl, 6),
                        "f64_train_loss": round(f64_tl, 6),
                        "q16_val_loss": round(q16_vl, 6),
                        "f64_val_loss": round(f64_vl, 6),
                        "q16_val_ppl": round(q16_ppl, 4),
                        "f64_val_ppl": round(f64_ppl, 4),
                        "ppl_ratio": round(ratio, 6),
                        "weights_sha256": w_sha,
                    }
                )
    finally:
        rt_q16.close()

    train_s = time.perf_counter() - t_train_start
    final_sha = opt_q16.weights_sha256()

    # -------------------------------------------------------------------------
    # 3. End-to-End Train -> Infer Sanity Check (CPU == GPU parity on 80 chars)
    # -------------------------------------------------------------------------
    print("\n=== 3. Post-Training Greedy Generation (80 chars, CPU == GPU parity) ===")
    sample_info = _greedy_generate_and_verify(
        cfg=cfg,
        trained_weights=w_q16,
        tokenizer=tok,
        prompt_str="ROMEO:\n",
        max_new_tokens=80,
        gpu_idx=gpu_idx,
    )
    print(f"  CPU == GPU inference parity: {sample_info['cpu_gpu_parity']} (logits={sample_info['final_logits_sha256'][:12]}...)")
    print(f"  Sample:\n---\n{sample_info['full_text']}\n---")

    final_pt = curve[-1]
    report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hardware": {
            "platform": platform.platform(),
            "cpu": _get_cpu_brand(),
            "vulkan_gpu": gpu0,
        },
        "model": {
            "dataset": "TinyShakespeare",
            "vocab_size": cfg.vocab_size,
            "num_layers": cfg.num_layers,
            "d_model": cfg.d_model,
            "n_heads": cfg.n_heads,
            "n_kv_heads": cfg.n_kv_heads,
            "head_dim": cfg.head_dim,
            "d_ff": cfg.d_ff,
            "seq_len": args.seq_len,
            "rope_layout": cfg.rope_layout,
            "total_params": total_params,
        },
        "training": {
            "steps": args.steps,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "grad_scale_shift": args.grad_scale_shift,
            "seed": args.seed,
            "total_time_s": round(train_s, 2),
            "ms_per_step": round((train_s * 1000.0) / args.steps, 1),
        },
        "determinism": {
            "cpu_gpu_verified_steps": parity_steps,
            "cpu_gpu_training_parity": parity_steps > 0,
            "step_weight_sha256": parity_hashes,
            "final_trained_weights_sha256": final_sha,
        },
        "overflow_telemetry": {
            "total_grad_near_sat": total_grad_near_sat,
            "total_weight_near_sat": total_weight_near_sat,
            "max_grad_abs_q16": max_grad_abs_q16,
            "max_grad_abs_float": round(max_grad_abs_q16 / 65536.0, 4),
            "max_weight_abs_q16": max_weight_abs_q16,
            "max_weight_abs_float": round(max_weight_abs_q16 / 65536.0, 4),
        },
        "final_comparison": {
            "q16_val_ppl": final_pt["q16_val_ppl"],
            "f64_val_ppl": final_pt["f64_val_ppl"],
            "ppl_delta": round(final_pt["q16_val_ppl"] - final_pt["f64_val_ppl"], 4),
            "ppl_ratio": final_pt["ppl_ratio"],
        },
        "curve": curve,
        "sample_generation": sample_info,
    }

    out_path = Path(args.report_path)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved report to {out_path.resolve()} (total training time: {train_s:.1f}s)")


if __name__ == "__main__":
    main()

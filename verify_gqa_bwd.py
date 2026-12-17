from __future__ import annotations

import argparse
import time
from typing import Any
import numpy as np

from decoder_1block_parity import NEAR_SAT_THRESH, Q_ONE, dequantize_q16
from kv_cache_gqa import DecoderConfig, build_multilayer_gqa_weights
from train_gqa_block import Float64GQATrainer, Q16GQATrainRuntime, emit_all_train_spv
from vk_matmul_runner import enumerate_gpus

Q16_MIN = -0x80000000
Q16_MAX = 0x7FFFFFFF


def _flatten_grads(grads: dict[str, Any]) -> dict[str, np.ndarray]:
    flat: dict[str, np.ndarray] = {
        "tok_emb": grads["tok_emb"],
        "final_norm_g": grads["final_norm_g"],
    }
    if "w_vocab" in grads:
        flat["w_vocab"] = grads["w_vocab"]
    for l_idx, lg in enumerate(grads["layers"]):
        for k, arr in lg.items():
            flat[f"layer_{l_idx}.{k}"] = arr
    return flat


def _grad_metrics(
    q16_scaled: np.ndarray, f64_ref: np.ndarray, grad_scale_shift: int
) -> dict[str, float | int]:
    scale = float(1 << grad_scale_shift)
    q_unscaled = dequantize_q16(q16_scaled) / scale
    ref = np.asarray(f64_ref, dtype=np.float64)
    diff = np.abs(q_unscaled - ref)

    q_flat = q_unscaled.ravel()
    r_flat = ref.ravel()
    qn = float(np.linalg.norm(q_flat))
    rn = float(np.linalg.norm(r_flat))
    cos_sim = float(np.dot(q_flat, r_flat) / (qn * rn)) if (qn > 0.0 and rn > 0.0) else 1.0

    abs_i64 = np.abs(np.asarray(q16_scaled, dtype="<i4").astype(np.int64))
    ref_scaled = np.round(ref * scale * Q_ONE)
    wrap = int(np.sum((ref_scaled < Q16_MIN) | (ref_scaled > Q16_MAX)))
    near_sat = int(np.sum(abs_i64 >= NEAR_SAT_THRESH))
    return {
        "cos": cos_sim,
        "mae": float(np.mean(diff)),
        "max_abs": float(np.max(diff)),
        "wrap": wrap,
        "near_sat": near_sat,
    }


def _finite_diff_check_f64_trainer(with_qkv_bias: bool = True, tie_emb: bool = False) -> None:
    """Sanity-checks Float64GQATrainer analytical gradients against central finite differences."""
    cfg = DecoderConfig(
        vocab_size=8,
        num_layers=2,
        d_model=8,
        n_heads=2,
        n_kv_heads=1,
        head_dim=4,
        d_ff=12,
        max_seq_len=16,
        mlp_act="silu",
        rope_layout="half_split",
        tie_word_embeddings=tie_emb,
    )
    weights = build_multilayer_gqa_weights(cfg, seed=123, with_qkv_bias=with_qkv_bias)
    trainer = Float64GQATrainer(cfg, weights)
    inp = [1, 3, 2, 5]
    tgt = [3, 2, 5, 4]
    _, _, grads = trainer.forward_backward(inp, tgt)

    h = 1e-6
    rng = np.random.default_rng(99)
    max_err = 0.0

    def check_tensor(param: np.ndarray, grad: np.ndarray, name: str) -> None:
        nonlocal max_err
        flat_p = param.ravel()
        flat_g = grad.ravel()
        idxs = rng.choice(flat_p.size, size=min(6, flat_p.size), replace=False)
        for idx in idxs:
            orig = flat_p[idx]
            flat_p[idx] = orig + h
            lp = trainer.forward_loss(inp, tgt)
            flat_p[idx] = orig - h
            lm = trainer.forward_loss(inp, tgt)
            flat_p[idx] = orig
            fd = (lp - lm) / (2.0 * h)
            err = abs(fd - float(flat_g[idx]))
            max_err = max(max_err, err)
            assert err < 1e-6, f"FD mismatch on {name}[{idx}]: ana={flat_g[idx]}, fd={fd}, err={err}"

    check_tensor(trainer.tok_emb, grads["tok_emb"], "tok_emb")
    check_tensor(trainer.final_norm_g, grads["final_norm_g"], "final_norm_g")
    if not tie_emb:
        check_tensor(trainer.w_vocab, grads["w_vocab"], "w_vocab")
    for l_idx, lw in enumerate(trainer.layers):
        for k, arr in lw.items():
            check_tensor(arr, grads["layers"][l_idx][k], f"layer_{l_idx}.{k}")

    print(
        f"Float64GQATrainer finite-diff sanity (qkv_bias={with_qkv_bias}, tie={tie_emb}): "
        f"max_err={max_err:.2e} -> OK"
    )


def run_verification(
    *,
    with_qkv_bias: bool,
    tie_word_embeddings: bool,
    grad_scale_shift: int,
    seed: int = 2026,
) -> None:
    cfg = DecoderConfig(
        vocab_size=32,
        num_layers=2,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ff=64,
        max_seq_len=64,
        mlp_act="silu",
        rope_theta=1000000.0,
        rope_layout="half_split",
        tie_word_embeddings=tie_word_embeddings,
    )
    weights = build_multilayer_gqa_weights(cfg, seed=seed, with_qkv_bias=with_qkv_bias)

    rng = np.random.default_rng(seed + 1)
    seq_len = 16
    tokens = [int(t) for t in rng.integers(0, cfg.vocab_size, size=seq_len + 1)]
    input_tokens = tokens[:-1]
    target_tokens = tokens[1:]

    gpus = enumerate_gpus()
    spv_bundle = emit_all_train_spv(rope_layout=cfg.rope_layout) if gpus else None
    targets: list[tuple[str, int | None]] = [("CPU", None)] + [
        (f"GPU {int(g['index'])} ({g['name']})", int(g["index"])) for g in gpus
    ]

    print(
        f"\n=== GQA Full Backward Verification (layers={cfg.num_layers}, d={cfg.d_model}, "
        f"heads={cfg.n_heads}/{cfg.n_kv_heads}, seq={seq_len}, rope={cfg.rope_layout}, "
        f"qkv_bias={with_qkv_bias}, tie_emb={tie_word_embeddings}, scale=2^{grad_scale_shift}) ==="
    )

    results: dict[str, dict[str, Any]] = {}
    for name, dev_idx in targets:
        t0 = time.perf_counter()
        rt = Q16GQATrainRuntime(cfg, weights, device_idx=dev_idx, spv_bundle=spv_bundle)
        try:
            loss, ppl, logits, grads, hashes = rt.forward_backward(
                input_tokens, target_tokens, grad_scale_shift=grad_scale_shift
            )
        finally:
            rt.close()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        results[name] = {
            "loss": loss,
            "ppl": ppl,
            "logits": logits,
            "grads": grads,
            "hashes": hashes,
            "ms": dt_ms,
        }
        print(
            f"  {name:<26} | {dt_ms:7.1f} ms | loss={loss:.6f} | ppl={ppl:.3f} | "
            f"logits={hashes['logits'][:12]}..."
        )

    # Assert 100% CPU <-> GPU SHA-256 bit-for-bit parity on logits and every parameter gradient
    cpu_hashes = results["CPU"]["hashes"]
    if len(results) > 1:
        for name, res in results.items():
            if name == "CPU":
                continue
            for key, h_cpu in cpu_hashes.items():
                h_oth = res["hashes"][key]
                if h_cpu != h_oth:
                    raise AssertionError(
                        f"CPU vs {name} divergence on '{key}': CPU={h_cpu} vs {name}={h_oth}"
                    )
        print(
            f"  CPU <-> GPU Parity         : 100% SHA-256 bit-for-bit match across logits + "
            f"all {len(cpu_hashes) - 1} parameter gradients!"
        )
    else:
        print("  CPU <-> GPU Parity         : CPU only (no Vulkan GPUs detected)")

    # Compare unscaled Q16.16 gradients against Float64GQATrainer
    f64_trainer = Float64GQATrainer(cfg, weights)
    f64_loss, _, f64_grads = f64_trainer.forward_backward(input_tokens, target_tokens)
    q16_flat = _flatten_grads(results["CPU"]["grads"])
    f64_flat = _flatten_grads(f64_grads)

    print(
        f"  Loss vs float64            : q16={results['CPU']['loss']:.6f} vs f64={f64_loss:.6f} "
        f"(|diff|={abs(results['CPU']['loss'] - f64_loss):.2e})"
    )
    print("  Per-parameter gradient accuracy vs float64:")
    min_cos = 1.0
    total_wrap = 0
    total_near_sat = 0
    for key in q16_flat:
        st = _grad_metrics(q16_flat[key], f64_flat[key], grad_scale_shift)
        min_cos = min(min_cos, float(st["cos"]))
        total_wrap += int(st["wrap"])
        total_near_sat += int(st["near_sat"])
        print(
            f"    {key:<22} | cos={st['cos']:.6f} | MAE={st['mae']:.2e} | "
            f"MaxAbs={st['max_abs']:.2e} | Wrap={st['wrap']} NearSat={st['near_sat']} | "
            f"sha={cpu_hashes[key][:10]}..."
        )
    print(
        f"  Summary                    : min_cos={min_cos:.6f} | total_wrap={total_wrap} | "
        f"total_near_sat={total_near_sat}"
    )
    assert min_cos > 0.99, f"Unexpectedly low gradient cosine similarity: {min_cos}"
    assert total_wrap == 0, f"Gradient wrap overflow detected: {total_wrap}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify full multi-layer GQA Q16.16 backward pass CPU <-> GPU parity and f64 accuracy."
    )
    parser.add_argument("--qkv-bias", action="store_true", help="Enable Q/K/V projection biases.")
    parser.add_argument("--tie-word-embeddings", action="store_true", help="Tie tok_emb and w_vocab.")
    parser.add_argument("--grad-scale-shift", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    print("Detected Vulkan GPUs:", enumerate_gpus())
    _finite_diff_check_f64_trainer(with_qkv_bias=True, tie_emb=False)
    _finite_diff_check_f64_trainer(with_qkv_bias=False, tie_emb=True)

    run_verification(
        with_qkv_bias=args.qkv_bias,
        tie_word_embeddings=args.tie_word_embeddings,
        grad_scale_shift=args.grad_scale_shift,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

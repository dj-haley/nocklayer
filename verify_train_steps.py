from __future__ import annotations

import copy
import math
import numpy as np

from kv_cache_gqa import DecoderConfig, build_multilayer_gqa_weights
from q32_optimizer import Float64AdamW, Q32AdamW, _vec_isqrt_u64
from train_gqa_block import Float64GQATrainer, Q16GQATrainRuntime, emit_all_train_spv
from vk_matmul_runner import enumerate_gpus


def _clone_weights(weights: dict) -> dict:
    return copy.deepcopy(weights)


def _verify_vec_isqrt() -> None:
    test_vals = np.array(
        [0, 1, 2, 3, 4, 9, 15, 16, 65535, 65536, (1 << 40) - 1, 1 << 40, (1 << 63) - 1, (1 << 64) - 1],
        dtype=np.uint64,
    )
    got = _vec_isqrt_u64(test_vals)
    for x, g in zip(test_vals, got):
        exp = math.isqrt(int(x))
        assert int(g) == exp, f"isqrt mismatch for {x}: got {g}, expected {exp}"
    print("Vectorized pure-integer binary restoring isqrt: OK")


def main() -> None:
    gpus = enumerate_gpus()
    print("Detected Vulkan GPUs:", gpus)
    if not gpus:
        raise RuntimeError("No Vulkan GPUs detected")
    gpu0 = gpus[0]
    gpu_idx = int(gpu0["index"])

    _verify_vec_isqrt()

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
        tie_word_embeddings=False,
    )
    init_weights = build_multilayer_gqa_weights(cfg, seed=2026, with_qkv_bias=True)

    num_steps = 10
    seq_len = 16
    grad_scale_shift = 4
    lr = 3e-3
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-6
    weight_decay = 0.01

    # Deterministic sequence batches (repeating structured patterns so loss drops cleanly)
    rng = np.random.default_rng(777)
    base_pattern = [int(t) for t in rng.integers(0, cfg.vocab_size, size=seq_len + 1)]
    batches = [(base_pattern[:-1], base_pattern[1:]) for _ in range(num_steps)]

    w_cpu = _clone_weights(init_weights)
    w_gpu = _clone_weights(init_weights)

    spv_bundle = emit_all_train_spv(rope_layout=cfg.rope_layout)

    rt_cpu = Q16GQATrainRuntime(cfg, w_cpu, device_idx=None, spv_bundle=None)
    rt_gpu = Q16GQATrainRuntime(cfg, w_gpu, device_idx=gpu_idx, spv_bundle=spv_bundle)
    opt_cpu = Q32AdamW(
        w_cpu,
        tie_word_embeddings=cfg.tie_word_embeddings,
        lr=lr,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        weight_decay=weight_decay,
    )
    opt_gpu = Q32AdamW(
        w_gpu,
        tie_word_embeddings=cfg.tie_word_embeddings,
        lr=lr,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        weight_decay=weight_decay,
    )

    f64_trainer = Float64GQATrainer(cfg, _clone_weights(init_weights))
    f64_opt = Float64AdamW(
        f64_trainer,
        lr=lr,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        weight_decay=weight_decay,
    )

    print(
        f"\n=== 10-Step Deterministic Training Parity "
        f"(Q32AdamW lr={lr}, scale=2^{grad_scale_shift}, CPU vs GPU 0 ({gpu0['name']}) vs Float64AdamW) ==="
    )
    print(f"  {'step':>4} | {'q16_loss':>10} | {'f64_loss':>10} | {'abs_diff':>10} | {'cpu==gpu_sha256'}")
    print("  " + "-" * 72)

    q16_losses: list[float] = []
    f64_losses: list[float] = []
    try:
        for step_idx, (inp, tgt) in enumerate(batches, start=1):
            loss_cpu, _, _, grads_cpu, hashes_cpu = rt_cpu.forward_backward(
                inp, tgt, grad_scale_shift=grad_scale_shift
            )
            loss_gpu, _, _, grads_gpu, hashes_gpu = rt_gpu.forward_backward(
                inp, tgt, grad_scale_shift=grad_scale_shift
            )

            # Verify exact gradient & logits parity before optimizer step
            if hashes_cpu != hashes_gpu:
                for k in hashes_cpu:
                    if hashes_cpu[k] != hashes_gpu[k]:
                        raise AssertionError(
                            f"Step {step_idx} gradient divergence on '{k}': "
                            f"CPU={hashes_cpu[k]} vs GPU={hashes_gpu[k]}"
                        )
            if loss_cpu != loss_gpu:
                raise AssertionError(f"Step {step_idx} loss divergence: CPU={loss_cpu} vs GPU={loss_gpu}")

            opt_cpu.step(grads_cpu, grad_scale_shift=grad_scale_shift)
            opt_gpu.step(grads_gpu, grad_scale_shift=grad_scale_shift)
            rt_cpu.sync_weights()
            rt_gpu.sync_weights()

            sha_cpu = opt_cpu.weights_sha256()
            sha_gpu = opt_gpu.weights_sha256()
            if sha_cpu != sha_gpu:
                raise AssertionError(
                    f"Step {step_idx} weight SHA-256 diverged: CPU={sha_cpu} vs GPU={sha_gpu}"
                )

            f64_loss, _, f64_grads = f64_trainer.forward_backward(inp, tgt)
            f64_opt.step(f64_grads)

            q16_losses.append(loss_cpu)
            f64_losses.append(f64_loss)
            abs_diff = abs(loss_cpu - f64_loss)
            print(
                f"  {step_idx:>4} | {loss_cpu:10.6f} | {f64_loss:10.6f} | {abs_diff:10.2e} | "
                f"MATCH ({sha_cpu[:16]}...)"
            )
    finally:
        rt_cpu.close()
        rt_gpu.close()

    assert q16_losses[-1] < q16_losses[0], (
        f"Expected Q16 loss to decrease: start={q16_losses[0]}, end={q16_losses[-1]}"
    )
    max_loss_diff = max(abs(a - b) for a, b in zip(q16_losses, f64_losses))
    print("\n=== Summary ===")
    print(f"  Q16.16 Loss        : {q16_losses[0]:.6f} -> {q16_losses[-1]:.6f} (delta={q16_losses[-1] - q16_losses[0]:+.6f})")
    print(f"  Float64 Loss       : {f64_losses[0]:.6f} -> {f64_losses[-1]:.6f} (delta={f64_losses[-1] - f64_losses[0]:+.6f})")
    print(f"  Max |Q16 - f64|    : {max_loss_diff:.2e}")
    print("  CPU <-> GPU Parity : 100% SHA-256 bit-for-bit match on master weights, Q16.16 weights, and loss across all 10 steps!")


if __name__ == "__main__":
    main()

# Nocklayer: Deterministic Cross-Vendor Transformer Training & Inference via Nock-Jetted Fixed-Point SPIR-V

(DISCLAIMER: original paper has been updated to add the full 11 transformer operations. Please excuse any errors, as I used Gemini to help me add these additional operations and test results. The original paper was 100% my voice.)

GPUs in machine learning historically haven’t been deterministic or cross-vendor. This is my stab at tackling the two.

I’m going to break down why I chose the architecture I did for this project. Let’s start with Nock.

What is Nock? It’s unsigned integers and pairs of them built into binary trees. Those representations are both code and data. Nock has operations (opcodes) that are deterministic math, of which there are no non-deterministic loopholes. There are 12 opcodes total (indexed 0-11), one of which (11) allows you to push heavy math down to lower-level languages (such as SPIR-V, more on this later) so that the math is performed faster. But, it still has to give back the exact same deterministic result the Nock code would. This is called a jet.

Nock acts as the contract and dispatch layer for all 11 transformer operations that I added: 8 forward (`matmul`, `rmsnorm`, `softmax`, `rope`, `silu`, `gelu`, `add`, `mul`) and 3 backward (`silu_bwd`, `softmax_bwd`, `rmsnorm_bwd`). I placed parity checks along the way verifying every result. Nock performing these operations would be incredibly slow, especially since Nock purposefully only increments by 1. Therefore, I used jets to push these operations down to a lower level language for speed.

So if I’m sending operations downstream, what is the rest of Nock doing? It’s acting as the exact fixed-point Q16.16 (32-bit) math contract. That matters because floating-point math is where cross-GPU drift comes from. Down at the hardware level, GPUs already do 32-bit math all day long, and Q16.16 is just a 32-bit fixed-point number built out of those exact hardware operations. Both fixed-point and floating-point are just different ways of using the hardware's math units, and fixed-point keeps the numbers locked down.

Here’s the kicker: if you stick to fixed-point, you can get deterministic results across different GPUs. A lot of numbers you work with in a model can be represented in fixed-point as approximations. By scaling with Q16.16 (65,536), you can do the math in fixed-point down at the hardware level and convert back when you need to read it. If a running total gets big enough to need more room (like Q32.32, 64-bit) you can keep that wider total while summing things up and shift back down to Q16.16 when you’re done, while the hardware still handles those values in 32-bit pieces.

So why are approximations allowed? Won’t it break something? Those are fair questions to ask. The answer is no, because as long as different GPUs run the exact same fixed-point operations, they approximate the same way every time. Which brings us to the other missing piece of the puzzle that makes GPU determinism realistic: SPIR-V.

SPIR-V is an open-source intermediate language that most GPUs support (like NVIDIA, AMD, Intel, and Apple through translation layers). It gives you operations that run right in a GPU's compute shaders (what’s responsible for doing computation on a GPU). By generating SPIR-V directly from Python in my setup, I picked the exact operations needed for my transformer operations and kept all of them fixed-point.

So to pull back and look at the whole stack: a transformer operation is packed into Nock, sent down to SPIR-V to do the math deterministically, and verified against the fixed-point rules across devices. That’s it.

If you want to see how this works under the hood, the prototype and cross-GPU parity checks are in the repo. More specifically, run `verify_cross_gpu.py` and `decoder_1block_parity.py`. The first script runs basic matrix multiplication operations and hashes the output across CPUs and GPUs (whatever it detects on your computer), and the second hashes each step of a 1-block decoder and checks it across CPUs and GPUs. You’ll see that the hashes match across the devices, which means determinism. From there, you can run `decoder_gqa_kv.py` to check a multi-layer Grouped-Query Attention decoder with a KV cache, `run_qwen_q16.py` to run a real pretrained `Qwen/Qwen2.5-0.5B-Instruct` checkpoint end-to-end with CPU and GPU SHA-256 parity checks, or `train_small_lm.py` to train a small GQA language model from scratch on TinyShakespeare and compare deterministic Q16.16 perplexity directly against Float64. There’s optimizations that could be made in different languages, but I figured Python is the easiest to follow for both Nock and SPIR-V understanding.

## UPDATE:

Once matrix multiplication was working, the next step was building out the full transformer forward and backward stack under the exact same rules. All 11 jetted operators (8 forward + 3 backward) are implemented in pure-integer SPIR-V 1.3 (`OpCapability Shader` only, no floating-point instructions and no `Int64` hardware dependency) and validated with `spirv-val --target-env vulkan1.2`. Every operator shares the same Q16.16 (`65,536`) contract across the Python spec, CPU jet, and Vulkan GPU, using explicit multi-word 32-bit integer math (`OpSMulExtended`, `OpUMulExtended`, `OpIAddCarry`, `OpISubBorrow`) and round-half-up shifts (`+ 0x8000 >> 16`). On the forward pass, each op has its own 4-byte Nock opcode 11 tag: `MATM` (`matmul`, plus a `64×1` M=1 GEMV shader for single-token decode), `RMSN` (`rmsnorm` with integer `isqrt`, an `eps_q32 >= 1` guard, and optional `gamma`), `SOFT` (`softmax` via range reduction, an embedded exp2 lookup table, and linear interpolation), `ROPE` (`rope` with Q7.24 trig tables supporting both `adjacent` and HuggingFace `half_split` layouts), `SILU` and `GELU` (fixed-point LUT/interpolated activations), `ADDQ` (residual add), and `MULQ` (element-wise multiply). For the backward pass, `matmul`, `rope` (called with `-sin_q24`, the exact rotation transpose), `add`, and `mul` are reused directly, so training only needed 3 additional backward kernels: `SLBW` (`silu_bwd`), `SMBW` (`softmax_bwd`), and `RMBW` (`rmsnorm_bwd`, computing both `dx` and `dgamma` in a single command buffer using the exact same `isqrt` contract as forward RMSNorm).

Moving from toy matrices to a real half-billion parameter model immediately exposed the bottlenecks, and I had to fix them without breaking Nock as the contract. Packing big tensors into Nock atoms via Python big ints was way too slow, so I added vectorized `np.uint64` limb packing directly on `NockArena` (`atom_from_i32_array` / `atom_to_i32_array`), keeping the exact canonical Nock atom format while running 3,552× faster on an `896 × 4864` weight matrix (`0.72 ms` to pack, `1.31 ms` to unpack). Instead of repacking weights every token, `NockArena` now packs weights once at startup and uses `checkpoint()` / `restore()` to wipe ephemeral activations after each step. On the Vulkan side, `VulkanMatmulContext` caches immutable weight buffers on the GPU keyed by their Nock arena ref (`1,884.3 MB` resident, hitting 100% cache hits during decode — 2,535 hits vs. 169 misses across 16 generated tokens), reuses pre-allocated command buffers and descriptor sets across all 11 runners with zero-copy `memoryview` transfers, and automatically switches to the `64×1` GEMV shader when `M = 1`. Every tensor compute kernel still goes through Nock opcode 11 against canonical arena refs, so Nock stays the exact deterministic contract while the GPU does the heavy lifting (structural glue like embedding lookup, head reshapes, causal mask fill, argmax, and host `Q32AdamW` run in deterministic integer NumPy). Right now the Nock opcode-11 fallback formula is a `[1, 0]` stub defining the canonical noun and dispatch boundary, while the executable fixed-point contract is enforced by the pure-integer Python reference specs.

To prove this works on real weights and not just synthetic tests, I ran `Qwen/Qwen2.5-0.5B-Instruct` (24 layers, 494,032,768 parameters, `1.84 GiB` in Q16.16, GQA 14/2, `head_dim=64`, `d_model=896`, `d_ff=4864`, `vocab=151,936`, Q/K/V biases, `rope_theta=1e6`, `half_split` RoPE, `rms_norm_eps=1e-6`, tied embeddings) on an Apple A18 Pro with 8 GB of unified memory (`hf_qwen_loader.py` decodes BF16 `safetensors` in pure NumPy with no PyTorch or Transformers required, loading in `7.49 s` with 0 clamped weights and `max |w| = 214.0`; peak process RSS stayed at `3,946.5 MB` even when running both CPU and GPU back-to-back). On `"The capital of France is"` (16 new tokens), it generated `" Paris. It is the largest city in Europe and the third largest city in the"` with 100% CPU ↔ GPU SHA-256 parity across all 16 steps (432 layer hashes, 16 KV cache hashes, and 16 logits hashes — step 0 `dae7860b2815...`, step 15 `adc0c1b60027...`). On a chat-formatted prompt `"What is 2 + 2? Answer in one sentence."`, it replied `"2 + 2 equals 4."` and stopped cleanly on EOS `<|im_end|>`, again with 100% CPU ↔ GPU SHA-256 parity across all 9 steps (243 layer hashes, step 0 `0a2f5dbd8190...`, step 8 `798a78a2336c...`). Across both runs there were 0 overflows and 0 near-saturation elements; the residual stream peaked at `layer_17` at `1580.01` (`4.82%` of `INT32_MAX`, leaving over 20× headroom). On latency, the Apple A18 Pro GPU ran decode at `966.2 ms/tok` average (`754.6 ms` min) vs. `3,435.8 ms/tok` on CPU (3.56× faster) on the completion prompt, and `26.83 s` vs. `54.66 s` prefill (2.04× faster) and `1,042.1 ms/tok` vs. `3,219.5 ms/tok` decode (3.09× faster, `691.7 ms` min) on the 21-token chat prompt.

With inference proven, the obvious question was: can you actually *train* a transformer in pure fixed-point without gradients underflowing or accuracy falling apart? In Q16.16, 1 ULP is `1 / 65,536` (`~1.5e-5`), so small learning-rate updates would round to zero if you tried to update Q16.16 weights directly. The fix is the same trick mixed-precision training uses, just done in pure integers: keep `Q32.32` (`int64`) master weights in `Q32AdamW` (using exact integer bias correction and a vectorized 32-iteration binary restoring integer square root, zero floating-point ops in the update rule), scale cross-entropy `d_logits` by a power-of-2 shift (`2^4 = 16×`) during the backward pass so dividing by sequence length doesn't underflow Q16.16, unscale exactly back into Q32.32 before the optimizer step, and sync the updated master weights back to active Q16.16 weights. To test it end-to-end, I trained a 2-layer GQA language model (82,624 parameters, `d_model=64`, `heads=4/2`, `d_ff=128`, `seq_len=64`, `half_split` RoPE) from scratch on TinyShakespeare (`train_small_lm.py`, 300 steps, `lr=3e-3`) alongside an identical `Float64` reference (`Float64GQATrainer + Float64AdamW`) from the exact same initial weights and batch stream. Every checked training step had 100% CPU ↔ Apple A18 Pro GPU SHA-256 parity on gradients, Q32.32 master weights, active Q16.16 weights, and loss, with 0 overflow or near-saturation events (`max|g| = 6.26`, `max|w| = 1.89`), final trained weights hash `f18a5634798a...`, and 100% CPU == GPU parity when generating 80 characters from the trained model (`logits=1527bfdf98c2...`). Most importantly, deterministic Q16.16 tracked Float64 validation perplexity within ~1% the entire way down (`11.621` vs. `11.766` at step 300):
| Step | Nock/Q16.16 Val PPL | Float64 Val PPL | Ratio (Q16 / f64) | Trained Weights SHA-256 |
|---:|---:|---:|---:|---|
| 0 | `132.112` | `132.112` | `1.00000` | `335828b782a5...` |
| 50 | `16.836` | `16.854` | `0.99894` | `19bbbea5bdd3...` |
| 100 | `14.043` | `14.060` | `0.99880` | `14ecc70d3751...` |
| 150 | `13.534` | `13.552` | `0.99867` | `9e4de6a1429b...` |
| 200 | `12.561` | `12.653` | `0.99272` | `14c4f581e445...` |
| 250 | `11.795` | `11.790` | `1.00037` | `0fde6c55355f...` |
| **300** | **`11.621`** | **`11.766`** | **`0.98771`** | `f18a5634798a...` |

To verify true cross-vendor, cross-OS determinism (not just CPU vs. GPU on one machine), I ran the exact same test suite across two completely different stacks: **Apple A18 Pro** (macOS, arm64, MoltenVK) and **NVIDIA Tesla T4** (Linux EC2, x86_64, native NVIDIA Vulkan). Every single SHA-256 hash matched bit-for-bit across both machines: all 11 forward and backward SPIR-V kernels (`verify_cross_gpu.py`, `verify_bwd_kernels.py`, `decoder_gqa_kv.py`, `verify_gqa_bwd.py`, `verify_train_steps.py`), full 24-layer `Qwen/Qwen2.5-0.5B-Instruct` inference (exact same logits hashes `dae7860b2815...` / `adc0c1b60027...` and `0a2f5dbd8190...` / `798a78a2336c...` and identical generated text), and the full 300-step TinyShakespeare training run (exact same final trained weights SHA-256 `f18a5634798a...` and validation perplexity `11.621`). Cross-testing on Linux also caught and fixed a Python `vulkan` CFFI lifetime bug in `vk_rmsnorm_bwd_runner.py`, while all 13 `.spv` shaders themselves were already valid and bit-identical across vendors.

Now, where do we go from here? The same config and loader already generalize to larger Qwen2.5 models (1.5B–72B), Llama 3 / Mistral / SmolLM2 (since optional Q/K/V biases and untied `lm_head` weights are handled out of the box), and Qwen3 dense models once optional per-head QK-Norm is wired through the existing `rmsnorm` jet. A few practical caveats to keep in mind as this scales: `matmul`, `add`, `mul`, `rope`, and `rmsnorm` wrap mod 2^32 on Q16.16 overflow (0 wraps on Qwen2.5-0.5B with >20× headroom, though 7B–72B outlier models may need saturating ops or per-layer shift scales); RoPE Q7.24 tables are initialized once in host `float64` (identical across macOS arm64 and Linux x86_64 here, while integer CORDIC or checkpoint-shipped tables would close any theoretical `libm` tie-flip for 32K+ decentralized runs); and inference currently uses deterministic greedy `argmax` with standard unscaled RoPE and ChatML `--chat` formatting (Llama 3.1+ `rope_scaling` and Llama-3 chat headers are future additions). On the cross-vendor side, Apple Silicon ↔ NVIDIA is now verified end-to-end, leaving AMD and Intel Vulkan GPUs as open cross-vendor checks. Next up on the engineering side: adding shared-memory tiled SPIR-V matmul and command batching for faster prefill, and storing weights in `int8`/`int4` with deterministic in-shader dequantization to Q16.16 so 7B+ models fit easily on consumer unified memory. There’s distributed systems work that needs to be done to allow for cross-vendor centralized and decentralized compute, both training and inference. But the pieces are there, and I believe this is the MVP of proving these larger initiatives are possible.

And here’s what I’ll end with, my hypothesis supported by actual code: this framework allows for cross-vendor, decentralized GPU compute that’s verifiable, reproducible, and deterministic. I believe the applications for this are huge. I welcome feedback and encourage building. See you out there.

You can reach me at [nocklayer@pm.me](mailto:nocklayer@pm.me)

---

## Script / Module Map

### SPIR-V 1.3 Emitters & Binaries (Pure-Integer, No Float / No `Int64`)
* `emit_q16_matmul_spv.py` (`q16_matmul.spv`, `q16_matmul_gemv.spv`) — Q16.16 matrix multiply (`8×8` 2D workgroups) and `M=1` GEMV (`64×1` 1D workgroups) with Q32.32 `OpSMulExtended`/`OpIAddCarry` accumulation and round-half-up shift.
* `emit_q16_rmsnorm_spv.py` (`q16_rmsnorm.spv`) — Row-wise Q16.16 RMSNorm with integer `isqrt`, `eps_q32 >= 1` guard, and affine `gamma`.
* `emit_q16_softmax_spv.py` (`q16_softmax.spv`) — Row-wise Q16.16 softmax using range reduction, embedded exp2 LUT, and linear interpolation.
* `emit_q16_rope_spv.py` (`q16_rope.spv`) — Rotary Position Embeddings with Q7.24 trig tables supporting both `adjacent` and `half_split` (`rotate_half`) layouts.
* `emit_q16_silu_spv.py` (`q16_silu.spv`) — Element-wise Q16.16 SiLU (`x * sigmoid(x)`).
* `emit_q16_gelu_spv.py` (`q16_gelu.spv`) — Element-wise Q16.16 GELU approximation.
* `emit_q16_add_spv.py` (`q16_add.spv`) — Element-wise Q16.16 residual addition.
* `emit_q16_mul_spv.py` (`q16_mul.spv`) — Element-wise Q16.16 multiply with round-half-up rescaling.

### Vulkan Compute Runners
* `vk_matmul_runner.py` — Vulkan device discovery, macOS `libvulkan.dylib` auto-loader, persistent GPU `b`-buffer weight cache (`preload_b` / `run_cached_b`), M=1 GEMV auto-dispatch, and pre-allocated command-buffer/descriptor reuse.
* `vk_rmsnorm_runner.py`, `vk_softmax_runner.py`, `vk_rope_runner.py`, `vk_silu_runner.py`, `vk_gelu_runner.py`, `vk_add_runner.py`, `vk_mul_runner.py` — Reusable Vulkan compute contexts for each operator with pre-allocated command buffers, descriptor sets, and zero-copy `memoryview` transfers.

### Nock Jets & Arena
* `nock_matmul_jet.py` — Flat `np.uint64` `NockArena` (vectorized `atom_from_i32_array` / `atom_to_i32_array`, `checkpoint()` / `restore()`), `NockEvaluator` (opcodes 0–11), and `%matmul` (`MATM`) jet with optional GPU weight caching by arena ref.
* `nock_rmsnorm_jet.py`, `nock_softmax_jet.py`, `nock_rope_jet.py`, `nock_silu_jet.py`, `nock_gelu_jet.py`, `nock_add_jet.py`, `nock_mul_jet.py` — Nock opcode 11 jets and CPU Q16.16 reference implementations for each operator.

### Decoder & KV Cache
* `kv_cache_gqa.py` — `DecoderConfig` (GQA, RoPE layout/theta, `eps_q32`, tied embeddings), per-layer `KVCache`, GQA head-group expansion, and synthetic weight builder.
* `decoder_gqa_block.py` — Single pre-norm GQA transformer decoder layer (Q16.16 Nock-jetted + float64 reference) with optional Q/K/V biases.
* `decoder_gqa_kv.py` — Multi-layer `Q16GQADecoderRuntime`, autoregressive prefill + decode loop, KV-cache vs. full-prefill equivalence check, and CPU ↔ GPU parity harness.
* `decoder_1block_parity.py` — Step-by-step traced 1-block Q16.16 decoder parity harness and float64 error telemetry.
* `decoder_q16.py` — Standalone early Q16.16 decoder prototype.

### HuggingFace Loader & Real-Model Runner
* `hf_qwen_loader.py` — Lightweight loader for HuggingFace Qwen2.5/Llama-family checkpoints (BF16 `safetensors` decoded in pure NumPy, tensor-by-tensor Q16.16 quantization, `QwenTokenizer` via `tokenizers`).
* `run_qwen_q16.py` — End-to-end CLI runner for deterministic real-model inference, per-layer Q16.16 dynamic range telemetry, and `--device both` CPU ↔ GPU SHA-256 parity verification.
* `qwen_eval_report.json` — Verified 2-prompt evaluation report on `Qwen/Qwen2.5-0.5B-Instruct` (CPU vs. Apple A18 Pro GPU).

### Backward SPIR-V Emitters, Runners & Jets (Training)
* `emit_q16_silu_bwd_spv.py` (`q16_silu_bwd.spv`), `vk_silu_bwd_runner.py`, `nock_silu_bwd_jet.py` — SiLU backward (`SLBW`) reusing the exact forward sigmoid LUT/interpolation contract.
* `emit_q16_softmax_bwd_spv.py` (`q16_softmax_bwd.spv`), `vk_softmax_bwd_runner.py`, `nock_softmax_bwd_jet.py` — Row-wise softmax backward (`SMBW`) with Q32.32 `p · dy` accumulation.
* `emit_q16_rmsnorm_bwd_spv.py` (`q16_rmsnorm_bwd_dx.spv`, `q16_rmsnorm_bwd_dgamma.spv`), `vk_rmsnorm_bwd_runner.py`, `nock_rmsnorm_bwd_jet.py` — Two-pass single-command-buffer RMSNorm backward (`RMBW`) computing both `dx` and `dgamma` with the exact forward 96-bit `sum_sq` + restoring `isqrt`.

### Training & Fixed-Point Optimizer
* `train_gqa_block.py` — Multi-layer GQA training forward-with-activations, full backward pass routed through all 11 Q16.16 Nock/Vulkan jets, integer cross-entropy `d_logits` with power-of-2 gradient scaling, `Q16GQATrainRuntime` (with `sync_weights()`), and `Float64GQATrainer`.
* `q32_optimizer.py` — Pure-integer `Q32AdamW` (`int64` Q32.32 master weights, vectorized binary restoring `isqrt`, decoupled weight decay), `Q32SGDMomentum`, and `Float64AdamW`.
* `train_small_lm.py` (`train_perplexity_report.json`) — End-to-end TinyShakespeare GQA language model training comparing Nock/Q16.16 vs. Float64 validation perplexity, CPU ↔ GPU training parity, and post-training greedy inference parity.

### Verification & Benchmarks
* `verify_cross_gpu.py` — Cross-device SHA-256 parity tests for Q16.16 matmul (including round-half-up ties and `INT32_MIN/MAX` extremes).
* `verify_arena_packing.py` — Bit-for-bit equivalence and throughput benchmark for vectorized `NockArena` limb packing vs. Python-int packing.
* `verify_rmsnorm.py`, `verify_softmax.py`, `verify_rope.py`, `verify_silu.py`, `verify_gelu.py`, `verify_add.py`, `verify_mul.py` — Per-operator forward CPU ↔ GPU SHA-256 parity, edge-case, and float64 accuracy suites.
* `verify_bwd_kernels.py`, `verify_gqa_bwd.py`, `verify_train_steps.py` — Training verification suites: all 3 backward kernels vs. analytical/finite-diff references, full multi-layer GQA backward gradient parity (`cos = 1.000000`), and 10-step `Q32AdamW` CPU ↔ GPU + Float64 parity.
* `measure_loss.py` (`loss_report.json`) — Numerical error evaluation (MSE, MAE, MaxAbs, MaxULP, KL divergence, overflow counts) vs. float64 across individual and chained ops.
* `bench_matmul.py` — Matmul throughput benchmark across CPU and detected Vulkan GPUs.

---

## Dependencies

### Python

* Python 3.10+
* **Core (operators, Nock arena, Vulkan runners, parity tests):** `numpy`, `vulkan` (Python CFFI bindings to the system Vulkan loader)
* **Optional (loading real HuggingFace checkpoints via `hf_qwen_loader.py` / `run_qwen_q16.py` — no `torch` or `transformers` required):** `safetensors`, `tokenizers`, `huggingface_hub`

Install into a virtual environment with `uv`:

```bash
uv venv
uv pip install numpy vulkan

# Optional: for running pretrained HuggingFace models (e.g., Qwen/Qwen2.5-0.5B-Instruct)
uv pip install safetensors tokenizers huggingface_hub
```

### System (Vulkan)

> **Disclaimer:** This project has only been tested on **Ubuntu** and **macOS**.

* **Linux (Ubuntu):** See the [Linux Setup](#linux-setup) section below.
* **macOS:** See the [macOS Setup](#macos-apple-silicon-setup) section below.

---

### Linux Setup

Linux uses native Vulkan drivers directly (no Metal translation layer or extra environment variables needed). Install the lightweight Vulkan loader, `vulkan-tools` (for `vulkaninfo`), and a Vulkan ICD driver for your GPU:

1. **Install Vulkan (Ubuntu / Debian):**
   ```bash
   sudo apt update
   sudo apt install libvulkan1 vulkan-tools mesa-vulkan-drivers
   ```
   * **NVIDIA GPUs:** The proprietary NVIDIA driver (`nvidia-driver`) already includes the NVIDIA Vulkan ICD; you only need the Vulkan loader (`libvulkan1`) and `vulkan-tools`.
   * *(Optional, full SDK)* For validation layers and shader debugging tools, you can instead install the LunarG Vulkan SDK from [vulkan.lunarg.com](https://vulkan.lunarg.com).

2. **Verify:**
   ```bash
   vulkaninfo --summary
   uv run python verify_cross_gpu.py
   ```

---

### macOS (Apple Silicon) Setup

macOS requires a Vulkan-over-Metal driver (**MoltenVK** via Homebrew, or **KosmicKrisp** / MoltenVK via the LunarG Vulkan SDK) and explicit ICD manifest discovery:

1. **Install Vulkan (choose one):**
   * **Homebrew (Lightweight):**
     ```bash
     brew install vulkan-loader vulkan-tools molten-vk
     ```
   * **LunarG Vulkan SDK:** Download and install the macOS SDK from [vulkan.lunarg.com](https://vulkan.lunarg.com) (includes KosmicKrisp, MoltenVK, and validation layers).

2. **Point the Vulkan loader to your installed ICD manifest:**
   ```bash
   ICD=$(find "$HOME/VulkanSDK" /usr/local /opt/homebrew \( -name "*kosmickrisp*icd.json" -o -name "*MoltenVK_icd.json" \) 2>/dev/null | head -n 1)
   export VK_DRIVER_FILES="$ICD"
   export VK_ICD_FILENAMES="$ICD"
   ```

3. **Verify:**
   ```bash
   uv run python verify_cross_gpu.py
   ```
   > **Note on `libvulkan.dylib`:** `vk_matmul_runner.py` automatically searches `$VULKAN_SDK/lib`, `/opt/homebrew/lib`, `/usr/local/lib`, and `~/VulkanSDK/*/macOS/lib` on macOS (working around macOS stripping `DYLD_*` variables under `uv run`). If you installed the Vulkan loader in a non-standard location, set `VULKAN_SDK` to its root directory.

---

## Quickstart / Verification

1. **Cross-GPU Q16.16 matmul parity:**
   ```bash
   uv run python verify_cross_gpu.py
   ```

2. **Vectorized `NockArena` limb packing parity & timing:**
   ```bash
   uv run python verify_arena_packing.py
   ```

3. **Synthetic multi-layer GQA + KV-cache parity (CPU ↔ GPU + KV==FullPrefill):**
   ```bash
   uv run python decoder_gqa_kv.py
   # Qwen2.5-style config (half_split RoPE, theta=1e6, Q/K/V biases, eps=1e-6):
   uv run python decoder_gqa_kv.py --rope-layout half_split --rope-theta 1000000 --qkv-bias --eps-q32 4295
   ```

4. **Real `Qwen/Qwen2.5-0.5B-Instruct` deterministic inference & CPU ↔ GPU SHA-256 parity:**
   ```bash
   # Raw completion with CPU vs. GPU parity + per-layer Q16.16 overflow telemetry:
   uv run python run_qwen_q16.py --prompt "The capital of France is" --max-new-tokens 16 --device both --telemetry

   # Chat-templated prompt (GPU only):
   uv run python run_qwen_q16.py --chat --prompt "What is 2 + 2? Answer in one sentence." --max-new-tokens 16 --device gpu
   ```

5. **Backward kernels, full GQA backward pass, and 10-step `Q32AdamW` training parity:**
   ```bash
   uv run python verify_bwd_kernels.py
   uv run python verify_gqa_bwd.py --qkv-bias --tie-word-embeddings
   uv run python verify_train_steps.py
   ```

6. **Train a small GQA LM from scratch on TinyShakespeare (Nock/Q16.16 vs. Float64 perplexity):**
   ```bash
   uv run python train_small_lm.py
   ```

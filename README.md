# Nocklayer: Deterministic Cross-Vendor Transformer Inference via Nock-Jetted Fixed-Point SPIR-V

GPUs in machine learning historically haven’t been deterministic or cross-vendor. This is my stab at tackling the two.

I’m going to break down why I chose the architecture I did for this project. Let’s start with Nock.

What is Nock? It’s unsigned integers and pairs of them built into binary trees. Those representations are both code and data. Nock has operations (opcodes) that are deterministic math, of which there are no non-deterministic loopholes. There are 12 opcodes total (indexed 0-11), one of which (11) allows you to push heavy math down to lower-level languages (such as SPIR-V, more on this later) so that the math is performed faster. But, it still has to give back the exact same deterministic result the Nock code would. This is called a jet.

Nock acts as the contract and dispatch layer for matrix multiplications, with parity checks verifying the results. Since most of training and inference is matrix multiplication (or at least a great place to start), I picked matrix multiplication as the initial jet to push down to a lower-level language for speed. Doing that purely in Nock would be way too slow, especially since Nock purposefully only increments by 1. Without opcode 11, building matrix multiplication out of that would be painfully slow.

> [AUTHOR NOTE: Update if desired — Nock opcode 11 now dispatches all 8 forward transformer operators (`matmul` + M=1 GEMV, `rmsnorm`, `softmax`, `rope`, `silu`, `gelu`, `add`, and `mul`), not just matrix multiplication.]

So if I’m sending matrix multiplication downstream, what is the rest of Nock doing? It’s acting as the exact fixed-point Q16.16 (32-bit) math contract. That matters because floating-point math is where cross-GPU drift comes from. Down at the hardware level, GPUs already do 32-bit math all day long, and Q16.16 is just a 32-bit fixed-point number built out of those exact hardware operations. Both fixed-point and floating-point are just different ways of using the hardware's math units, and fixed-point keeps the numbers locked down.

Here’s the kicker: if you stick to fixed-point, you can get deterministic results across different GPUs. A lot of numbers you work with in a model can be represented in fixed-point as approximations. By scaling with Q16.16 (65,536), you can do the math in fixed-point down at the hardware level and convert back when you need to read it. If a running total gets big enough to need more room (like Q32.32, 64-bit) you can keep that wider total while summing things up and shift back down to Q16.16 when you’re done, while the hardware still handles those values in 32-bit pieces.

So why are approximations allowed? Won’t it break something? Those are fair questions to ask. The answer is no, because as long as different GPUs run the exact same fixed-point operations, they approximate the same way every time. Which brings us to the other missing piece of the puzzle that makes GPU determinism realistic: SPIR-V.

SPIR-V is an open-source intermediate language that most GPUs support (like NVIDIA, AMD, Intel, and Apple through translation layers). It gives you operations that run right in a GPU's compute shaders (what’s responsible for doing computation on a GPU). By generating SPIR-V directly from Python in my setup, I picked the exact operations for matrix multiplication and kept all of them fixed-point.

So to pull back and look at the whole stack: a matrix multiplication is packed into Nock, sent down to SPIR-V to do the math deterministically, and verified against the fixed-point rules across devices. That’s it.

If you want to see how this works under the hood, the prototype and cross-GPU parity checks are in the repo. More specifically, run `verify_cross_gpu.py` and `decoder_1block_parity.py`. The first script runs basic matrix multiplication operations and hashes the output across CPUs and GPUs (whatever it detects on your computer), and the second hashes each step of a 1-block decoder and checks it across CPUs and GPUs. You’ll see that the hashes match across the devices, which means determinism. There’s optimizations that could be made in different languages, but I figured Python is the easiest to follow for both Nock and SPIR-V understanding.

> [AUTHOR NOTE: Update if desired — `decoder_1block_parity.py` now wires all 8 real Q16.16 operator jets (replacing the earlier toy stand-ins), and the repo also includes `decoder_gqa_kv.py` (multi-layer GQA + KV cache) and `run_qwen_q16.py` (full 24-layer `Qwen/Qwen2.5-0.5B-Instruct` inference with CPU ↔ GPU SHA-256 parity).]

Now, where do we go from here? There’s still operations like softmax, layer/RMS norm, etc. that need to be jetted so that multi-billion parameter models can actually be ran. I have basic speed benchmarks in the repo (in Python though, not exactly optimized), but there’s no way to really tell what the tradeoffs in speed are for this determinism until you’ve optimized and ran a larger model. There’s distributed systems work that needs to be done to allow for cross-vendor centralized and decentralized compute, both training and inference. But the pieces are there, and I believe this is the MVP of proving these larger initiatives are possible.

> [AUTHOR NOTE: Update if desired — softmax, RMSNorm, RoPE, SiLU, GELU, residual add, and element-wise multiply are now all jetted in pure-integer SPIR-V 1.3 and verified end-to-end on real pretrained `Qwen/Qwen2.5-0.5B-Instruct` (24 layers, 494M params) with 100% CPU ↔ GPU SHA-256 parity. See the drafting cheat-sheets below for exact numbers.]

### [DRAFT IN YOUR OWN WORDS: Full 8-Op Fixed-Point SPIR-V & Nock Jet Suite]

* **Key Facts:**
  * All 8 forward transformer operators are implemented in pure-integer **SPIR-V 1.3** (`OpCapability Shader` only — zero floating-point ops, zero `Int64` capability dependency) and validated with `spirv-val --target-env vulkan1.2`.
  * Unified Q16.16 (`<i4`, `Q_ONE = 65536 = 1 << 16`) contract across Python spec, CPU jet, and Vulkan GPU with explicit multi-word integer intermediates (`OpSMulExtended`, `OpUMulExtended`, `OpIAddCarry`, `OpISubBorrow`) and round-half-up shifts (`+ 0x8000 >> 16`).
  * Operators & distinct 4-byte Nock opcode 11 tags:
    * `MATM` (`matmul` + specialized `64×1` M=1 GEMV pipeline for autoregressive decode)
    * `RMSN` (`rmsnorm` with `eps_q32 >= 1` guard and integer `isqrt` + optional affine `gamma`)
    * `SOFT` (`softmax` via range reduction + embedded exp2 LUT + linear interpolation)
    * `ROPE` (`rope` using Q7.24 cos/sin tables, supporting both `adjacent` and HuggingFace `half_split` / `rotate_half` layouts with configurable `rope_theta`)
    * `SILU` (`silu` via fixed-point sigmoid LUT/interpolation), `GELU` (`gelu` via fixed-point tanh/CDF approximation)
    * `ADDQ` (residual `add`), `MULQ` (element-wise `mul` with Q32.32 -> Q16.16 round-half-up)
* **Files to Reference:** `emit_q16_*_spv.py`, `q16_*.spv`, `nock_*_jet.py`, `verify_*.py`, `measure_loss.py`, `loss_report.json`.

### [DRAFT IN YOUR OWN WORDS: Scaling the Nock Arena & Vulkan Runtime]

* **Key Facts:**
  * **Vectorized `NockArena` limb packing (`atom_from_i32_array` / `atom_to_i32_array`):** Copies `<i4` tensors directly into/out of flat `np.uint64` limbs without constructing Python big ints or bit-shift loops, preserving 100% canonical Nock atom semantics (little-endian, trailing-zero stripping, direct-atom threshold). Speedup: **3,552×** faster on an `896 × 4864` weight matrix (`0.72 ms` pack, `1.31 ms` unpack).
  * **Persistent weight arena (`checkpoint()` / `restore()`):** Model weights and trig tables are packed into `NockArena` once at runtime init; ephemeral per-token activations are reclaimed after every step via `arena.restore(weight_checkpoint)`, keeping memory bounded.
  * **Persistent GPU weight buffer cache & dispatch reuse:** `VulkanMatmulContext` caches immutable weight SSBOs keyed by Nock arena `b_ref < weight_checkpoint` (`1,884.3 MB` resident, 100% cache hit rate during decode — `2,535 hits / 169 misses` on 16-token generation), skips re-unpacking and re-uploading weights, reuses pre-allocated `VkCommandBuffer` and `VkDescriptorSet` across all 8 Vulkan runners, uses zero-copy `memoryview` transfers, and auto-dispatches the `64×1` M=1 GEMV shader on decode.
  * **Why Nock stays in the loop:** Every operator call still passes through Nock opcode 11 against canonical arena refs, keeping Nock as the exact deterministic contract while GPU execution approaches native throughput.
* **Files to Reference:** `nock_matmul_jet.py`, `verify_arena_packing.py`, `vk_matmul_runner.py`, `vk_*_runner.py`, `decoder_gqa_kv.py`.

### [DRAFT IN YOUR OWN WORDS: Real-Model Deterministic Inference (`Qwen2.5-0.5B-Instruct`)]

* **Hardware Tested:** Apple A18 Pro (CPU + Vulkan GPU 0 via MoltenVK on macOS arm64, 8 GB unified memory; peak process RSS `3,946.5 MB` / ~3.85 GB during `--device both`).
* **Model Specs (`Qwen/Qwen2.5-0.5B-Instruct`):** 24 layers, `494,032,768` params (`1.84 GiB` / `~2.0 GB` in Q16.16 `<i4`), GQA `14` query / `2` KV heads, `head_dim=64`, `d_model=896`, `d_ff=4864`, `vocab=151,936`, Q/K/V biases, `rope_theta=1e6`, `half_split` RoPE, `rms_norm_eps=1e-6` (`eps_q32=4295`), tied embeddings, loaded directly from BF16 `safetensors` in `7.49 s` with **0 clamped weights** (`max |w| = 214.0`).
* **Verified Prompt 1 (Raw Completion, 16 new tokens):**
  * Prompt (5 toks): `"The capital of France is"`
  * Output: `" Paris. It is the largest city in Europe and the third largest city in the"`
  * First / last logits SHA-256: `dae7860b2815...` (step 0) / `adc0c1b60027...` (step 15)
  * **CPU ↔ GPU Parity:** **100% exact SHA-256 parity** across all 16 steps (`432` layer hashes, `16` KV cache hashes, `16` logits hashes, `16` tokens).
  * **Q16.16 Dynamic Range:** Peak at `layer_17` = `1580.0111` (`103,547,607 / 2,147,483,647` = **4.82%** of `INT32_MAX`, **20.74×** headroom), **0** near-saturation elements, **0** wraps/clamps.
  * **Latency:** Decode GPU **`966.2 ms/tok`** avg (`962.6 ms` median, `754.6 ms` min) vs CPU `3,435.8 ms/tok` avg (**3.56× GPU speedup**).
* **Verified Prompt 2 (`--chat`, up to 16 new tokens, stopped cleanly on EOS `<|im_end|>`):**
  * Prompt (21 toks): `"What is 2 + 2? Answer in one sentence."`
  * Output: `"2 + 2 equals 4."` (9 tokens including EOS `151645`)
  * First / last logits SHA-256: `0a2f5dbd8190...` (step 0) / `798a78a2336c...` (step 8)
  * **CPU ↔ GPU Parity:** **100% exact SHA-256 parity** across all 9 steps (`243` layer hashes, `9` KV cache hashes, `9` logits hashes, `9` tokens).
  * **Q16.16 Dynamic Range:** Peak at `layer_17` = `1426.4606` (**4.35%** of `INT32_MAX`, **22.97×** headroom), **0** near-saturation elements, **0** wraps/clamps.
  * **Latency:** Prefill (21 toks) GPU **`26,827.6 ms`** vs CPU `54,663.4 ms` (**2.04× GPU speedup**); Decode GPU **`1,042.1 ms/tok`** avg (`691.7 ms` min) vs CPU `3,219.5 ms/tok` avg (**3.09× GPU speedup**).
* **Files to Reference:** `hf_qwen_loader.py`, `run_qwen_q16.py`, `qwen_eval_report.json`.

### [DRAFT IN YOUR OWN WORDS: Architecture Generalization & Next Steps]

* **Key Facts:**
  * The same `DecoderConfig` + `hf_qwen_loader.py` stack directly generalizes to larger **Qwen2.5** checkpoints (`1.5B`–`72B`), **Llama 3 / Mistral / SmolLM2** (optional Q/K/V biases and optional untied `lm_head.weight` are already handled), and **Qwen3 dense** models (by adding optional per-head QK-Norm via the existing `rmsnorm` jet).
  * **Next Steps / Future Work:**
    * Cross-vendor multi-GPU parity runs comparing SHA-256 hashes of `Qwen/Qwen2.5-0.5B-Instruct` across Apple Silicon, NVIDIA, AMD, and Intel Vulkan GPUs.
    * Shared-memory tiled SPIR-V matmul for faster long-context prefill (`M > 1`) and single-device/command-buffer batching across ops.
    * Compact `int8`/`int4` weight storage with deterministic in-shader dequantization to Q16.16 to fit 7B+ models on consumer unified memory.
    * Distributed verifiable inference and training across heterogeneous GPU clusters.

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

### Verification & Benchmarks
* `verify_cross_gpu.py` — Cross-device SHA-256 parity tests for Q16.16 matmul (including round-half-up ties and `INT32_MIN/MAX` extremes).
* `verify_arena_packing.py` — Bit-for-bit equivalence and throughput benchmark for vectorized `NockArena` limb packing vs. Python-int packing.
* `verify_rmsnorm.py`, `verify_softmax.py`, `verify_rope.py`, `verify_silu.py`, `verify_gelu.py`, `verify_add.py`, `verify_mul.py` — Per-operator CPU ↔ GPU SHA-256 parity, edge-case, and float64 accuracy suites.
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

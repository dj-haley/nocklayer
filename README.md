# Nocklayer: Deterministic Cross-Vendor Transformer Inference via Nock-Jetted Fixed-Point SPIR-V

GPUs in machine learning historically haven’t been deterministic or cross-vendor. This is my stab at tackling the two.

I’m going to break down why I chose the architecture I did for this project. Let’s start with Nock.

What is Nock? It’s unsigned integers and pairs of them built into binary trees. Those representations are both code and data. Nock has operations (opcodes) that are deterministic math, of which there are no non-deterministic loopholes. There are 12 opcodes total (indexed 0-11), one of which (11) allows you to push heavy math down to lower-level languages (such as SPIR-V, more on this later) so that the math is performed faster. But, it still has to give back the exact same deterministic result the Nock code would. This is called a jet.

Nock acts as the contract and dispatch layer for matrix multiplications, with parity checks verifying the results. Since most of training and inference is matrix multiplication (or at least a great place to start), I picked matrix multiplication as the initial jet to push down to a lower-level language for speed. Doing that purely in Nock would be way too slow, especially since Nock purposefully only increments by 1. Without opcode 11, building matrix multiplication out of that would be painfully slow.

So if I’m sending matrix multiplication downstream, what is the rest of Nock doing? It’s acting as the exact fixed-point Q16.16 (32-bit) math contract. That matters because floating-point math is where cross-GPU drift comes from. Down at the hardware level, GPUs already do 32-bit math all day long, and Q16.16 is just a 32-bit fixed-point number built out of those exact hardware operations. Both fixed-point and floating-point are just different ways of using the hardware's math units, and fixed-point keeps the numbers locked down.

Here’s the kicker: if you stick to fixed-point, you can get deterministic results across different GPUs. A lot of numbers you work with in a model can be represented in fixed-point as approximations. By scaling with Q16.16 (65,536), you can do the math in fixed-point down at the hardware level and convert back when you need to read it. If a running total gets big enough to need more room (like Q32.32, 64-bit) you can keep that wider total while summing things up and shift back down to Q16.16 when you’re done, while the hardware still handles those values in 32-bit pieces.

So why are approximations allowed? Won’t it break something? Those are fair questions to ask. The answer is no, because as long as different GPUs run the exact same fixed-point operations, they approximate the same way every time. Which brings us to the other missing piece of the puzzle that makes GPU determinism realistic: SPIR-V.

SPIR-V is an open-source intermediate language that most GPUs support (like NVIDIA, AMD, Intel, and Apple through translation layers). It gives you operations that run right in a GPU's compute shaders (what’s responsible for doing computation on a GPU). By generating SPIR-V directly from Python in my setup, I picked the exact operations for matrix multiplication and kept all of them fixed-point.

So to pull back and look at the whole stack: a matrix multiplication is packed into Nock, sent down to SPIR-V to do the math deterministically, and verified against the fixed-point rules across devices. That’s it.

If you want to see how this works under the hood, the prototype and cross-GPU parity checks are in the repo. More specifically, run `verify_cross_gpu.py` and `decoder_1block_parity.py`. The first script runs basic matrix multiplication operations and hashes the output across CPUs and GPUs (whatever it detects on your computer), and the second hashes each step of a 1-block decoder and checks it across CPUs and GPUs. You’ll see that the hashes match across the devices, which means determinism. There’s optimizations that could be made in different languages, but I figured Python is the easiest to follow for both Nock and SPIR-V understanding.

Now, where do we go from here? There’s still operations like softmax, layer/RMS norm, etc. that need to be jetted so that multi-billion parameter models can actually be ran. I have basic speed benchmarks in the repo (in Python though, not exactly optimized), but there’s no way to really tell what the tradeoffs in speed are for this determinism until you’ve optimized and ran a larger model. There’s distributed systems work that needs to be done to allow for cross-vendor centralized and decentralized compute, both training and inference. But the pieces are there, and I believe this is the MVP of proving these larger initiatives are possible.

And here’s what I’ll end with, my hypothesis supported by actual code: this framework allows for cross-vendor, decentralized GPU compute that’s verifiable, reproducible, and deterministic. I believe the applications for this are huge. I welcome feedback and encourage building. See you out there.

You can reach me at [nocklayer@pm.me](mailto:nocklayer@pm.me)

---

## Dependencies

### Python

* Python 3.10+
* `numpy`
* `vulkan` (Python CFFI bindings to the system Vulkan loader)

Install into a virtual environment with `uv`:

```bash
uv venv
uv pip install numpy vulkan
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

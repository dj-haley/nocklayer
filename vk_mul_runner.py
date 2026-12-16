from __future__ import annotations

import numpy as np

from vk_add_runner import _VulkanBinaryElemContext, enumerate_gpus, resolve_device


class VulkanMulContext(_VulkanBinaryElemContext):
    """Reusable Vulkan compute context for deterministic Q16.16 element-wise multiply."""

    def __init__(
        self,
        spv_words: np.ndarray,
        device_idx: int = 0,
        local_size_x: int = 64,
    ) -> None:
        super().__init__(
            spv_words=spv_words,
            app_name="q16_mul",
            device_idx=device_idx,
            local_size_x=local_size_x,
        )


def run_spv_q16_mul(
    spv_words: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    device_idx: int = 0,
    local_size_x: int = 64,
) -> np.ndarray:
    ctx = VulkanMulContext(
        spv_words=spv_words, device_idx=device_idx, local_size_x=local_size_x
    )
    try:
        return ctx.run(a, b)
    finally:
        ctx.close()


__all__ = [
    "VulkanMulContext",
    "enumerate_gpus",
    "resolve_device",
    "run_spv_q16_mul",
]

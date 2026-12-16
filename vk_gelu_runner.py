from __future__ import annotations

import numpy as np

from vk_silu_runner import _VulkanUnaryElemContext, enumerate_gpus, resolve_device


class VulkanGeluContext(_VulkanUnaryElemContext):
    """Reusable Vulkan compute context for deterministic Q16.16 GELU."""

    def __init__(
        self,
        spv_words: np.ndarray,
        device_idx: int = 0,
        local_size_x: int = 64,
    ) -> None:
        super().__init__(
            spv_words=spv_words,
            app_name="q16_gelu",
            device_idx=device_idx,
            local_size_x=local_size_x,
        )


def run_spv_q16_gelu(
    spv_words: np.ndarray,
    x: np.ndarray,
    device_idx: int = 0,
    local_size_x: int = 64,
) -> np.ndarray:
    ctx = VulkanGeluContext(
        spv_words=spv_words, device_idx=device_idx, local_size_x=local_size_x
    )
    try:
        return ctx.run(x)
    finally:
        ctx.close()


__all__ = [
    "VulkanGeluContext",
    "enumerate_gpus",
    "resolve_device",
    "run_spv_q16_gelu",
]

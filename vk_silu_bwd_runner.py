from __future__ import annotations

import numpy as np

from vk_add_runner import _VulkanBinaryElemContext, enumerate_gpus, resolve_device


class VulkanSiluBwdContext(_VulkanBinaryElemContext):
    """Reusable Vulkan compute context for deterministic Q16.16 SiLU backward (x, dy -> dx)."""

    def __init__(
        self,
        spv_words: np.ndarray,
        device_idx: int = 0,
        local_size_x: int = 64,
    ) -> None:
        super().__init__(
            spv_words=spv_words,
            app_name="q16_silu_bwd",
            device_idx=device_idx,
            local_size_x=local_size_x,
        )


def run_spv_q16_silu_bwd(
    spv_words: np.ndarray,
    x: np.ndarray,
    dy: np.ndarray,
    device_idx: int = 0,
    local_size_x: int = 64,
) -> np.ndarray:
    ctx = VulkanSiluBwdContext(
        spv_words=spv_words,
        device_idx=device_idx,
        local_size_x=local_size_x,
    )
    try:
        return ctx.run(x, dy)
    finally:
        ctx.close()


__all__ = [
    "VulkanSiluBwdContext",
    "enumerate_gpus",
    "resolve_device",
    "run_spv_q16_silu_bwd",
]

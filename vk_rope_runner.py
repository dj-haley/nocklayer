from __future__ import annotations

import math
import numpy as np

from emit_q16_rope_spv import build_rope_tables_q24
from vk_matmul_runner import (
    _create_host_buffer,
    _create_instance,
    _find_compute_queue_family,
    _read_buffer,
    _write_buffer,
    enumerate_gpus,
    resolve_device,
    vk,
)


class VulkanRopeContext:
    """Reusable Vulkan compute context for deterministic Q16.16 RoPE."""

    def __init__(
        self,
        spv_words: np.ndarray,
        device_idx: int = 0,
        local_size_x: int = 64,
    ) -> None:
        self.device_idx = int(device_idx)
        self.local_size_x = int(local_size_x)

        spv_u32 = np.asarray(spv_words, dtype="<u4").ravel()
        spv_bytes = spv_u32.tobytes()

        self.instance = _create_instance(app_name="q16_rope")
        phys_devices = vk.vkEnumeratePhysicalDevices(self.instance)
        if self.device_idx < 0 or self.device_idx >= len(phys_devices):
            vk.vkDestroyInstance(self.instance, None)
            raise IndexError(
                f"device_idx={self.device_idx} out of range (found {len(phys_devices)})"
            )

        self.phys_dev = phys_devices[self.device_idx]
        self.q_family = _find_compute_queue_family(self.phys_dev)

        q_prio = vk.ffi.new("float[]", [1.0])
        q_create_info = vk.VkDeviceQueueCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            queueFamilyIndex=self.q_family,
            queueCount=1,
            pQueuePriorities=q_prio,
        )

        dev_extensions: list[str] = []
        portability_subset_ext = getattr(
            vk,
            "VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME",
            "VK_KHR_portability_subset",
        )
        try:
            avail_dev_exts = {
                e.extensionName
                for e in vk.vkEnumerateDeviceExtensionProperties(self.phys_dev, None)
            }
        except Exception:
            avail_dev_exts = set()
        if portability_subset_ext in avail_dev_exts:
            dev_extensions.append(portability_subset_ext)

        dev_create_info = vk.VkDeviceCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            queueCreateInfoCount=1,
            pQueueCreateInfos=q_create_info,
            enabledExtensionCount=len(dev_extensions),
            ppEnabledExtensionNames=dev_extensions or None,
        )
        self.device = vk.vkCreateDevice(self.phys_dev, dev_create_info, None)
        self.queue = vk.vkGetDeviceQueue(self.device, self.q_family, 0)

        bindings = [
            vk.VkDescriptorSetLayoutBinding(
                binding=i,
                descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount=1,
                stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT,
            )
            for i in range(4)
        ]
        dsl_info = vk.VkDescriptorSetLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            bindingCount=len(bindings),
            pBindings=bindings,
        )
        self.desc_set_layout = vk.vkCreateDescriptorSetLayout(self.device, dsl_info, None)

        push_range = vk.VkPushConstantRange(
            stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT,
            offset=0,
            size=16,
        )
        pl_info = vk.VkPipelineLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            setLayoutCount=1,
            pSetLayouts=[self.desc_set_layout],
            pushConstantRangeCount=1,
            pPushConstantRanges=[push_range],
        )
        self.pipe_layout = vk.vkCreatePipelineLayout(self.device, pl_info, None)

        sm_info = vk.VkShaderModuleCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            codeSize=len(spv_bytes),
            pCode=spv_bytes,
        )
        self.shader_mod = vk.vkCreateShaderModule(self.device, sm_info, None)

        stage_info = vk.VkPipelineShaderStageCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            stage=vk.VK_SHADER_STAGE_COMPUTE_BIT,
            module=self.shader_mod,
            pName="main",
        )
        cp_info = vk.VkComputePipelineCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            stage=stage_info,
            layout=self.pipe_layout,
        )
        self.pipeline = vk.vkCreateComputePipelines(
            self.device, vk.VK_NULL_HANDLE, 1, [cp_info], None
        )[0]

        pool_size = vk.VkDescriptorPoolSize(
            type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=4,
        )
        dp_info = vk.VkDescriptorPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            maxSets=1,
            poolSizeCount=1,
            pPoolSizes=[pool_size],
        )
        self.desc_pool = vk.vkCreateDescriptorPool(self.device, dp_info, None)

        cp_pool_info = vk.VkCommandPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            queueFamilyIndex=self.q_family,
        )
        self.cmd_pool = vk.vkCreateCommandPool(self.device, cp_pool_info, None)

        self._buffers: dict[str, tuple[vk.VkBuffer, vk.VkDeviceMemory, int] | None] = {
            "x": None,
            "cos": None,
            "sin": None,
            "y": None,
        }

    def _ensure_buffer(
        self, key: str, req_bytes: int
    ) -> tuple[vk.VkBuffer, vk.VkDeviceMemory, int]:
        needed = max(int(req_bytes), 4)
        cur = self._buffers[key]
        if cur is not None and cur[2] >= needed:
            return cur
        if cur is not None:
            vk.vkDestroyBuffer(self.device, cur[0], None)
            vk.vkFreeMemory(self.device, cur[1], None)
        ssbo_usage = vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
        created = _create_host_buffer(self.phys_dev, self.device, needed, ssbo_usage)
        self._buffers[key] = created
        return created

    def run(
        self,
        x: np.ndarray,
        cos_q24: np.ndarray,
        sin_q24: np.ndarray,
        pos_offset: int = 0,
    ) -> np.ndarray:
        x_i32 = np.asarray(x, dtype="<i4")
        if x_i32.ndim not in (2, 3):
            raise ValueError(
                f"Expected 2D (seq_len, head_dim) or 3D (batch_heads, seq_len, head_dim), got {x_i32.shape}"
            )
        if x_i32.ndim == 2:
            batch_heads, seq_len, head_dim = 1, x_i32.shape[0], x_i32.shape[1]
        else:
            batch_heads, seq_len, head_dim = x_i32.shape

        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even, got {head_dim}")
        if pos_offset < 0:
            raise ValueError(f"pos_offset must be non-negative, got {pos_offset}")

        half_dim = head_dim // 2
        cos_i32 = np.asarray(cos_q24, dtype="<i4")
        sin_i32 = np.asarray(sin_q24, dtype="<i4")
        if cos_i32.ndim != 2 or sin_i32.ndim != 2 or cos_i32.shape != sin_i32.shape:
            raise ValueError(
                f"cos_q24 and sin_q24 must be 2D with matching shapes, got {cos_i32.shape} vs {sin_i32.shape}"
            )
        if cos_i32.shape[1] != half_dim:
            raise ValueError(
                f"Expected trig table width {half_dim}, got {cos_i32.shape[1]}"
            )
        if pos_offset + seq_len > cos_i32.shape[0]:
            raise ValueError(
                f"pos_offset + seq_len ({pos_offset + seq_len}) exceeds table length ({cos_i32.shape[0]})"
            )

        if x_i32.size == 0:
            return np.zeros(x_i32.shape, dtype="<i4")

        total_pairs = batch_heads * seq_len * half_dim
        x_bytes = x_i32.tobytes()
        cos_bytes = cos_i32.tobytes()
        sin_bytes = sin_i32.tobytes()
        y_bytes_len = len(x_bytes)

        buf_x, mem_x, range_x = self._ensure_buffer("x", len(x_bytes))
        buf_c, mem_c, range_c = self._ensure_buffer("cos", len(cos_bytes))
        buf_s, mem_s, range_s = self._ensure_buffer("sin", len(sin_bytes))
        buf_y, mem_y, range_y = self._ensure_buffer("y", y_bytes_len)

        _write_buffer(self.device, mem_x, x_bytes)
        _write_buffer(self.device, mem_c, cos_bytes)
        _write_buffer(self.device, mem_s, sin_bytes)
        _write_buffer(self.device, mem_y, b"\x00" * max(y_bytes_len, 4))

        vk.vkResetDescriptorPool(self.device, self.desc_pool, 0)
        ds_alloc = vk.VkDescriptorSetAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            descriptorPool=self.desc_pool,
            descriptorSetCount=1,
            pSetLayouts=[self.desc_set_layout],
        )
        desc_set = vk.vkAllocateDescriptorSets(self.device, ds_alloc)[0]

        buf_infos = [
            vk.VkDescriptorBufferInfo(buffer=b_handle, offset=0, range=buf_range)
            for b_handle, buf_range in (
                (buf_x, range_x),
                (buf_c, range_c),
                (buf_s, range_s),
                (buf_y, range_y),
            )
        ]
        writes = [
            vk.VkWriteDescriptorSet(
                sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                dstSet=desc_set,
                dstBinding=i,
                dstArrayElement=0,
                descriptorCount=1,
                descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pBufferInfo=[buf_infos[i]],
            )
            for i in range(4)
        ]
        vk.vkUpdateDescriptorSets(self.device, len(writes), writes, 0, None)

        vk.vkResetCommandPool(self.device, self.cmd_pool, 0)
        cb_alloc = vk.VkCommandBufferAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            commandPool=self.cmd_pool,
            level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount=1,
        )
        cmd_buf = vk.vkAllocateCommandBuffers(self.device, cb_alloc)[0]

        begin_info = vk.VkCommandBufferBeginInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            flags=vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        )
        vk.vkBeginCommandBuffer(cmd_buf, begin_info)

        host_to_compute_barrier = vk.VkMemoryBarrier(
            sType=vk.VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            srcAccessMask=vk.VK_ACCESS_HOST_WRITE_BIT,
            dstAccessMask=vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT,
        )
        vk.vkCmdPipelineBarrier(
            cmd_buf,
            vk.VK_PIPELINE_STAGE_HOST_BIT,
            vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,
            1,
            [host_to_compute_barrier],
            0,
            None,
            0,
            None,
        )

        vk.vkCmdBindPipeline(cmd_buf, vk.VK_PIPELINE_BIND_POINT_COMPUTE, self.pipeline)
        vk.vkCmdBindDescriptorSets(
            cmd_buf,
            vk.VK_PIPELINE_BIND_POINT_COMPUTE,
            self.pipe_layout,
            0,
            1,
            [desc_set],
            0,
            None,
        )
        dims_vals = vk.ffi.new(
            "uint32_t[4]", [total_pairs, seq_len, half_dim, int(pos_offset)]
        )
        vk.vkCmdPushConstants(
            cmd_buf,
            self.pipe_layout,
            vk.VK_SHADER_STAGE_COMPUTE_BIT,
            0,
            16,
            dims_vals,
        )

        gx = max(1, math.ceil(total_pairs / self.local_size_x))
        vk.vkCmdDispatch(cmd_buf, gx, 1, 1)

        compute_to_host_barrier = vk.VkMemoryBarrier(
            sType=vk.VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            srcAccessMask=vk.VK_ACCESS_SHADER_WRITE_BIT,
            dstAccessMask=vk.VK_ACCESS_HOST_READ_BIT,
        )
        vk.vkCmdPipelineBarrier(
            cmd_buf,
            vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            vk.VK_PIPELINE_STAGE_HOST_BIT,
            0,
            1,
            [compute_to_host_barrier],
            0,
            None,
            0,
            None,
        )

        vk.vkEndCommandBuffer(cmd_buf)

        submit_info = vk.VkSubmitInfo(
            sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO,
            commandBufferCount=1,
            pCommandBuffers=[cmd_buf],
        )
        vk.vkQueueSubmit(self.queue, 1, [submit_info], vk.VK_NULL_HANDLE)
        vk.vkQueueWaitIdle(self.queue)

        raw_out = _read_buffer(self.device, mem_y, y_bytes_len)
        return np.frombuffer(raw_out, dtype="<i4").reshape(x_i32.shape).copy()

    def close(self) -> None:
        if getattr(self, "device", None) is not None:
            vk.vkDeviceWaitIdle(self.device)
            for key in ("x", "cos", "sin", "y"):
                cur = self._buffers.get(key)
                if cur is not None:
                    vk.vkDestroyBuffer(self.device, cur[0], None)
                    vk.vkFreeMemory(self.device, cur[1], None)
                    self._buffers[key] = None
            if getattr(self, "cmd_pool", None) is not None:
                vk.vkDestroyCommandPool(self.device, self.cmd_pool, None)
                self.cmd_pool = None
            if getattr(self, "desc_pool", None) is not None:
                vk.vkDestroyDescriptorPool(self.device, self.desc_pool, None)
                self.desc_pool = None
            if getattr(self, "pipeline", None) is not None:
                vk.vkDestroyPipeline(self.device, self.pipeline, None)
                self.pipeline = None
            if getattr(self, "pipe_layout", None) is not None:
                vk.vkDestroyPipelineLayout(self.device, self.pipe_layout, None)
                self.pipe_layout = None
            if getattr(self, "shader_mod", None) is not None:
                vk.vkDestroyShaderModule(self.device, self.shader_mod, None)
                self.shader_mod = None
            if getattr(self, "desc_set_layout", None) is not None:
                vk.vkDestroyDescriptorSetLayout(self.device, self.desc_set_layout, None)
                self.desc_set_layout = None
            vk.vkDestroyDevice(self.device, None)
            self.device = None
        if getattr(self, "instance", None) is not None:
            vk.vkDestroyInstance(self.instance, None)
            self.instance = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def run_spv_q16_rope(
    spv_words: np.ndarray,
    x: np.ndarray,
    cos_q24: np.ndarray,
    sin_q24: np.ndarray,
    pos_offset: int = 0,
    device_idx: int = 0,
    local_size_x: int = 64,
) -> np.ndarray:
    ctx = VulkanRopeContext(
        spv_words=spv_words, device_idx=device_idx, local_size_x=local_size_x
    )
    try:
        return ctx.run(x, cos_q24, sin_q24, pos_offset=pos_offset)
    finally:
        ctx.close()


__all__ = [
    "VulkanRopeContext",
    "build_rope_tables_q24",
    "enumerate_gpus",
    "resolve_device",
    "run_spv_q16_rope",
]

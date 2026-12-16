from __future__ import annotations

import math
import numpy as np

from emit_q16_rmsnorm_spv import DEFAULT_EPS_Q32, Q_ONE
from vk_matmul_runner import (
    _as_byte_view,
    _create_host_buffer,
    _create_instance,
    _find_compute_queue_family,
    _read_i32_buffer,
    _write_buffer,
    enumerate_gpus,
    resolve_device,
    vk,
)


class VulkanRmsNormContext:
    """Reusable Vulkan compute context for deterministic row-wise Q16.16 RMSNorm."""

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

        self.instance = _create_instance(app_name="q16_rmsnorm")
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
            for i in range(3)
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
            size=12,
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
            descriptorCount=3,
        )
        dp_info = vk.VkDescriptorPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            maxSets=1,
            poolSizeCount=1,
            pPoolSizes=[pool_size],
        )
        self.desc_pool = vk.vkCreateDescriptorPool(self.device, dp_info, None)
        ds_alloc = vk.VkDescriptorSetAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            descriptorPool=self.desc_pool,
            descriptorSetCount=1,
            pSetLayouts=[self.desc_set_layout],
        )
        self.desc_set = vk.vkAllocateDescriptorSets(self.device, ds_alloc)[0]

        cp_pool_info = vk.VkCommandPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            flags=vk.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queueFamilyIndex=self.q_family,
        )
        self.cmd_pool = vk.vkCreateCommandPool(self.device, cp_pool_info, None)
        cb_alloc = vk.VkCommandBufferAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            commandPool=self.cmd_pool,
            level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount=1,
        )
        self.cmd_buf = vk.vkAllocateCommandBuffers(self.device, cb_alloc)[0]
        self._cmd_begin_info = vk.VkCommandBufferBeginInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            flags=vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        )
        self._host_to_compute_barriers = [
            vk.VkMemoryBarrier(
                sType=vk.VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                srcAccessMask=vk.VK_ACCESS_HOST_WRITE_BIT,
                dstAccessMask=vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT,
            )
        ]
        self._compute_to_host_barriers = [
            vk.VkMemoryBarrier(
                sType=vk.VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                srcAccessMask=vk.VK_ACCESS_SHADER_WRITE_BIT,
                dstAccessMask=vk.VK_ACCESS_HOST_READ_BIT,
            )
        ]
        self._submit_infos = [
            vk.VkSubmitInfo(
                sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO,
                commandBufferCount=1,
                pCommandBuffers=[self.cmd_buf],
            )
        ]
        self._dims_vals = vk.ffi.new("uint32_t[3]")
        self._bound_descs: list[tuple[object, int] | None] = [None, None, None]

        self._buffers: dict[str, tuple[vk.VkBuffer, vk.VkDeviceMemory, int] | None] = {
            "x": None,
            "g": None,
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
            self._bound_descs[{"x": 0, "g": 1, "y": 2}[key]] = None
        ssbo_usage = vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
        created = _create_host_buffer(self.phys_dev, self.device, needed, ssbo_usage)
        self._buffers[key] = created
        return created

    def run(
        self,
        x: np.ndarray,
        gamma: np.ndarray | None = None,
        eps_q32: int = DEFAULT_EPS_Q32,
    ) -> np.ndarray:
        x_i32 = np.ascontiguousarray(x, dtype="<i4")
        if x_i32.ndim != 2:
            raise ValueError(f"Expected 2D matrix, got shape {x_i32.shape}")
        eps_u32 = int(eps_q32)
        if eps_u32 < 1 or eps_u32 > 0xFFFFFFFF:
            raise ValueError(f"eps_q32 must be in [1, 2^32 - 1], got {eps_u32}")

        m, n = x_i32.shape
        if gamma is None:
            g_i32 = np.full((n,), Q_ONE, dtype="<i4")
        else:
            g_i32 = np.ascontiguousarray(gamma, dtype="<i4").ravel()
            if g_i32.shape != (n,):
                raise ValueError(f"Expected gamma of length {n}, got shape {g_i32.shape}")

        if m == 0 or n == 0:
            return np.zeros((m, n), dtype="<i4")

        x_view = _as_byte_view(x_i32)
        g_view = _as_byte_view(g_i32)
        y_bytes_len = m * n * 4

        buf_x, mem_x, range_x = self._ensure_buffer("x", len(x_view))
        buf_g, mem_g, range_g = self._ensure_buffer("g", len(g_view))
        buf_y, mem_y, range_y = self._ensure_buffer("y", y_bytes_len)

        _write_buffer(self.device, mem_x, x_view)
        _write_buffer(self.device, mem_g, g_view)

        desired = ((buf_x, range_x), (buf_g, range_g), (buf_y, range_y))
        writes = []
        buf_infos = []
        for idx, pair in enumerate(desired):
            if self._bound_descs[idx] != pair:
                info = vk.VkDescriptorBufferInfo(buffer=pair[0], offset=0, range=pair[1])
                buf_infos.append(info)
                writes.append(
                    vk.VkWriteDescriptorSet(
                        sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        dstSet=self.desc_set,
                        dstBinding=idx,
                        dstArrayElement=0,
                        descriptorCount=1,
                        descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        pBufferInfo=[info],
                    )
                )
                self._bound_descs[idx] = pair
        if writes:
            vk.vkUpdateDescriptorSets(self.device, len(writes), writes, 0, None)

        cmd_buf = self.cmd_buf
        vk.vkResetCommandBuffer(cmd_buf, 0)
        vk.vkBeginCommandBuffer(cmd_buf, self._cmd_begin_info)

        vk.vkCmdPipelineBarrier(
            cmd_buf,
            vk.VK_PIPELINE_STAGE_HOST_BIT,
            vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,
            1,
            self._host_to_compute_barriers,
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
            [self.desc_set],
            0,
            None,
        )
        self._dims_vals[0] = int(m)
        self._dims_vals[1] = int(n)
        self._dims_vals[2] = eps_u32
        vk.vkCmdPushConstants(
            cmd_buf,
            self.pipe_layout,
            vk.VK_SHADER_STAGE_COMPUTE_BIT,
            0,
            12,
            self._dims_vals,
        )

        gx = max(1, (m + self.local_size_x - 1) // self.local_size_x)
        vk.vkCmdDispatch(cmd_buf, gx, 1, 1)

        vk.vkCmdPipelineBarrier(
            cmd_buf,
            vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            vk.VK_PIPELINE_STAGE_HOST_BIT,
            0,
            1,
            self._compute_to_host_barriers,
            0,
            None,
            0,
            None,
        )

        vk.vkEndCommandBuffer(cmd_buf)
        vk.vkQueueSubmit(self.queue, 1, self._submit_infos, vk.VK_NULL_HANDLE)
        vk.vkQueueWaitIdle(self.queue)

        return _read_i32_buffer(self.device, mem_y, (m, n))

    def close(self) -> None:
        if getattr(self, "device", None) is not None:
            vk.vkDeviceWaitIdle(self.device)
            for key in ("x", "g", "y"):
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


def run_spv_q16_rmsnorm(
    spv_words: np.ndarray,
    x: np.ndarray,
    gamma: np.ndarray | None = None,
    eps_q32: int = DEFAULT_EPS_Q32,
    device_idx: int = 0,
    local_size_x: int = 64,
) -> np.ndarray:
    ctx = VulkanRmsNormContext(
        spv_words=spv_words,
        device_idx=device_idx,
        local_size_x=local_size_x,
    )
    try:
        return ctx.run(x, gamma=gamma, eps_q32=eps_q32)
    finally:
        ctx.close()


__all__ = [
    "DEFAULT_EPS_Q32",
    "VulkanRmsNormContext",
    "enumerate_gpus",
    "resolve_device",
    "run_spv_q16_rmsnorm",
]

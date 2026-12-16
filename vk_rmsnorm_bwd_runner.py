from __future__ import annotations

import numpy as np

from emit_q16_rmsnorm_bwd_spv import DEFAULT_EPS_Q32, Q_ONE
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


class VulkanRmsNormBwdContext:
    """Reusable Vulkan compute context for deterministic Q16.16 RMSNorm backward (dx, dgamma)."""

    def __init__(
        self,
        dx_spv_words: np.ndarray,
        dgamma_spv_words: np.ndarray,
        device_idx: int = 0,
        local_size_x: int = 64,
    ) -> None:
        self.device_idx = int(device_idx)
        self.local_size_x = int(local_size_x)

        dx_spv_bytes = np.asarray(dx_spv_words, dtype="<u4").ravel().tobytes()
        dg_spv_bytes = np.asarray(dgamma_spv_words, dtype="<u4").ravel().tobytes()

        self.instance = _create_instance(app_name="q16_rmsnorm_bwd")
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

        # --- Pass 1 (dx + xhat): 5 SSBO bindings, 12-byte push constants [m, n, eps_q32] ---
        dx_bindings = [
            vk.VkDescriptorSetLayoutBinding(
                binding=i,
                descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount=1,
                stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT,
            )
            for i in range(5)
        ]
        self.dx_dsl = vk.vkCreateDescriptorSetLayout(
            self.device,
            vk.VkDescriptorSetLayoutCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                bindingCount=len(dx_bindings),
                pBindings=dx_bindings,
            ),
            None,
        )
        self.dx_pipe_layout = vk.vkCreatePipelineLayout(
            self.device,
            vk.VkPipelineLayoutCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                setLayoutCount=1,
                pSetLayouts=[self.dx_dsl],
                pushConstantRangeCount=1,
                pPushConstantRanges=[
                    vk.VkPushConstantRange(
                        stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=12
                    )
                ],
            ),
            None,
        )
        self.dx_shader_mod = vk.vkCreateShaderModule(
            self.device,
            vk.VkShaderModuleCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                codeSize=len(dx_spv_bytes),
                pCode=dx_spv_bytes,
            ),
            None,
        )
        self.dx_pipeline = vk.vkCreateComputePipelines(
            self.device,
            vk.VK_NULL_HANDLE,
            1,
            [
                vk.VkComputePipelineCreateInfo(
                    sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                    stage=vk.VkPipelineShaderStageCreateInfo(
                        sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                        stage=vk.VK_SHADER_STAGE_COMPUTE_BIT,
                        module=self.dx_shader_mod,
                        pName="main",
                    ),
                    layout=self.dx_pipe_layout,
                )
            ],
            None,
        )[0]

        # --- Pass 2 (dgamma): 3 SSBO bindings, 8-byte push constants [m, n] ---
        dg_bindings = [
            vk.VkDescriptorSetLayoutBinding(
                binding=i,
                descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount=1,
                stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT,
            )
            for i in range(3)
        ]
        self.dg_dsl = vk.vkCreateDescriptorSetLayout(
            self.device,
            vk.VkDescriptorSetLayoutCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                bindingCount=len(dg_bindings),
                pBindings=dg_bindings,
            ),
            None,
        )
        self.dg_pipe_layout = vk.vkCreatePipelineLayout(
            self.device,
            vk.VkPipelineLayoutCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                setLayoutCount=1,
                pSetLayouts=[self.dg_dsl],
                pushConstantRangeCount=1,
                pPushConstantRanges=[
                    vk.VkPushConstantRange(
                        stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=8
                    )
                ],
            ),
            None,
        )
        self.dg_shader_mod = vk.vkCreateShaderModule(
            self.device,
            vk.VkShaderModuleCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                codeSize=len(dg_spv_bytes),
                pCode=dg_spv_bytes,
            ),
            None,
        )
        self.dg_pipeline = vk.vkCreateComputePipelines(
            self.device,
            vk.VK_NULL_HANDLE,
            1,
            [
                vk.VkComputePipelineCreateInfo(
                    sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                    stage=vk.VkPipelineShaderStageCreateInfo(
                        sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                        stage=vk.VK_SHADER_STAGE_COMPUTE_BIT,
                        module=self.dg_shader_mod,
                        pName="main",
                    ),
                    layout=self.dg_pipe_layout,
                )
            ],
            None,
        )[0]

        # Pre-allocate descriptor pool + 2 descriptor sets + command buffer
        self.desc_pool = vk.vkCreateDescriptorPool(
            self.device,
            vk.VkDescriptorPoolCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                maxSets=2,
                poolSizeCount=1,
                pPoolSizes=[
                    vk.VkDescriptorPoolSize(
                        type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        descriptorCount=8,
                    )
                ],
            ),
            None,
        )
        desc_sets = vk.vkAllocateDescriptorSets(
            self.device,
            vk.VkDescriptorSetAllocateInfo(
                sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                descriptorPool=self.desc_pool,
                descriptorSetCount=2,
                pSetLayouts=[self.dx_dsl, self.dg_dsl],
            ),
        )
        self.dx_desc_set = desc_sets[0]
        self.dg_desc_set = desc_sets[1]

        self.cmd_pool = vk.vkCreateCommandPool(
            self.device,
            vk.VkCommandPoolCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                flags=vk.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                queueFamilyIndex=self.q_family,
            ),
            None,
        )
        self.cmd_buf = vk.vkAllocateCommandBuffers(
            self.device,
            vk.VkCommandBufferAllocateInfo(
                sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                commandPool=self.cmd_pool,
                level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                commandBufferCount=1,
            ),
        )[0]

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
        self._compute_to_compute_barriers = [
            vk.VkMemoryBarrier(
                sType=vk.VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                srcAccessMask=vk.VK_ACCESS_SHADER_WRITE_BIT,
                dstAccessMask=vk.VK_ACCESS_SHADER_READ_BIT,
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
        self._dx_dims = vk.ffi.new("uint32_t[3]")
        self._dg_dims = vk.ffi.new("uint32_t[2]")
        self._dx_bound: list[tuple[object, int] | None] = [None] * 5
        self._dg_bound: list[tuple[object, int] | None] = [None] * 3

        self._buffers: dict[str, tuple[vk.VkBuffer, vk.VkDeviceMemory, int] | None] = {
            "x": None,
            "g": None,
            "dy": None,
            "dx": None,
            "xhat": None,
            "dg": None,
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
            dx_map = {"x": 0, "g": 1, "dy": 2, "dx": 3, "xhat": 4}
            dg_map = {"dy": 0, "xhat": 1, "dg": 2}
            if key in dx_map:
                self._dx_bound[dx_map[key]] = None
            if key in dg_map:
                self._dg_bound[dg_map[key]] = None
        created = _create_host_buffer(
            self.phys_dev, self.device, needed, vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
        )
        self._buffers[key] = created
        return created

    def run(
        self,
        x: np.ndarray,
        gamma: np.ndarray | None,
        dy: np.ndarray,
        eps_q32: int = DEFAULT_EPS_Q32,
    ) -> tuple[np.ndarray, np.ndarray]:
        x_i32 = np.ascontiguousarray(x, dtype="<i4")
        dy_i32 = np.ascontiguousarray(dy, dtype="<i4")
        if x_i32.ndim != 2 or dy_i32.ndim != 2 or x_i32.shape != dy_i32.shape:
            raise ValueError(
                f"Expected matching 2D matrices, got {x_i32.shape} vs {dy_i32.shape}"
            )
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
            return np.zeros((m, n), dtype="<i4"), np.zeros((n,), dtype="<i4")

        x_view = _as_byte_view(x_i32)
        g_view = _as_byte_view(g_i32)
        dy_view = _as_byte_view(dy_i32)
        mat_bytes = m * n * 4
        vec_bytes = n * 4

        buf_x, mem_x, rng_x = self._ensure_buffer("x", len(x_view))
        buf_g, mem_g, rng_g = self._ensure_buffer("g", len(g_view))
        buf_dy, mem_dy, rng_dy = self._ensure_buffer("dy", len(dy_view))
        buf_dx, mem_dx, rng_dx = self._ensure_buffer("dx", mat_bytes)
        buf_xh, _, rng_xh = self._ensure_buffer("xhat", mat_bytes)
        buf_dg, mem_dg, rng_dg = self._ensure_buffer("dg", vec_bytes)

        _write_buffer(self.device, mem_x, x_view)
        _write_buffer(self.device, mem_g, g_view)
        _write_buffer(self.device, mem_dy, dy_view)

        writes = []
        buf_infos = []
        for idx, pair in enumerate(
            ((buf_x, rng_x), (buf_g, rng_g), (buf_dy, rng_dy), (buf_dx, rng_dx), (buf_xh, rng_xh))
        ):
            if self._dx_bound[idx] != pair:
                info = vk.VkDescriptorBufferInfo(buffer=pair[0], offset=0, range=pair[1])
                buf_infos.append(info)
                writes.append(
                    vk.VkWriteDescriptorSet(
                        sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        dstSet=self.dx_desc_set,
                        dstBinding=idx,
                        dstArrayElement=0,
                        descriptorCount=1,
                        descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        pBufferInfo=[info],
                    )
                )
                self._dx_bound[idx] = pair
        for idx, pair in enumerate(((buf_dy, rng_dy), (buf_xh, rng_xh), (buf_dg, rng_dg))):
            if self._dg_bound[idx] != pair:
                info = vk.VkDescriptorBufferInfo(buffer=pair[0], offset=0, range=pair[1])
                buf_infos.append(info)
                writes.append(
                    vk.VkWriteDescriptorSet(
                        sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        dstSet=self.dg_desc_set,
                        dstBinding=idx,
                        dstArrayElement=0,
                        descriptorCount=1,
                        descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        pBufferInfo=[info],
                    )
                )
                self._dg_bound[idx] = pair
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

        # Pass 1: dx + xhat
        vk.vkCmdBindPipeline(cmd_buf, vk.VK_PIPELINE_BIND_POINT_COMPUTE, self.dx_pipeline)
        vk.vkCmdBindDescriptorSets(
            cmd_buf,
            vk.VK_PIPELINE_BIND_POINT_COMPUTE,
            self.dx_pipe_layout,
            0,
            1,
            [self.dx_desc_set],
            0,
            None,
        )
        self._dx_dims[0] = int(m)
        self._dx_dims[1] = int(n)
        self._dx_dims[2] = eps_u32
        vk.vkCmdPushConstants(
            cmd_buf,
            self.dx_pipe_layout,
            vk.VK_SHADER_STAGE_COMPUTE_BIT,
            0,
            12,
            self._dx_dims,
        )
        vk.vkCmdDispatch(cmd_buf, max(1, (m + self.local_size_x - 1) // self.local_size_x), 1, 1)

        # Barrier between Pass 1 (writes xhat) and Pass 2 (reads xhat)
        vk.vkCmdPipelineBarrier(
            cmd_buf,
            vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,
            1,
            self._compute_to_compute_barriers,
            0,
            None,
            0,
            None,
        )

        # Pass 2: dgamma reduction
        vk.vkCmdBindPipeline(cmd_buf, vk.VK_PIPELINE_BIND_POINT_COMPUTE, self.dg_pipeline)
        vk.vkCmdBindDescriptorSets(
            cmd_buf,
            vk.VK_PIPELINE_BIND_POINT_COMPUTE,
            self.dg_pipe_layout,
            0,
            1,
            [self.dg_desc_set],
            0,
            None,
        )
        self._dg_dims[0] = int(m)
        self._dg_dims[1] = int(n)
        vk.vkCmdPushConstants(
            cmd_buf,
            self.dg_pipe_layout,
            vk.VK_SHADER_STAGE_COMPUTE_BIT,
            0,
            8,
            self._dg_dims,
        )
        vk.vkCmdDispatch(cmd_buf, max(1, (n + self.local_size_x - 1) // self.local_size_x), 1, 1)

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

        dx_out = _read_i32_buffer(self.device, mem_dx, (m, n))
        dg_out = _read_i32_buffer(self.device, mem_dg, (n,))
        return dx_out, dg_out

    def close(self) -> None:
        if getattr(self, "device", None) is not None:
            vk.vkDeviceWaitIdle(self.device)
            for key in ("x", "g", "dy", "dx", "xhat", "dg"):
                cur = self._buffers.get(key)
                if cur is not None:
                    vk.vkDestroyBuffer(self.device, cur[0], None)
                    vk.vkFreeMemory(self.device, cur[1], None)
                    self._buffers[key] = None
            for attr, fn in (
                ("cmd_pool", vk.vkDestroyCommandPool),
                ("desc_pool", vk.vkDestroyDescriptorPool),
                ("dg_pipeline", vk.vkDestroyPipeline),
                ("dg_pipe_layout", vk.vkDestroyPipelineLayout),
                ("dg_shader_mod", vk.vkDestroyShaderModule),
                ("dg_dsl", vk.vkDestroyDescriptorSetLayout),
                ("dx_pipeline", vk.vkDestroyPipeline),
                ("dx_pipe_layout", vk.vkDestroyPipelineLayout),
                ("dx_shader_mod", vk.vkDestroyShaderModule),
                ("dx_dsl", vk.vkDestroyDescriptorSetLayout),
            ):
                obj = getattr(self, attr, None)
                if obj is not None:
                    fn(self.device, obj, None)
                    setattr(self, attr, None)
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


def run_spv_q16_rmsnorm_bwd(
    dx_spv_words: np.ndarray,
    dgamma_spv_words: np.ndarray,
    x: np.ndarray,
    gamma: np.ndarray | None,
    dy: np.ndarray,
    eps_q32: int = DEFAULT_EPS_Q32,
    device_idx: int = 0,
    local_size_x: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    ctx = VulkanRmsNormBwdContext(
        dx_spv_words=dx_spv_words,
        dgamma_spv_words=dgamma_spv_words,
        device_idx=device_idx,
        local_size_x=local_size_x,
    )
    try:
        return ctx.run(x, gamma, dy, eps_q32=eps_q32)
    finally:
        ctx.close()


__all__ = [
    "VulkanRmsNormBwdContext",
    "enumerate_gpus",
    "resolve_device",
    "run_spv_q16_rmsnorm_bwd",
]

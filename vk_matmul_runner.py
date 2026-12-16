from __future__ import annotations

import glob
import math
import os
import sys
import numpy as np


def _import_vulkan():
    if sys.platform != "darwin" or "vulkan" in sys.modules:
        import vulkan as _vk

        return _vk

    import _cffi_backend

    real_ref: list[object] = []

    class _MacFFIProxy:
        def __init__(self, real_ffi):
            self._real = real_ffi

        def dlopen(self, name, flags=0):
            try:
                return self._real.dlopen(name, flags)
            except OSError:
                if name == "libvulkan.dylib":
                    candidates: list[str] = []
                    sdk = os.environ.get("VULKAN_SDK")
                    if sdk:
                        candidates.append(os.path.join(sdk, "lib", "libvulkan.dylib"))
                    candidates.extend(
                        [
                            "/opt/homebrew/lib/libvulkan.dylib",
                            "/usr/local/lib/libvulkan.dylib",
                        ]
                    )
                    candidates.extend(
                        sorted(
                            glob.glob(
                                os.path.expanduser(
                                    "~/VulkanSDK/*/macOS/lib/libvulkan.dylib"
                                )
                            ),
                            reverse=True,
                        )
                    )
                    for path in candidates:
                        if os.path.exists(path):
                            return self._real.dlopen(path, flags)
                raise

        def __getattr__(self, item):
            return getattr(self._real, item)

    orig_ffi = _cffi_backend.FFI

    def _wrapped_ffi(*args, **kwargs):
        real = orig_ffi(*args, **kwargs)
        if args and args[0] == "vulkan._vulkancache":
            real_ref.append(real)
            return _MacFFIProxy(real)
        return real

    _cffi_backend.FFI = _wrapped_ffi
    try:
        import vulkan as _vk
        import vulkan._vulkan as _vk_mod
        import vulkan._vulkancache as _vk_cache
    finally:
        _cffi_backend.FFI = orig_ffi

    if real_ref:
        real_ffi = real_ref[0]
        _vk_cache.ffi = real_ffi
        _vk_mod.ffi = real_ffi
        _vk.ffi = real_ffi

    return _vk


vk = _import_vulkan()


def _vk_version(major: int, minor: int, patch: int = 0) -> int:
    if hasattr(vk, "VK_MAKE_VERSION"):
        return int(vk.VK_MAKE_VERSION(major, minor, patch))
    return (major << 22) | (minor << 12) | patch


def _create_instance(app_name: str = "q16_matmul") -> vk.VkInstance:
    app_info = vk.VkApplicationInfo(
        sType=vk.VK_STRUCTURE_TYPE_APPLICATION_INFO,
        pApplicationName=app_name,
        applicationVersion=_vk_version(0, 1, 0),
        pEngineName="nocklayer",
        engineVersion=_vk_version(0, 1, 0),
        apiVersion=_vk_version(1, 2, 0),
    )

    flags = 0
    enabled_extensions: list[str] = []
    portability_ext = getattr(
        vk,
        "VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME",
        "VK_KHR_portability_enumeration",
    )
    try:
        inst_exts = {
            e.extensionName for e in vk.vkEnumerateInstanceExtensionProperties(None)
        }
    except Exception:
        inst_exts = set()
    if portability_ext in inst_exts:
        flags |= getattr(vk, "VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR", 0x00000001)
        enabled_extensions.append(portability_ext)

    create_info = vk.VkInstanceCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        flags=flags,
        pApplicationInfo=app_info,
        enabledExtensionCount=len(enabled_extensions),
        ppEnabledExtensionNames=enabled_extensions or None,
    )
    return vk.vkCreateInstance(create_info, None)


def enumerate_gpus() -> list[dict[str, object]]:
    instance = _create_instance()
    try:
        phys_devices = vk.vkEnumeratePhysicalDevices(instance)
        gpus: list[dict[str, object]] = []
        for idx, dev in enumerate(phys_devices):
            props = vk.vkGetPhysicalDeviceProperties(dev)
            gpus.append(
                {
                    "index": idx,
                    "name": props.deviceName,
                    "device_type": int(props.deviceType),
                    "api_version": int(props.apiVersion),
                }
            )
        return gpus
    finally:
        vk.vkDestroyInstance(instance, None)


def resolve_device(
    selector: int | str | None = None,
    gpus: list[dict[str, object]] | None = None,
) -> tuple[int | None, str]:
    import os

    if selector is None:
        env_sel = os.environ.get("NOCKLAYER_DEVICE", "").strip()
        sel: int | str = env_sel if env_sel else "auto"
    else:
        sel = selector

    devices = enumerate_gpus() if gpus is None else gpus

    if isinstance(sel, str):
        low = sel.strip().lower()
        if low in ("cpu", "none", "ref"):
            return None, "CPU (Q16.16 ref)"
        if low in ("", "auto"):
            for preferred_type in (
                int(vk.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU),
                int(vk.VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU),
            ):
                for g in devices:
                    if int(g["device_type"]) == preferred_type:
                        idx = int(g["index"])
                        return idx, f"GPU {idx} ({g['name']})"
            if devices:
                g0 = devices[0]
                idx = int(g0["index"])
                return idx, f"GPU {idx} ({g0['name']})"
            return None, "CPU (Q16.16 ref)"
        if low.isdigit():
            sel = int(low)
        else:
            for g in devices:
                if low in str(g["name"]).lower():
                    idx = int(g["index"])
                    return idx, f"GPU {idx} ({g['name']})"
            raise ValueError(
                f"No Vulkan device matched {sel!r}; available: {[g['name'] for g in devices]}"
            )

    if isinstance(sel, int):
        if sel < 0 or sel >= len(devices):
            raise IndexError(
                f"Requested device index {sel} out of range (detected {len(devices)} Vulkan devices)"
            )
        g = devices[sel]
        return sel, f"GPU {sel} ({g['name']})"

    raise TypeError(f"Unsupported device selector: {sel!r}")


def _find_compute_queue_family(phys_dev: vk.VkPhysicalDevice) -> int:
    q_props = vk.vkGetPhysicalDeviceQueueFamilyProperties(phys_dev)
    for i, prop in enumerate(q_props):
        if prop.queueFlags & vk.VK_QUEUE_COMPUTE_BIT:
            return i
    raise RuntimeError("No compute queue family found on physical device")


def _find_memory_type(
    phys_dev: vk.VkPhysicalDevice, type_filter: int, req_flags: int
) -> int:
    mem_props = vk.vkGetPhysicalDeviceMemoryProperties(phys_dev)
    for i in range(mem_props.memoryTypeCount):
        if (type_filter & (1 << i)) and (
            (mem_props.memoryTypes[i].propertyFlags & req_flags) == req_flags
        ):
            return i
    raise RuntimeError(f"No matching memory type for flags={req_flags:#x}")


def _create_host_buffer(
    phys_dev: vk.VkPhysicalDevice,
    device: vk.VkDevice,
    size_bytes: int,
    usage_flags: int,
) -> tuple[vk.VkBuffer, vk.VkDeviceMemory, int]:
    alloc_bytes = max(size_bytes, 4)
    buf_info = vk.VkBufferCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        size=alloc_bytes,
        usage=usage_flags,
        sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE,
    )
    buf = vk.vkCreateBuffer(device, buf_info, None)
    reqs = vk.vkGetBufferMemoryRequirements(device, buf)
    mem_type = _find_memory_type(
        phys_dev,
        reqs.memoryTypeBits,
        vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )
    alloc_info = vk.VkMemoryAllocateInfo(
        sType=vk.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        allocationSize=reqs.size,
        memoryTypeIndex=mem_type,
    )
    mem = vk.vkAllocateMemory(device, alloc_info, None)
    vk.vkBindBufferMemory(device, buf, mem, 0)
    return buf, mem, alloc_bytes


def _write_buffer(device: vk.VkDevice, mem: vk.VkDeviceMemory, data: bytes) -> None:
    if not data:
        return
    ptr = vk.vkMapMemory(device, mem, 0, len(data), 0)
    try:
        try:
            view = memoryview(ptr)
            view[: len(data)] = data
        except TypeError:
            ffi_buf = vk.ffi.buffer(ptr, len(data))
            ffi_buf[:] = data
    finally:
        vk.vkUnmapMemory(device, mem)


def _read_buffer(device: vk.VkDevice, mem: vk.VkDeviceMemory, num_bytes: int) -> bytes:
    if num_bytes <= 0:
        return b""
    ptr = vk.vkMapMemory(device, mem, 0, num_bytes, 0)
    try:
        try:
            return bytes(memoryview(ptr)[:num_bytes])
        except TypeError:
            ffi_buf = vk.ffi.buffer(ptr, num_bytes)
            return bytes(ffi_buf[:])
    finally:
        vk.vkUnmapMemory(device, mem)


class VulkanMatmulContext:
    """Reusable Vulkan compute context for deterministic Q16.16 matrix multiplication."""

    def __init__(
        self,
        spv_words: np.ndarray,
        device_idx: int = 0,
        local_size_x: int = 8,
        local_size_y: int = 8,
    ) -> None:
        self.device_idx = int(device_idx)
        self.local_size_x = int(local_size_x)
        self.local_size_y = int(local_size_y)

        spv_u32 = np.asarray(spv_words, dtype="<u4").ravel()
        spv_bytes = spv_u32.tobytes()

        self.instance = _create_instance()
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

        cp_pool_info = vk.VkCommandPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            queueFamilyIndex=self.q_family,
        )
        self.cmd_pool = vk.vkCreateCommandPool(self.device, cp_pool_info, None)

        self._buffers: dict[str, tuple[vk.VkBuffer, vk.VkDeviceMemory, int] | None] = {
            "a": None,
            "b": None,
            "c": None,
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

    def run(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a_i32 = np.asarray(a, dtype="<i4")
        b_i32 = np.asarray(b, dtype="<i4")
        if a_i32.ndim != 2 or b_i32.ndim != 2:
            raise ValueError("A and B must be 2D matrices")
        m, k = a_i32.shape
        k2, n = b_i32.shape
        if k != k2:
            raise ValueError(f"Inner dimensions mismatch: A is ({m}, {k}), B is ({k2}, {n})")
        if m == 0 or n == 0 or k == 0:
            return np.zeros((m, n), dtype="<i4")

        a_bytes = a_i32.tobytes()
        b_bytes = b_i32.tobytes()
        c_bytes_len = m * n * 4

        buf_a, mem_a, range_a = self._ensure_buffer("a", len(a_bytes))
        buf_b, mem_b, range_b = self._ensure_buffer("b", len(b_bytes))
        buf_c, mem_c, range_c = self._ensure_buffer("c", c_bytes_len)

        _write_buffer(self.device, mem_a, a_bytes)
        _write_buffer(self.device, mem_b, b_bytes)
        _write_buffer(self.device, mem_c, b"\x00" * max(c_bytes_len, 4))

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
            for b_handle, buf_range in ((buf_a, range_a), (buf_b, range_b), (buf_c, range_c))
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
            for i in range(3)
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
        dims_vals = vk.ffi.new("uint32_t[3]", [int(m), int(k), int(n)])
        vk.vkCmdPushConstants(
            cmd_buf,
            self.pipe_layout,
            vk.VK_SHADER_STAGE_COMPUTE_BIT,
            0,
            12,
            dims_vals,
        )

        gx = max(1, math.ceil(n / self.local_size_x))
        gy = max(1, math.ceil(m / self.local_size_y))
        vk.vkCmdDispatch(cmd_buf, gx, gy, 1)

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

        raw_out = _read_buffer(self.device, mem_c, c_bytes_len)
        return np.frombuffer(raw_out, dtype="<i4").reshape((m, n)).copy()

    def close(self) -> None:
        if getattr(self, "device", None) is not None:
            vk.vkDeviceWaitIdle(self.device)
            for key in ("a", "b", "c"):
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


def run_spv_q16_matmul(
    spv_words: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    device_idx: int = 0,
    local_size_x: int = 8,
    local_size_y: int = 8,
) -> np.ndarray:
    ctx = VulkanMatmulContext(
        spv_words=spv_words,
        device_idx=device_idx,
        local_size_x=local_size_x,
        local_size_y=local_size_y,
    )
    try:
        return ctx.run(a, b)
    finally:
        ctx.close()
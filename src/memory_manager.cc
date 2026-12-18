#include "src/memory_manager.h"

#include <nvtypes.h>
#include <nvos.h>
#include <nv_escape.h>
#include <nvmisc.h>

#include <class/cl0000.h>
#include <class/cl003e.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace mini_runtime {

namespace {

constexpr uint64_t kPageSize = 0x1000;
constexpr char kIoctlMagic = 'F';

uint64_t align_up(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

RuntimeError from_status(uint32_t status) {
    return status == NV_OK ? RuntimeError::Ok : RuntimeError::RmError;
}

void ignore_error(RuntimeError error) {
    (void)error;
}

RuntimeError alloc_device_memory(RmClient& client,
                                 uint64_t size,
                                 RmHandle* handle,
                                 DeviceOffset* device_offset) {
    NVOS32_PARAMETERS params = {};
    params.hRoot = client.client_handle();
    params.hObjectParent = client.subdevice_handle();
    params.function = NVOS32_FUNCTION_ALLOC_SIZE;
    params.hVASpace = 0;
    params.data.AllocSize.owner = 0x5A5A5A5A;
    params.data.AllocSize.hMemory = NV01_NULL_OBJECT;
    params.data.AllocSize.type = NVOS32_TYPE_IMAGE;
    params.data.AllocSize.size = size;
    params.data.AllocSize.alignment = kPageSize;
    params.data.AllocSize.attr = NVOS32_ATTR_NONE;
    params.data.AllocSize.flags = NVOS32_ALLOC_FLAGS_FORCE_MEM_GROWS_UP |
                                  NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE;

    RuntimeError error = client.ioctl_control(NV_ESC_RM_VID_HEAP_CONTROL,
                                              &params,
                                              sizeof(params));
    if (!succeeded(error)) {
        return error;
    }
    if (params.status != NV_OK) {
        return from_status(params.status);
    }

    *handle = static_cast<RmHandle>(params.data.AllocSize.hMemory);
    *device_offset = params.data.AllocSize.offset;
    return RuntimeError::Ok;
}

RuntimeError alloc_va_range(RmClient& client,
                            RmHandle va_space,
                            uint64_t size,
                            RmHandle* va_range,
                            GpuVa* va_base) {
    NVOS32_PARAMETERS params = {};
    params.hRoot = client.client_handle();
    params.hObjectParent = client.device_handle();
    params.hVASpace = va_space;
    params.function = NVOS32_FUNCTION_ALLOC_SIZE;
    params.data.AllocSize.owner = client.client_handle();
    params.data.AllocSize.hMemory = NV01_NULL_OBJECT;
    params.data.AllocSize.type = NVOS32_TYPE_IMAGE;
    params.data.AllocSize.size = size;
    params.data.AllocSize.alignment = kPageSize;
    params.data.AllocSize.attr = NVOS32_ATTR_NONE;
    params.data.AllocSize.flags = NVOS32_ALLOC_FLAGS_VIRTUAL |
                                  NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED |
                                  NVOS32_ALLOC_FLAGS_IGNORE_BANK_PLACEMENT |
                                  NVOS32_ALLOC_FLAGS_MEMORY_HANDLE_PROVIDED |
                                  NVOS32_ALLOC_FLAGS_FORCE_MEM_GROWS_UP |
                                  NVOS32_ALLOC_FLAGS_LAZY;

    RuntimeError error = client.ioctl_control(NV_ESC_RM_VID_HEAP_CONTROL,
                                              &params,
                                              sizeof(params));
    if (!succeeded(error)) {
        return error;
    }
    if (params.status != NV_OK) {
        return from_status(params.status);
    }

    *va_range = static_cast<RmHandle>(params.data.AllocSize.hMemory);
    *va_base = params.data.AllocSize.offset;
    return RuntimeError::Ok;
}

RuntimeError map_cpu_va(RmClient& client,
                        RmHandle memory,
                        uint64_t size,
                        void** cpu_va) {
    char devpath[64] = {};
    std::snprintf(devpath, sizeof(devpath), "/proc/self/fd/%d", client.device_fd());
    int map_fd = ::open(devpath, O_RDWR);
    if (map_fd < 0) {
        map_fd = ::open("/dev/nvidia0", O_RDWR);
    }
    if (map_fd < 0) {
        return RuntimeError::OsError;
    }

    struct MmapParams {
        NVOS33_PARAMETERS params;
        int fd;
    } mmap_params = {};
    mmap_params.params.hClient = client.client_handle();
    mmap_params.params.hDevice = client.subdevice_handle();
    mmap_params.params.hMemory = memory;
    mmap_params.params.offset = 0;
    mmap_params.params.length = size;
    mmap_params.params.flags = 0;
    mmap_params.fd = map_fd;

    RuntimeError error = client.ioctl_control(NV_ESC_RM_MAP_MEMORY,
                                              &mmap_params,
                                              sizeof(mmap_params));
    if (!succeeded(error)) {
        ::close(map_fd);
        return error;
    }
    if (mmap_params.params.status != NV_OK) {
        ::close(map_fd);
        return from_status(mmap_params.params.status);
    }

    void* mapped = ::mmap(nullptr,
                          align_up(size, kPageSize),
                          PROT_READ | PROT_WRITE,
                          MAP_SHARED,
                          map_fd,
                          0);
    ::close(map_fd);
    if (mapped == MAP_FAILED) {
        return RuntimeError::OsError;
    }

    NVOS56_PARAMETERS update = {};
    update.hClient = client.client_handle();
    update.hDevice = client.subdevice_handle();
    update.hMemory = memory;
    update.pOldCpuAddress = mmap_params.params.pLinearAddress;
    update.pNewCpuAddress = reinterpret_cast<NvP64>(mapped);
    ignore_error(client.ioctl_control(NV_ESC_RM_UPDATE_DEVICE_MAPPING_INFO,
                                      &update,
                                      sizeof(update)));

    *cpu_va = mapped;
    return RuntimeError::Ok;
}

RuntimeError map_gpu_va(RmClient& client,
                        RmHandle memory,
                        RmHandle va_range,
                        uint64_t size,
                        GpuVa* gpu_va) {
    NVOS46_PARAMETERS params = {};
    params.hClient = client.client_handle();
    params.hDevice = client.device_handle();
    params.hDma = va_range;
    params.hMemory = memory;
    params.offset = 0;
    params.length = size;
    params.flags = DRF_DEF(OS46, _FLAGS, _ACCESS, _READ_WRITE) |
                   DRF_DEF(OS46, _FLAGS, _CACHE_SNOOP, _ENABLE);
    params.dmaOffset = 0;

    RuntimeError error = client.ioctl_control(NV_ESC_RM_MAP_MEMORY_DMA,
                                              &params,
                                              sizeof(params));
    if (!succeeded(error)) {
        return error;
    }
    if (params.status != NV_OK) {
        return from_status(params.status);
    }
    *gpu_va = params.dmaOffset;
    return RuntimeError::Ok;
}

void unmap_cpu_va(RmClient& client, const DeviceMemory& memory) {
    if (memory.cpu_va == nullptr || memory.handle == 0) {
        return;
    }

    ::munmap(memory.cpu_va, align_up(memory.size, kPageSize));

    NVOS34_PARAMETERS params = {};
    params.hClient = client.client_handle();
    params.hDevice = client.subdevice_handle();
    params.hMemory = memory.handle;
    params.pLinearAddress = reinterpret_cast<NvP64>(memory.cpu_va);
    ignore_error(client.ioctl_control(NV_ESC_RM_UNMAP_MEMORY, &params, sizeof(params)));
}

void unmap_gpu_va(RmClient& client, const DeviceMemory& memory) {
    if (memory.gpu_va == 0 || memory.va_range == 0 || memory.handle == 0) {
        return;
    }

    NVOS47_PARAMETERS params = {};
    params.hClient = client.client_handle();
    params.hDevice = client.device_handle();
    params.hDma = memory.va_range;
    params.hMemory = memory.handle;
    params.dmaOffset = memory.gpu_va;
    params.flags = 0;
    ignore_error(client.ioctl_control(NV_ESC_RM_UNMAP_MEMORY_DMA, &params, sizeof(params)));
}

void unmap_pinned_gpu_va(RmClient& client, const PinnedHostMemory& memory) {
    if (memory.gpu_va == 0 || memory.va_range == 0 || memory.handle == 0) {
        return;
    }

    NVOS47_PARAMETERS params = {};
    params.hClient = client.client_handle();
    params.hDevice = client.device_handle();
    params.hDma = memory.va_range;
    params.hMemory = memory.handle;
    params.dmaOffset = memory.gpu_va;
    params.flags = 0;
    ignore_error(client.ioctl_control(NV_ESC_RM_UNMAP_MEMORY_DMA, &params, sizeof(params)));
}

}

MemoryManager::MemoryManager(RmClient& client, RmHandle va_space)
    : client_(client), va_space_(va_space) {}

RuntimeError MemoryManager::alloc(uint64_t size, DeviceMemory* output) {
    if (size == 0 || output == nullptr) {
        return RuntimeError::InvalidArgument;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    DeviceMemory memory = {};
    memory.size = align_up(size, kPageSize);

    RuntimeError error = alloc_device_memory(client_,
                                             memory.size,
                                             &memory.handle,
                                             &memory.device_offset);
    if (!succeeded(error)) {
        return error;
    }

    error = alloc_va_range(client_,
                           va_space_,
                           memory.size,
                           &memory.va_range,
                           &memory.gpu_va);
    if (!succeeded(error)) {
        ignore_error(client_.free_object(client_.subdevice_handle(), memory.handle));
        return error;
    }

    error = map_cpu_va(client_, memory.handle, memory.size, &memory.cpu_va);
    if (!succeeded(error)) {
        ignore_error(client_.free_object(client_.device_handle(), memory.va_range));
        ignore_error(client_.free_object(client_.subdevice_handle(), memory.handle));
        return error;
    }

    error = map_gpu_va(client_,
                       memory.handle,
                       memory.va_range,
                       memory.size,
                       &memory.gpu_va);
    if (!succeeded(error)) {
        unmap_cpu_va(client_, memory);
        ignore_error(client_.free_object(client_.device_handle(), memory.va_range));
        ignore_error(client_.free_object(client_.subdevice_handle(), memory.handle));
        return error;
    }
    std::memset(memory.cpu_va, 0, memory.size);
    *output = memory;
    return RuntimeError::Ok;
}

RuntimeError MemoryManager::free(DeviceMemory& memory) {
    std::lock_guard<std::mutex> lock(mutex_);
    unmap_gpu_va(client_, memory);
    unmap_cpu_va(client_, memory);
    if (memory.handle != 0) {
        ignore_error(client_.free_object(client_.subdevice_handle(), memory.handle));
    }
    if (memory.va_range != 0) {
        ignore_error(client_.free_object(client_.device_handle(), memory.va_range));
    }
    memory = {};
    return RuntimeError::Ok;
}

RuntimeError MemoryManager::alloc_pinned(uint64_t size, PinnedHostMemory* output) {
    if (size == 0 || output == nullptr) {
        return RuntimeError::InvalidArgument;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    PinnedHostMemory memory = {};
    memory.size = align_up(size, kPageSize);
    if (::posix_memalign(&memory.cpu_va, kPageSize, memory.size) != 0) {
        return RuntimeError::OsError;
    }
    std::memset(memory.cpu_va, 0, memory.size);

    RuntimeError error = client_.register_host_memory(memory.cpu_va,
                                                       memory.size,
                                                       &memory.handle);
    if (!succeeded(error)) {
        std::free(memory.cpu_va);
        return error;
    }

    error = alloc_va_range(client_,
                           va_space_,
                           memory.size,
                           &memory.va_range,
                           &memory.gpu_va);
    if (!succeeded(error)) {
        ignore_error(client_.free_object(client_.device_handle(), memory.handle));
        std::free(memory.cpu_va);
        return error;
    }

    error = map_gpu_va(client_,
                       memory.handle,
                       memory.va_range,
                       memory.size,
                       &memory.gpu_va);
    if (!succeeded(error)) {
        ignore_error(client_.free_object(client_.device_handle(), memory.va_range));
        ignore_error(client_.free_object(client_.device_handle(), memory.handle));
        std::free(memory.cpu_va);
        return error;
    }

    *output = memory;
    return RuntimeError::Ok;
}

RuntimeError MemoryManager::free_pinned(PinnedHostMemory& memory) {
    std::lock_guard<std::mutex> lock(mutex_);
    unmap_pinned_gpu_va(client_, memory);
    if (memory.va_range != 0) {
        ignore_error(client_.free_object(client_.device_handle(), memory.va_range));
    }
    if (memory.handle != 0) {
        ignore_error(client_.free_object(client_.device_handle(), memory.handle));
    }
    std::free(memory.cpu_va);
    memory = {};
    return RuntimeError::Ok;
}

void* MemoryManager::cpu_va(const DeviceMemory& memory) const {
    return memory.cpu_va;
}

GpuVa MemoryManager::gpu_va(const DeviceMemory& memory) const {
    return memory.gpu_va;
}

}

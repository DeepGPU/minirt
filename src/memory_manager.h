#pragma once

#include "src/result.h"
#include "src/rm_client.h"
#include "src/types.h"

#include <cstdint>
#include <mutex>

namespace mini_runtime {

class MemoryManager {
public:
    MemoryManager(RmClient& client, RmHandle va_space);

    MemoryManager(const MemoryManager&) = delete;
    MemoryManager& operator=(const MemoryManager&) = delete;

    RuntimeError alloc(uint64_t size, DeviceMemory* memory);
    RuntimeError free(DeviceMemory& memory);
    RuntimeError alloc_pinned(uint64_t size, PinnedHostMemory* memory);
    RuntimeError free_pinned(PinnedHostMemory& memory);

    void* cpu_va(const DeviceMemory& memory) const;
    GpuVa gpu_va(const DeviceMemory& memory) const;

private:
    RmClient& client_;
    RmHandle va_space_;
    std::mutex mutex_;
};

}

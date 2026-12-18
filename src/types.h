#pragma once

#include <cstdint>

namespace mini_runtime {

using RmHandle = uint32_t;
using GpuVa = uint64_t;
using DeviceOffset = uint64_t;

struct DeviceMemory {
    RmHandle handle = 0;
    RmHandle va_range = 0;
    uint64_t size = 0;
    DeviceOffset device_offset = 0;
    GpuVa gpu_va = 0;
    void* cpu_va = nullptr;
};

struct PinnedHostMemory {
    RmHandle handle = 0;
    RmHandle va_range = 0;
    uint64_t size = 0;
    GpuVa gpu_va = 0;
    void* cpu_va = nullptr;
};

}

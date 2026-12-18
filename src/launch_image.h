#pragma once

#include "src/arch/backend.h"
#include "src/cubin_loader.h"
#include "src/gpu_info.h"
#include "src/result.h"
#include "src/types.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mini_runtime {

constexpr uint32_t kLocalBytesPerThread = 0x240;
constexpr uint64_t kConstantBufferSize = 4096;

struct LaunchGeometry {
    uint32_t grid_x = 1, grid_y = 1, grid_z = 1;
    uint32_t block_x = 1, block_y = 1, block_z = 1;
};

struct KernelAddresses {
    GpuVa code = 0;
    GpuVa constants = 0;
    GpuVa global = 0;
    GpuVa qmd = 0;
    GpuVa local_memory = 0;
    GpuVa completion = 0;
};

struct LaunchImage {
    std::vector<uint8_t> constants;
    std::vector<uint32_t> qmd;
    arch::ComputeLaunchConfig launch;
};

uint64_t kernel_code_size(const CubinKernel& kernel);
uint64_t local_memory_bytes_per_tpc(const GpuInfo& gpu);
uint64_t local_memory_size(const GpuInfo& gpu);

RuntimeError build_launch_image(const arch::Backend& backend,
                                const GpuInfo& gpu,
                                const CubinKernel& kernel,
                                const void* params,
                                size_t params_size,
                                const LaunchGeometry& geometry,
                                const KernelAddresses& addresses,
                                uint32_t completion_payload,
                                LaunchImage* image);

}

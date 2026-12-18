#include "src/launch_image.h"

#include "src/arch/blackwell_launch.h"

namespace mini_runtime {
namespace {

uint64_t align_up(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

}

uint64_t kernel_code_size(const CubinKernel& kernel) {
    return align_up(kernel.code.size() * sizeof(uint32_t), 4096) + 4096;
}

uint64_t local_memory_bytes_per_tpc(const GpuInfo& gpu) {
    return align_up(align_up(kLocalBytesPerThread * 32, 512) * gpu.warps_per_sm *
                        gpu.sm_per_tpc,
                    32768);
}

uint64_t local_memory_size(const GpuInfo& gpu) {
    return align_up(local_memory_bytes_per_tpc(gpu) * gpu.tpc_count(), 128 * 1024);
}

RuntimeError build_launch_image(const arch::Backend& backend,
                                const GpuInfo& gpu,
                                const CubinKernel& kernel,
                                const void* params,
                                size_t params_size,
                                const LaunchGeometry& geometry,
                                const KernelAddresses& addresses,
                                uint32_t completion_payload,
                                LaunchImage* image) {
    switch (backend.architecture()) {
        case arch::GpuArchitecture::Blackwell:
            return arch::blackwell::build_launch_image(gpu, kernel, params, params_size,
                                                       geometry, addresses,
                                                       completion_payload, image);
        case arch::GpuArchitecture::Ampere:
            break;
    }
    return RuntimeError::NotSupported;
}

}

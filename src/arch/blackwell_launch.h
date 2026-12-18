#pragma once

#include "src/launch_image.h"

namespace mini_runtime {
namespace arch {
namespace blackwell {

RuntimeError build_launch_image(const GpuInfo& gpu,
                                const CubinKernel& kernel,
                                const void* params,
                                size_t params_size,
                                const LaunchGeometry& geometry,
                                const KernelAddresses& addresses,
                                uint32_t completion_payload,
                                LaunchImage* image);

}
}
}

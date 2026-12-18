#pragma once

#include "src/result.h"
#include "src/rm_client.h"

#include <cstdint>

namespace mini_runtime {

struct GpuInfo {
    uint32_t sm_version = 0;
    uint32_t sass_version = 0;
    uint32_t gpc_count = 0;
    uint32_t tpc_per_gpc = 0;
    uint32_t sm_per_tpc = 0;
    uint32_t warps_per_sm = 0;

    uint32_t tpc_count() const { return gpc_count * tpc_per_gpc; }
};

RuntimeError query_gpu_info(RmClient& client, GpuInfo* info);

}

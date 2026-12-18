#include "src/gpu_info.h"

#include <ctrl/ctrl2080/ctrl2080gr.h>

namespace mini_runtime {

RuntimeError query_gpu_info(RmClient& client, GpuInfo* info) {
    if (info == nullptr) {
        return RuntimeError::InvalidArgument;
    }
    NV2080_CTRL_GR_INFO entries[] = {
        {NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_GPCS, 0},
        {NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_TPC_PER_GPC, 0},
        {NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_SM_PER_TPC, 0},
        {NV2080_CTRL_GR_INFO_INDEX_MAX_WARPS_PER_SM, 0},
        {NV2080_CTRL_GR_INFO_INDEX_SM_VERSION, 0},
    };
    NV2080_CTRL_GR_GET_INFO_PARAMS params = {};
    params.grInfoListSize = sizeof(entries) / sizeof(entries[0]);
    params.grInfoList = reinterpret_cast<NvP64>(entries);
    const RuntimeError error = client.control(client.subdevice_handle(),
                                              NV2080_CTRL_CMD_GR_GET_INFO,
                                              &params,
                                              sizeof(params));
    if (!succeeded(error)) {
        return error;
    }

    GpuInfo result;
    result.gpc_count = entries[0].data;
    result.tpc_per_gpc = entries[1].data;
    result.sm_per_tpc = entries[2].data;
    result.warps_per_sm = entries[3].data;
    result.sm_version = entries[4].data;
    result.sass_version = ((result.sm_version & 0xf00) >> 4) | (result.sm_version & 0xf);
    const uint64_t tpcs = uint64_t(result.gpc_count) * result.tpc_per_gpc;
    if (tpcs == 0 || tpcs > 0x1ff || result.sm_per_tpc == 0 || result.sm_per_tpc > 4 ||
        result.warps_per_sm == 0 || result.warps_per_sm > 128) {
        return RuntimeError::RmError;
    }
    *info = result;
    return RuntimeError::Ok;
}

}

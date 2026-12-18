#include "src/rm_client.h"

#include <nvtypes.h>
#include <ctrl/ctrl2080/ctrl2080fb.h>

#include <cstdio>

int main() {
    mini_runtime::RmClient client;
    if (!mini_runtime::succeeded(mini_runtime::RmClient::open(&client))) {
        std::fprintf(stderr, "[FAIL] cannot open an RM client\n");
        return 1;
    }

    NV2080_CTRL_FB_GET_INFO_V2_PARAMS params = {};
    params.fbInfoListSize = 2;
    params.fbInfoList[0].index = NV2080_CTRL_FB_INFO_INDEX_HEAP_SIZE;
    params.fbInfoList[1].index = NV2080_CTRL_FB_INFO_INDEX_HEAP_FREE;
    if (!mini_runtime::succeeded(client.control(client.subdevice_handle(),
                                                NV2080_CTRL_CMD_FB_GET_INFO_V2,
                                                &params,
                                                sizeof(params)))) {
        std::fprintf(stderr, "[FAIL] NV2080_CTRL_CMD_FB_GET_INFO_V2\n");
        return 1;
    }

    std::printf("%u,%u\n", params.fbInfoList[0].data, params.fbInfoList[1].data);
    return 0;
}

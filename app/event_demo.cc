#include "mini_runtime/mini_api.h"

#include <cstdio>

namespace {

bool check(MiniError error, const char* operation) {
    if (error == MINI_SUCCESS) {
        return true;
    }
    std::fprintf(stderr,
                 "%s failed: %s (%s)\n",
                 operation,
                 MiniGetErrorName(error),
                 MiniGetErrorString(error));
    return false;
}

}

int main() {
    MiniEvent event = nullptr;
    if (!check(MiniEventCreate(&event), "MiniEventCreate")) {
        return 1;
    }

    if (!check(MiniEventQuery(event), "MiniEventQuery before record")) {
        MiniEventDestroy(event);
        return 2;
    }

    for (int generation = 0; generation < 100; ++generation) {
        if (!check(MiniEventRecord(event), "MiniEventRecord")) {
            MiniEventDestroy(event);
            return 3;
        }

        const MiniError query = MiniEventQuery(event);
        if (query != MINI_SUCCESS && query != MINI_ERROR_NOT_READY) {
            std::fprintf(stderr,
                         "MiniEventQuery returned unexpected error: %s\n",
                         MiniGetErrorName(query));
            MiniEventDestroy(event);
            return 4;
        }

        if (!check(MiniEventSynchronize(event), "MiniEventSynchronize") ||
            !check(MiniEventQuery(event), "MiniEventQuery after synchronize")) {
            MiniEventDestroy(event);
            return 5;
        }
    }

    MiniEvent second_event = nullptr;
    if (!check(MiniEventCreate(&second_event), "MiniEventCreate(second)") ||
        !check(MiniEventRecord(event), "MiniEventRecord(first for device sync)") ||
        !check(MiniEventRecord(second_event), "MiniEventRecord(second for device sync)") ||
        !check(MiniDeviceSynchronize(), "MiniDeviceSynchronize with two events") ||
        !check(MiniEventQuery(event), "MiniEventQuery(first after device sync)") ||
        !check(MiniEventQuery(second_event), "MiniEventQuery(second after device sync)")) {
        MiniEventDestroy(second_event);
        MiniEventDestroy(event);
        return 6;
    }

    if (!check(MiniEventDestroy(second_event), "MiniEventDestroy(second)") ||
        !check(MiniEventDestroy(event), "MiniEventDestroy") ||
        !check(MiniShutdown(), "MiniShutdown")) {
        return 7;
    }

    std::puts("mini event demo passed (100 generations and two-event device sync)");
    return 0;
}

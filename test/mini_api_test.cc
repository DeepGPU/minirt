#include "include/mini_runtime/mini_api.h"

#include <cassert>
#include <cstring>

int main() {
    assert(std::strcmp(MiniGetErrorName(MINI_SUCCESS), "MINI_SUCCESS") == 0);
    assert(std::strcmp(MiniGetErrorString(MINI_ERROR_NOT_SUPPORTED),
                       "operation is not supported") == 0);
    assert(std::strcmp(MiniGetErrorName(MINI_ERROR_NOT_READY),
                       "MINI_ERROR_NOT_READY") == 0);

    assert(MiniGetDeviceCount(nullptr) == MINI_ERROR_INVALID_VALUE);
    assert(MiniGetDevice(nullptr) == MINI_ERROR_INVALID_VALUE);
    assert(MiniSetDevice(1) == MINI_ERROR_INVALID_VALUE);
    assert(MiniMalloc(nullptr, 1) == MINI_ERROR_INVALID_VALUE);
    assert(MiniEventCreate(nullptr) == MINI_ERROR_INVALID_VALUE);
    assert(MiniEventDestroy(nullptr) == MINI_ERROR_INVALID_VALUE);
    assert(MiniEventRecord(nullptr) == MINI_ERROR_INVALID_VALUE);
    assert(MiniEventQuery(nullptr) == MINI_ERROR_INVALID_VALUE);
    assert(MiniEventSynchronize(nullptr) == MINI_ERROR_INVALID_VALUE);
    assert(std::strcmp(MiniGetErrorName(MINI_ERROR_INVALID_IMAGE),
                       "MINI_ERROR_INVALID_IMAGE") == 0);
    assert(MiniGetDeviceName(nullptr, 16, 0) == MINI_ERROR_INVALID_VALUE);
    char name[16];
    assert(MiniGetDeviceName(name, 16, 1) == MINI_ERROR_INVALID_VALUE);
    assert(MiniModuleLoadData(nullptr, name, sizeof(name)) == MINI_ERROR_INVALID_VALUE);
    MiniModule module = nullptr;
    assert(MiniModuleLoadData(&module, nullptr, 1) == MINI_ERROR_INVALID_VALUE);
    assert(MiniModuleUnload(nullptr) == MINI_ERROR_INVALID_VALUE);
    assert(MiniModuleGetFunction(nullptr, nullptr, "add_scalar") == MINI_ERROR_INVALID_VALUE);
    assert(MiniLaunchKernel(nullptr, {1, 1, 1}, {1, 1, 1}, nullptr) == MINI_ERROR_INVALID_VALUE);

    void* device_ptr = nullptr;
    assert(MiniMalloc(&device_ptr, 0) == MINI_ERROR_INVALID_VALUE);
    assert(MiniMemcpy(nullptr,
                      nullptr,
                      0,
                      MINI_MEMCPY_HOST_TO_HOST) == MINI_SUCCESS);
    assert(MiniMemset(nullptr, 0, 0) == MINI_SUCCESS);
    assert(MiniShutdown() == MINI_SUCCESS);
    return 0;
}

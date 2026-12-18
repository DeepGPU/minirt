#include "demo/cu_add/cu_abi.h"
#include "mini_runtime/mini_api.h"

#include <elf.h>

#include <atomic>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

std::atomic<bool> g_initialized{false};
std::atomic<bool> g_context_live{false};
int g_context_tag = 0;

CUcontext context_handle() {
    return reinterpret_cast<CUcontext>(&g_context_tag);
}

void trace(const char* format, ...) __attribute__((format(printf, 1, 2)));
void trace(const char* format, ...) {
    static const bool verbose = std::getenv("MINI_CU_HOOK_VERBOSE") != nullptr;
    if (!verbose) {
        return;
    }
    va_list args;
    va_start(args, format);
    std::fprintf(stderr, "[cu-hook] ");
    std::vfprintf(stderr, format, args);
    std::fprintf(stderr, "\n");
    va_end(args);
}

CUresult translate(MiniError error) {
    switch (error) {
        case MINI_SUCCESS:
            return CUDA_SUCCESS;
        case MINI_ERROR_INVALID_VALUE:
            return CUDA_ERROR_INVALID_VALUE;
        case MINI_ERROR_MEMORY_ALLOCATION:
            return CUDA_ERROR_OUT_OF_MEMORY;
        case MINI_ERROR_INITIALIZATION:
            return CUDA_ERROR_NOT_INITIALIZED;
        case MINI_ERROR_NO_DEVICE:
            return CUDA_ERROR_NO_DEVICE;
        case MINI_ERROR_NOT_SUPPORTED:
            return CUDA_ERROR_NOT_SUPPORTED;
        case MINI_ERROR_NOT_READY:
            return CUDA_ERROR_NOT_READY;
        case MINI_ERROR_INVALID_IMAGE:
            return CUDA_ERROR_INVALID_IMAGE;
        case MINI_ERROR_NOT_FOUND:
            return CUDA_ERROR_NOT_FOUND;
        case MINI_ERROR_UNKNOWN:
            break;
    }
    return CUDA_ERROR_UNKNOWN;
}

CUresult require_init() {
    return g_initialized ? CUDA_SUCCESS : CUDA_ERROR_NOT_INITIALIZED;
}

CUresult require_context() {
    return g_context_live ? CUDA_SUCCESS : CUDA_ERROR_INVALID_CONTEXT;
}

void* device_pointer(CUdeviceptr pointer) {
    return reinterpret_cast<void*>(static_cast<uintptr_t>(pointer));
}

}

extern "C" {

CUresult cuInit(unsigned int flags) {
    if (flags != 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    int count = 0;
    const CUresult result = translate(MiniGetDeviceCount(&count));
    if (result == CUDA_SUCCESS) {
        g_initialized = true;
        trace("cuInit: RM client + device/subdevice ready");
    }
    return result;
}

CUresult cuDriverGetVersion(int* version) {
    if (version == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *version = 12080;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetCount(int* count) {
    if (const CUresult result = require_init(); result != CUDA_SUCCESS) {
        return result;
    }
    return translate(MiniGetDeviceCount(count));
}

CUresult cuDeviceGet(CUdevice* device, int ordinal) {
    if (const CUresult result = require_init(); result != CUDA_SUCCESS) {
        return result;
    }
    if (device == nullptr || ordinal != 0) {
        return CUDA_ERROR_INVALID_DEVICE;
    }
    *device = 0;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetName(char* name, int len, CUdevice device) {
    if (const CUresult result = require_init(); result != CUDA_SUCCESS) {
        return result;
    }
    return translate(MiniGetDeviceName(name, len, device));
}

CUresult cuCtxCreate_v2(CUcontext* context, unsigned int flags, CUdevice device) {
    (void)flags;
    if (const CUresult result = require_init(); result != CUDA_SUCCESS) {
        return result;
    }
    if (context == nullptr || device != 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUresult result = translate(MiniInit());
    if (result != CUDA_SUCCESS) {
        return result;
    }
    g_context_live = true;
    *context = context_handle();
    trace("cuCtxCreate: VA space, channel backing, TSG/channel/engine, token, "
          "doorbell and schedule are live");
    return CUDA_SUCCESS;
}

CUresult cuCtxDestroy_v2(CUcontext context) {
    if (context != context_handle() || !g_context_live) {
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    g_context_live = false;
    return translate(MiniShutdown());
}

CUresult cuCtxSynchronize(void) {
    if (const CUresult result = require_context(); result != CUDA_SUCCESS) {
        return result;
    }
    return translate(MiniDeviceSynchronize());
}

CUresult cuModuleLoadData(CUmodule* module, const void* image) {
    if (const CUresult result = require_context(); result != CUDA_SUCCESS) {
        return result;
    }
    if (module == nullptr || image == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const auto* header = static_cast<const Elf64_Ehdr*>(image);
    const size_t size = header->e_shoff + size_t(header->e_shnum) * header->e_shentsize;
    MiniModule loaded = nullptr;
    const CUresult result = translate(MiniModuleLoadData(&loaded, image, size));
    if (result == CUDA_SUCCESS) {
        *module = reinterpret_cast<CUmodule>(loaded);
        trace("cuModuleLoadData: %zu-byte cubin loaded", size);
    }
    return result;
}

CUresult cuModuleUnload(CUmodule module) {
    return translate(MiniModuleUnload(reinterpret_cast<MiniModule>(module)));
}

CUresult cuModuleGetFunction(CUfunction* function, CUmodule module, const char* name) {
    if (function == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    MiniFunction found = nullptr;
    const CUresult result = translate(
        MiniModuleGetFunction(&found, reinterpret_cast<MiniModule>(module), name));
    if (result == CUDA_SUCCESS) {
        *function = reinterpret_cast<CUfunction>(found);
    }
    return result;
}

CUresult cuModuleGetGlobal_v2(CUdeviceptr* pointer,
                              size_t* bytes,
                              CUmodule module,
                              const char* name) {
    void* found = nullptr;
    const CUresult result = translate(
        MiniModuleGetGlobal(&found, bytes, reinterpret_cast<MiniModule>(module), name));
    if (result == CUDA_SUCCESS && pointer != nullptr) {
        *pointer = reinterpret_cast<uintptr_t>(found);
    }
    return result;
}

CUresult cuMemAlloc_v2(CUdeviceptr* pointer, size_t size) {
    if (const CUresult result = require_context(); result != CUDA_SUCCESS) {
        return result;
    }
    if (pointer == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    void* allocation = nullptr;
    const CUresult result = translate(MiniMalloc(&allocation, size));
    if (result == CUDA_SUCCESS) {
        *pointer = reinterpret_cast<uintptr_t>(allocation);
    }
    return result;
}

CUresult cuMemFree_v2(CUdeviceptr pointer) {
    return translate(MiniFree(device_pointer(pointer)));
}

CUresult cuMemAllocHost_v2(void** pointer, size_t size) {
    if (const CUresult result = require_context(); result != CUDA_SUCCESS) {
        return result;
    }
    if (pointer == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    return translate(MiniMallocHost(pointer, size));
}

CUresult cuMemFreeHost(void* pointer) {
    return translate(MiniFreeHost(pointer));
}

CUresult cuMemcpyHtoD_v2(CUdeviceptr destination, const void* source, size_t size) {
    if (const CUresult result = require_context(); result != CUDA_SUCCESS) {
        return result;
    }
    return translate(
        MiniMemcpy(device_pointer(destination), source, size, MINI_MEMCPY_HOST_TO_DEVICE));
}

CUresult cuMemcpyDtoH_v2(void* destination, CUdeviceptr source, size_t size) {
    if (const CUresult result = require_context(); result != CUDA_SUCCESS) {
        return result;
    }
    return translate(
        MiniMemcpy(destination, device_pointer(source), size, MINI_MEMCPY_DEVICE_TO_HOST));
}

CUresult cuLaunchKernel(CUfunction function,
                        unsigned int grid_x,
                        unsigned int grid_y,
                        unsigned int grid_z,
                        unsigned int block_x,
                        unsigned int block_y,
                        unsigned int block_z,
                        unsigned int shared_bytes,
                        CUstream stream,
                        void** kernel_params,
                        void** extra) {
    if (const CUresult result = require_context(); result != CUDA_SUCCESS) {
        return result;
    }
    if (extra != nullptr || stream != nullptr || shared_bytes != 0) {
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    const CUresult result = translate(MiniLaunchKernel(reinterpret_cast<MiniFunction>(function),
                                                       {grid_x, grid_y, grid_z},
                                                       {block_x, block_y, block_z},
                                                       kernel_params));
    trace("cuLaunchKernel: grid=%ux%ux%u block=%ux%ux%u result=%d",
          grid_x, grid_y, grid_z, block_x, block_y, block_z, static_cast<int>(result));
    return result;
}

CUresult cuGetErrorName(CUresult error, const char** text) {
    if (text == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    switch (error) {
        case CUDA_SUCCESS: *text = "CUDA_SUCCESS"; break;
        case CUDA_ERROR_INVALID_VALUE: *text = "CUDA_ERROR_INVALID_VALUE"; break;
        case CUDA_ERROR_OUT_OF_MEMORY: *text = "CUDA_ERROR_OUT_OF_MEMORY"; break;
        case CUDA_ERROR_NOT_INITIALIZED: *text = "CUDA_ERROR_NOT_INITIALIZED"; break;
        case CUDA_ERROR_NO_DEVICE: *text = "CUDA_ERROR_NO_DEVICE"; break;
        case CUDA_ERROR_INVALID_IMAGE: *text = "CUDA_ERROR_INVALID_IMAGE"; break;
        case CUDA_ERROR_INVALID_CONTEXT: *text = "CUDA_ERROR_INVALID_CONTEXT"; break;
        case CUDA_ERROR_NOT_FOUND: *text = "CUDA_ERROR_NOT_FOUND"; break;
        case CUDA_ERROR_NOT_READY: *text = "CUDA_ERROR_NOT_READY"; break;
        case CUDA_ERROR_LAUNCH_TIMEOUT: *text = "CUDA_ERROR_LAUNCH_TIMEOUT"; break;
        case CUDA_ERROR_NOT_SUPPORTED: *text = "CUDA_ERROR_NOT_SUPPORTED"; break;
        default: *text = "CUDA_ERROR_UNKNOWN"; break;
    }
    return CUDA_SUCCESS;
}

CUresult cuGetErrorString(CUresult error, const char** text) {
    return cuGetErrorName(error, text);
}

}

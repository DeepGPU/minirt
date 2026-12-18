#include "cuda_abi.h"
#include "mini_runtime/mini_api.h"

#include <cstddef>
#include <type_traits>

namespace {

thread_local cudaError_t last_error = cudaSuccess;

cudaError_t translate_error(MiniError error) {
    switch (error) {
        case MINI_SUCCESS:
            return cudaSuccess;
        case MINI_ERROR_INVALID_VALUE:
            return cudaErrorInvalidValue;
        case MINI_ERROR_MEMORY_ALLOCATION:
            return cudaErrorMemoryAllocation;
        case MINI_ERROR_INITIALIZATION:
            return cudaErrorInitializationError;
        case MINI_ERROR_NO_DEVICE:
            return cudaErrorNoDevice;
        case MINI_ERROR_NOT_SUPPORTED:
            return cudaErrorNotSupported;
        case MINI_ERROR_NOT_READY:
            return cudaErrorNotReady;
        case MINI_ERROR_INVALID_IMAGE:
        case MINI_ERROR_NOT_FOUND:
        case MINI_ERROR_UNKNOWN:
            return cudaErrorUnknown;
    }
    return cudaErrorUnknown;
}

cudaError_t record(MiniError error) {
    last_error = translate_error(error);
    return last_error;
}

cudaError_t unsupported() {
    last_error = cudaErrorNotSupported;
    return last_error;
}

const char* cuda_error_name(cudaError_t error) {
    switch (error) {
        case cudaSuccess:
            return "cudaSuccess";
        case cudaErrorInvalidValue:
            return "cudaErrorInvalidValue";
        case cudaErrorMemoryAllocation:
            return "cudaErrorMemoryAllocation";
        case cudaErrorInitializationError:
            return "cudaErrorInitializationError";
        case cudaErrorInvalidDevice:
            return "cudaErrorInvalidDevice";
        case cudaErrorInvalidMemcpyDirection:
            return "cudaErrorInvalidMemcpyDirection";
        case cudaErrorNotReady:
            return "cudaErrorNotReady";
        case cudaErrorNoDevice:
            return "cudaErrorNoDevice";
        case cudaErrorNotSupported:
            return "cudaErrorNotSupported";
        default:
            return "cudaErrorUnknown";
    }
}

const char* cuda_error_string(cudaError_t error) {
    switch (error) {
        case cudaSuccess:
            return "no error";
        case cudaErrorInvalidValue:
            return "invalid argument";
        case cudaErrorMemoryAllocation:
            return "out of memory";
        case cudaErrorInitializationError:
            return "initialization error";
        case cudaErrorInvalidDevice:
            return "invalid device ordinal";
        case cudaErrorInvalidMemcpyDirection:
            return "invalid memcpy direction";
        case cudaErrorNotReady:
            return "device operation is not complete";
        case cudaErrorNoDevice:
            return "no CUDA-capable device is detected";
        case cudaErrorNotSupported:
            return "operation not supported";
        default:
            return "unknown error";
    }
}

}

#define MINI_CUDA_EXPORT extern "C" __attribute__((visibility("default")))

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaMalloc(void** device_ptr, size_t size) {
    return record(MiniMalloc(device_ptr, size));
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaFree(void* device_ptr) {
    return record(MiniFree(device_ptr));
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaMemcpy(void* dst,
                                                  const void* src,
                                                  size_t size,
                                                  cudaMemcpyKind kind) {
    if (kind < cudaMemcpyHostToHost || kind > cudaMemcpyDefault) {
        last_error = cudaErrorInvalidMemcpyDirection;
        return last_error;
    }
    return record(MiniMemcpy(dst, src, size, static_cast<MiniMemcpyKind>(kind)));
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaMemset(void* device_ptr,
                                                  int value,
                                                  size_t size) {
    return record(MiniMemset(device_ptr, value, size));
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaDeviceSynchronize(void) {
    return record(MiniDeviceSynchronize());
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaDeviceReset(void) {
    return record(MiniShutdown());
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaEventCreate(cudaEvent_t* event) {
    if (event == nullptr) {
        return record(MINI_ERROR_INVALID_VALUE);
    }
    *event = nullptr;

    MiniEvent mini_event = nullptr;
    const MiniError error = MiniEventCreate(&mini_event);
    if (error == MINI_SUCCESS) {
        *event = reinterpret_cast<cudaEvent_t>(mini_event);
    }
    return record(error);
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaEventCreateWithFlags(cudaEvent_t* event,
                                                                unsigned int flags) {
    constexpr unsigned int kSupportedFlags = cudaEventDisableTiming;
    if ((flags & ~kSupportedFlags) != 0) {
        return unsupported();
    }
    return cudaEventCreate(event);
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaEventDestroy(cudaEvent_t event) {
    return record(MiniEventDestroy(reinterpret_cast<MiniEvent>(event)));
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaEventRecord(cudaEvent_t event,
                                                       cudaStream_t stream) {
    if (stream != nullptr) {
        return unsupported();
    }
    return record(MiniEventRecord(reinterpret_cast<MiniEvent>(event)));
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaEventQuery(cudaEvent_t event) {
    return record(MiniEventQuery(reinterpret_cast<MiniEvent>(event)));
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaEventSynchronize(cudaEvent_t event) {
    return record(MiniEventSynchronize(reinterpret_cast<MiniEvent>(event)));
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaEventElapsedTime(float* milliseconds,
                                                            cudaEvent_t,
                                                            cudaEvent_t) {
    if (milliseconds == nullptr) {
        return record(MINI_ERROR_INVALID_VALUE);
    }
    return unsupported();
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaGetDeviceCount(int* count) {
    return record(MiniGetDeviceCount(count));
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaGetDevice(int* device) {
    return record(MiniGetDevice(device));
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaSetDevice(int device) {
    if (device != 0) {
        last_error = cudaErrorInvalidDevice;
        return last_error;
    }
    return record(MiniSetDevice(device));
}

MINI_CUDA_EXPORT const char* CUDARTAPI cudaGetErrorName(cudaError_t error) {
    return cuda_error_name(error);
}

MINI_CUDA_EXPORT const char* CUDARTAPI cudaGetErrorString(cudaError_t error) {
    return cuda_error_string(error);
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaGetLastError(void) {
    const cudaError_t error = last_error;
    last_error = cudaSuccess;
    return error;
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaPeekAtLastError(void) {
    return last_error;
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaMallocAsync(void**,
                                                       size_t,
                                                       cudaStream_t) {
    return unsupported();
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaFreeAsync(void*, cudaStream_t) {
    return unsupported();
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaMemcpyAsync(void*,
                                                       const void*,
                                                       size_t,
                                                       cudaMemcpyKind,
                                                       cudaStream_t) {
    return unsupported();
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaMemsetAsync(void*,
                                                       int,
                                                       size_t,
                                                       cudaStream_t) {
    return unsupported();
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaMemcpy_ptds(void* dst,
                                                       const void* src,
                                                       size_t size,
                                                       cudaMemcpyKind kind) {
    return cudaMemcpy(dst, src, size, kind);
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaMemset_ptds(void* device_ptr,
                                                       int value,
                                                       size_t size) {
    return cudaMemset(device_ptr, value, size);
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaEventRecord_ptsz(cudaEvent_t event,
                                                            cudaStream_t stream) {
    return cudaEventRecord(event, stream);
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaMallocAsync_ptsz(void**,
                                                            size_t,
                                                            cudaStream_t) {
    return unsupported();
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaFreeAsync_ptsz(void*, cudaStream_t) {
    return unsupported();
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaMemcpyAsync_ptsz(void*,
                                                            const void*,
                                                            size_t,
                                                            cudaMemcpyKind,
                                                            cudaStream_t) {
    return unsupported();
}

MINI_CUDA_EXPORT cudaError_t CUDARTAPI cudaMemsetAsync_ptsz(void*,
                                                            int,
                                                            size_t,
                                                            cudaStream_t) {
    return unsupported();
}

#undef MINI_CUDA_EXPORT

static_assert(static_cast<int>(cudaSuccess) == 0);
static_assert(static_cast<int>(cudaErrorNotReady) == 600);
static_assert(static_cast<int>(cudaErrorInvalidDevice) == 101);
static_assert(static_cast<int>(cudaErrorNotSupported) == 801);
static_assert(static_cast<int>(cudaMemcpyDefault) == 4);

namespace {

using DeviceCountSignature = cudaError_t (*)(int*);
using SetDeviceSignature = cudaError_t (*)(int);
using MallocSignature = cudaError_t (*)(void**, size_t);
using FreeSignature = cudaError_t (*)(void*);
using MemcpySignature = cudaError_t (*)(void*, const void*, size_t, cudaMemcpyKind);
using MemsetSignature = cudaError_t (*)(void*, int, size_t);
using SynchronizeSignature = cudaError_t (*)();
using ErrorTextSignature = const char* (*)(cudaError_t);
using AsyncMallocSignature = cudaError_t (*)(void**, size_t, cudaStream_t);
using AsyncFreeSignature = cudaError_t (*)(void*, cudaStream_t);
using AsyncMemcpySignature =
    cudaError_t (*)(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);
using AsyncMemsetSignature = cudaError_t (*)(void*, int, size_t, cudaStream_t);
using EventCreateSignature = cudaError_t (*)(cudaEvent_t*);
using EventCreateWithFlagsSignature = cudaError_t (*)(cudaEvent_t*, unsigned int);
using EventDestroySignature = cudaError_t (*)(cudaEvent_t);
using EventRecordSignature = cudaError_t (*)(cudaEvent_t, cudaStream_t);
using EventOperationSignature = cudaError_t (*)(cudaEvent_t);
using EventElapsedTimeSignature = cudaError_t (*)(float*, cudaEvent_t, cudaEvent_t);

static_assert(std::is_same_v<decltype(&cudaGetDeviceCount), DeviceCountSignature>);
static_assert(std::is_same_v<decltype(&cudaGetDevice), DeviceCountSignature>);
static_assert(std::is_same_v<decltype(&cudaSetDevice), SetDeviceSignature>);
static_assert(std::is_same_v<decltype(&cudaMalloc), MallocSignature>);
static_assert(std::is_same_v<decltype(&cudaFree), FreeSignature>);
static_assert(std::is_same_v<decltype(&cudaMemcpy), MemcpySignature>);
static_assert(std::is_same_v<decltype(&cudaMemset), MemsetSignature>);
static_assert(std::is_same_v<decltype(&cudaDeviceSynchronize), SynchronizeSignature>);
static_assert(std::is_same_v<decltype(&cudaDeviceReset), SynchronizeSignature>);
static_assert(std::is_same_v<decltype(&cudaGetErrorName), ErrorTextSignature>);
static_assert(std::is_same_v<decltype(&cudaGetErrorString), ErrorTextSignature>);
static_assert(std::is_same_v<decltype(&cudaMallocAsync), AsyncMallocSignature>);
static_assert(std::is_same_v<decltype(&cudaFreeAsync), AsyncFreeSignature>);
static_assert(std::is_same_v<decltype(&cudaMemcpyAsync), AsyncMemcpySignature>);
static_assert(std::is_same_v<decltype(&cudaMemsetAsync), AsyncMemsetSignature>);
static_assert(std::is_same_v<decltype(&cudaEventCreate), EventCreateSignature>);
static_assert(std::is_same_v<decltype(&cudaEventCreateWithFlags),
                             EventCreateWithFlagsSignature>);
static_assert(std::is_same_v<decltype(&cudaEventDestroy), EventDestroySignature>);
static_assert(std::is_same_v<decltype(&cudaEventRecord), EventRecordSignature>);
static_assert(std::is_same_v<decltype(&cudaEventQuery), EventOperationSignature>);
static_assert(std::is_same_v<decltype(&cudaEventSynchronize), EventOperationSignature>);
static_assert(std::is_same_v<decltype(&cudaEventElapsedTime),
                             EventElapsedTimeSignature>);

}

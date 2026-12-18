#include "cuda_abi.h"

#include <dlfcn.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstring>

namespace {

template <typename Function>
Function load_symbol(const char* name) {
    void* symbol = dlsym(RTLD_DEFAULT, name);
    Function function = nullptr;
    static_assert(sizeof(function) == sizeof(symbol), "unsupported function pointer ABI");
    std::memcpy(&function, &symbol, sizeof(function));
    return function;
}

bool check(cudaError_t error, const char* operation) {
    if (error == cudaSuccess) {
        return true;
    }
    std::fprintf(stderr, "%s failed with CUDA error %d\n", operation, error);
    return false;
}

}

int main() {
    using GetDeviceCount = cudaError_t (*)(int*);
    using Malloc = cudaError_t (*)(void**, size_t);
    using Free = cudaError_t (*)(void*);
    using Memcpy = cudaError_t (*)(void*, const void*, size_t, cudaMemcpyKind);
    using Memset = cudaError_t (*)(void*, int, size_t);
    using Synchronize = cudaError_t (*)();
    using EventCreate = cudaError_t (*)(cudaEvent_t*);
    using EventDestroy = cudaError_t (*)(cudaEvent_t);
    using EventRecord = cudaError_t (*)(cudaEvent_t, cudaStream_t);
    using EventOperation = cudaError_t (*)(cudaEvent_t);

    const auto get_device_count = load_symbol<GetDeviceCount>("cudaGetDeviceCount");
    const auto malloc_device = load_symbol<Malloc>("cudaMalloc");
    const auto free_device = load_symbol<Free>("cudaFree");
    const auto copy = load_symbol<Memcpy>("cudaMemcpy");
    const auto set = load_symbol<Memset>("cudaMemset");
    const auto synchronize = load_symbol<Synchronize>("cudaDeviceSynchronize");
    const auto event_create = load_symbol<EventCreate>("cudaEventCreate");
    const auto event_destroy = load_symbol<EventDestroy>("cudaEventDestroy");
    const auto event_record = load_symbol<EventRecord>("cudaEventRecord");
    const auto event_query = load_symbol<EventOperation>("cudaEventQuery");
    const auto event_synchronize =
        load_symbol<EventOperation>("cudaEventSynchronize");
    if (!get_device_count || !malloc_device || !free_device || !copy || !set ||
        !synchronize || !event_create || !event_destroy || !event_record ||
        !event_query || !event_synchronize) {
        std::fprintf(stderr, "CUDA hook symbols are not loaded; set LD_PRELOAD first\n");
        return 2;
    }

    int device_count = 0;
    if (!check(get_device_count(&device_count), "cudaGetDeviceCount") ||
        device_count != 1) {
        return 3;
    }

    std::array<unsigned char, 64> input = {};
    std::array<unsigned char, 64> output = {};
    for (size_t index = 0; index < input.size(); ++index) {
        input[index] = static_cast<unsigned char>(index + 1);
    }

    void* device_ptr = nullptr;
    if (!check(malloc_device(&device_ptr, input.size()), "cudaMalloc")) {
        return 4;
    }

    int result = 0;
    if (!check(copy(device_ptr,
                    input.data(),
                    input.size(),
                    cudaMemcpyHostToDevice),
               "cudaMemcpy(H2D)") ||
        !check(copy(output.data(),
                    device_ptr,
                    output.size(),
                    cudaMemcpyDeviceToHost),
               "cudaMemcpy(D2H)") ||
        output != input) {
        std::fprintf(stderr, "CUDA hook copy round trip did not preserve data\n");
        result = 5;
    }

    if (result == 0 &&
        (!check(set(device_ptr, 0x5a, output.size()), "cudaMemset") ||
         !check(copy(output.data(),
                     device_ptr,
                     output.size(),
                     cudaMemcpyDeviceToHost),
                "cudaMemcpy(D2H after memset)"))) {
        result = 6;
    }
    if (result == 0) {
        for (const unsigned char value : output) {
            if (value != 0x5a) {
                std::fprintf(stderr, "CUDA hook memset result is incorrect\n");
                result = 7;
                break;
            }
        }
    }

    if (result == 0 && !check(synchronize(), "cudaDeviceSynchronize")) {
        result = 8;
    }

    cudaEvent_t event = nullptr;
    if (result == 0 && !check(event_create(&event), "cudaEventCreate")) {
        result = 9;
    }
    if (result == 0 && !check(event_query(event), "cudaEventQuery before record")) {
        result = 10;
    }
    if (result == 0 && !check(event_record(event, nullptr), "cudaEventRecord")) {
        result = 11;
    }
    if (result == 0) {
        const cudaError_t query = event_query(event);
        if (query != cudaSuccess && query != cudaErrorNotReady) {
            std::fprintf(stderr, "cudaEventQuery returned CUDA error %d\n", query);
            result = 12;
        }
    }
    if (result == 0 &&
        !check(event_synchronize(event), "cudaEventSynchronize")) {
        result = 13;
    }
    if (result == 0 && !check(event_query(event), "cudaEventQuery after synchronize")) {
        result = 14;
    }
    if (event != nullptr && !check(event_destroy(event), "cudaEventDestroy") &&
        result == 0) {
        result = 15;
    }
    if (!check(free_device(device_ptr), "cudaFree") && result == 0) {
        result = 16;
    }

    if (result == 0) {
        std::puts("mini CUDA hook probe passed");
    }
    return result;
}

#include "demo/cu_add/cu_abi.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

const char* g_step = "";

bool check(CUresult result, const char* step) {
    g_step = step;
    if (result == CUDA_SUCCESS) {
        std::printf("[OK]   %s\n", step);
        return true;
    }
    const char* name = nullptr;
    cuGetErrorName(result, &name);
    std::fprintf(stderr,
                 "[FAIL] %s: %s (%d)\n",
                 step,
                 name != nullptr ? name : "?",
                 static_cast<int>(result));
    return false;
}

bool read_file(const char* path, std::vector<unsigned char>* out) {
    std::FILE* file = std::fopen(path, "rb");
    if (file == nullptr) {
        std::fprintf(stderr, "[FAIL] cannot open %s\n", path);
        return false;
    }
    std::fseek(file, 0, SEEK_END);
    const long size = std::ftell(file);
    std::fseek(file, 0, SEEK_SET);
    if (size <= 0) {
        std::fclose(file);
        std::fprintf(stderr, "[FAIL] %s is empty\n", path);
        return false;
    }
    out->resize(static_cast<size_t>(size));
    const size_t got = std::fread(out->data(), 1, out->size(), file);
    std::fclose(file);
    return got == out->size();
}

}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);

    const char* cubin_path =
        argc > 1 ? argv[1] : "demo/cu_add/testdata/add_scalar_sm120.cubin";
    const int a = argc > 2 ? std::atoi(argv[2]) : 3;
    const int b = argc > 3 ? std::atoi(argv[3]) : 4;
    const int bias = argc > 4 ? std::atoi(argv[4]) : 5;

    std::vector<unsigned char> cubin;
    if (!read_file(cubin_path, &cubin)) {
        return 1;
    }

    if (!check(cuInit(0), "cuInit")) {
        return 1;
    }

    int device_count = 0;
    CUdevice device = 0;
    char device_name[128] = {};
    if (!check(cuDeviceGetCount(&device_count), "cuDeviceGetCount") ||
        !check(cuDeviceGet(&device, 0), "cuDeviceGet") ||
        !check(cuDeviceGetName(device_name, sizeof(device_name), device),
               "cuDeviceGetName")) {
        return 1;
    }
    std::printf("[INFO] devices=%d name=%s\n", device_count, device_name);

    CUcontext context = nullptr;
    if (!check(cuCtxCreate(&context, 0, device), "cuCtxCreate")) {
        return 1;
    }

    CUmodule module = nullptr;
    CUfunction function = nullptr;
    if (!check(cuModuleLoadData(&module, cubin.data()), "cuModuleLoadData") ||
        !check(cuModuleGetFunction(&function, module, "add_scalar"),
               "cuModuleGetFunction")) {
        return 1;
    }

    CUdeviceptr bias_pointer = 0;
    size_t bias_bytes = 0;
    if (!check(cuModuleGetGlobal(&bias_pointer, &bias_bytes, module,
                                 "g_add_scalar_bias"),
               "cuModuleGetGlobal(g_add_scalar_bias)")) {
        return 1;
    }
    if (bias_bytes != sizeof(int)) {
        std::fprintf(stderr, "[FAIL] unexpected global size %zu\n", bias_bytes);
        return 1;
    }
    if (!check(cuMemcpyHtoD(bias_pointer, &bias, sizeof(bias)),
               "cuMemcpyHtoD(bias)")) {
        return 1;
    }

    CUdeviceptr output = 0;
    if (!check(cuMemAlloc(&output, sizeof(int)), "cuMemAlloc")) {
        return 1;
    }
    const int sentinel = -1;
    if (!check(cuMemcpyHtoD(output, &sentinel, sizeof(sentinel)),
               "cuMemcpyHtoD(output sentinel)")) {
        return 1;
    }

    int argument_a = a;
    int argument_b = b;
    void* parameters[] = {&argument_a, &argument_b, &output};
    if (!check(cuLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0, nullptr, parameters,
                              nullptr),
               "cuLaunchKernel") ||
        !check(cuCtxSynchronize(), "cuCtxSynchronize")) {
        return 1;
    }

    int result = 0;
    if (!check(cuMemcpyDtoH(&result, output, sizeof(result)), "cuMemcpyDtoH")) {
        return 1;
    }

    const int expected = a + b + bias;
    if (result != expected) {
        std::fprintf(stderr,
                     "[FAIL] add_scalar(%d, %d) + %d = %d, expected %d\n",
                     a, b, bias, result, expected);
        return 1;
    }

    if (!check(cuMemFree(output), "cuMemFree") ||
        !check(cuModuleUnload(module), "cuModuleUnload") ||
        !check(cuCtxDestroy(context), "cuCtxDestroy")) {
        return 1;
    }

    std::printf("[SUCCESS] add_scalar(%d, %d) + %d = %d\n", a, b, bias, result);
    return 0;
}

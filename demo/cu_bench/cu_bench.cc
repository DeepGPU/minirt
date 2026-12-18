#include "demo/cu_add/cu_abi.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

const Clock::time_point g_process_start = Clock::now();
const char* const kDefaultCubin = "demo/cu_add/testdata/add_scalar_sm120.cubin";

double micros_between(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double, std::micro>(to - from).count();
}

double millis_since_start(Clock::time_point now) {
    return std::chrono::duration<double, std::milli>(now - g_process_start).count();
}

bool check(CUresult result, const char* step) {
    if (result == CUDA_SUCCESS) {
        return true;
    }
    const char* name = nullptr;
    cuGetErrorName(result, &name);
    std::fprintf(stderr, "[FAIL] %s: %s (%d)\n", step, name != nullptr ? name : "?",
                 static_cast<int>(result));
    return false;
}

bool read_file(const char* path, std::vector<unsigned char>* bytes) {
    std::FILE* file = std::fopen(path, "rb");
    if (file == nullptr) {
        std::fprintf(stderr, "[FAIL] cannot open %s\n", path);
        return false;
    }
    std::fseek(file, 0, SEEK_END);
    const long size = std::ftell(file);
    std::fseek(file, 0, SEEK_SET);
    bytes->resize(size > 0 ? static_cast<size_t>(size) : 0);
    const size_t read = std::fread(bytes->data(), 1, bytes->size(), file);
    std::fclose(file);
    return size > 0 && read == bytes->size();
}

struct Options {
    std::string mode;
    std::string label = "unknown";
    std::string cubin = kDefaultCubin;
    size_t max_bytes = 64U * 1024U * 1024U;
    size_t count = 10000;
    bool hold = false;
    bool pinned = false;
};

bool parse(int argc, char** argv, Options* options) {
    if (argc < 2) {
        return false;
    }
    options->mode = argv[1];
    for (int index = 2; index < argc; ++index) {
        const std::string option = argv[index];
        const bool has_value = index + 1 < argc;
        if (option == "--hold") {
            options->hold = true;
        } else if (option == "--pinned") {
            options->pinned = true;
        } else if (option == "--label" && has_value) {
            options->label = argv[++index];
        } else if (option == "--cubin" && has_value) {
            options->cubin = argv[++index];
        } else if (option == "--max-bytes" && has_value) {
            options->max_bytes = std::strtoull(argv[++index], nullptr, 0);
        } else if (option == "--count" && has_value) {
            options->count = std::strtoull(argv[++index], nullptr, 0);
        } else {
            return false;
        }
    }
    return true;
}

struct Stats {
    double median_us = 0;
    double p95_us = 0;
    double mean_us = 0;
};

Stats summarize(std::vector<double> samples) {
    Stats stats;
    if (samples.empty()) {
        return stats;
    }
    std::sort(samples.begin(), samples.end());
    double sum = 0;
    for (double sample : samples) {
        sum += sample;
    }
    stats.median_us = samples[samples.size() / 2];
    stats.p95_us = samples[std::min(samples.size() - 1, samples.size() * 95 / 100)];
    stats.mean_us = sum / static_cast<double>(samples.size());
    return stats;
}

bool create_context(CUcontext* context) {
    CUdevice device = 0;
    return check(cuInit(0), "cuInit") && check(cuDeviceGet(&device, 0), "cuDeviceGet") &&
           check(cuCtxCreate(context, 0, device), "cuCtxCreate");
}

std::vector<size_t> memcpy_sizes(size_t max_bytes) {
    std::vector<size_t> sizes;
    for (size_t size = 64; size <= max_bytes; size *= 2) {
        sizes.push_back(size);
    }
    for (size_t extra : {size_t{6144}, size_t{8188}, size_t{8192 + 4}, size_t{12288}}) {
        if (extra <= max_bytes) {
            sizes.push_back(extra);
        }
    }
    std::sort(sizes.begin(), sizes.end());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
    return sizes;
}

size_t iterations_for(size_t size) {
    if (size <= 8U * 1024U) return 2000;
    if (size <= 64U * 1024U) return 1000;
    if (size <= 1024U * 1024U) return 300;
    if (size <= 8U * 1024U * 1024U) return 80;
    return 30;
}

int run_memcpy(const Options& options) {
    CUcontext context = nullptr;
    if (!create_context(&context)) {
        return 1;
    }
    const std::vector<size_t> sizes = memcpy_sizes(options.max_bytes);
    const size_t largest = sizes.back();

    CUdeviceptr device_buffer = 0;
    if (!check(cuMemAlloc(&device_buffer, largest), "cuMemAlloc")) {
        return 1;
    }
    std::vector<unsigned char> pageable_source;
    std::vector<unsigned char> pageable_readback;
    unsigned char* source = nullptr;
    unsigned char* readback = nullptr;
    if (options.pinned) {
        void* a = nullptr;
        void* b = nullptr;
        if (!check(cuMemAllocHost(&a, largest), "cuMemAllocHost") ||
            !check(cuMemAllocHost(&b, largest), "cuMemAllocHost")) {
            return 1;
        }
        source = static_cast<unsigned char*>(a);
        readback = static_cast<unsigned char*>(b);
    } else {
        pageable_source.resize(largest);
        pageable_readback.resize(largest);
        source = pageable_source.data();
        readback = pageable_readback.data();
    }
    for (size_t index = 0; index < largest; ++index) {
        source[index] = static_cast<unsigned char>((index * 131U + 7U) & 0xffU);
    }
    std::memset(readback, 0, largest);

    std::printf("runtime,direction,size_bytes,iterations,median_us,p95_us,mean_us,gib_per_s\n");
    for (size_t size : sizes) {
        const size_t iterations = iterations_for(size);
        const size_t warmup = std::max<size_t>(iterations / 10, 5);

        std::vector<double> samples;
        samples.reserve(iterations);
        for (size_t index = 0; index < warmup + iterations; ++index) {
            const Clock::time_point begin = Clock::now();
            if (cuMemcpyHtoD(device_buffer, source, size) != CUDA_SUCCESS ||
                cuCtxSynchronize() != CUDA_SUCCESS) {
                std::fprintf(stderr, "[FAIL] cuMemcpyHtoD size=%zu\n", size);
                return 1;
            }
            const Clock::time_point end = Clock::now();
            if (index >= warmup) {
                samples.push_back(micros_between(begin, end));
            }
        }
        Stats stats = summarize(samples);
        std::printf("%s,h2d,%zu,%zu,%.3f,%.3f,%.3f,%.6f\n", options.label.c_str(), size,
                    iterations, stats.median_us, stats.p95_us, stats.mean_us,
                    static_cast<double>(size) / (1024.0 * 1024.0 * 1024.0) /
                        (stats.median_us * 1e-6));

        samples.clear();
        for (size_t index = 0; index < warmup + iterations; ++index) {
            const Clock::time_point begin = Clock::now();
            if (cuMemcpyDtoH(readback, device_buffer, size) != CUDA_SUCCESS) {
                std::fprintf(stderr, "[FAIL] cuMemcpyDtoH size=%zu\n", size);
                return 1;
            }
            const Clock::time_point end = Clock::now();
            if (index >= warmup) {
                samples.push_back(micros_between(begin, end));
            }
        }
        stats = summarize(samples);
        std::printf("%s,d2h,%zu,%zu,%.3f,%.3f,%.3f,%.6f\n", options.label.c_str(), size,
                    iterations, stats.median_us, stats.p95_us, stats.mean_us,
                    static_cast<double>(size) / (1024.0 * 1024.0 * 1024.0) /
                        (stats.median_us * 1e-6));

        if (std::memcmp(source, readback, size) != 0) {
            std::fprintf(stderr, "[FAIL] data mismatch at size=%zu\n", size);
            return 1;
        }
        std::fprintf(stderr, "[OK]   size=%zu\n", size);
        std::fflush(stdout);
    }

    if (options.pinned) {
        check(cuMemFreeHost(source), "cuMemFreeHost");
        check(cuMemFreeHost(readback), "cuMemFreeHost");
    }
    check(cuMemFree(device_buffer), "cuMemFree");
    check(cuCtxDestroy(context), "cuCtxDestroy");
    return 0;
}

struct LoadedKernel {
    CUmodule module = nullptr;
    CUfunction function = nullptr;
    CUdeviceptr output = 0;
    int bias = 5;
};

bool load_add_kernel(const std::string& cubin_path, LoadedKernel* kernel) {
    std::vector<unsigned char> cubin;
    if (!read_file(cubin_path.c_str(), &cubin)) {
        return false;
    }
    CUdeviceptr bias_pointer = 0;
    size_t bias_bytes = 0;
    return check(cuModuleLoadData(&kernel->module, cubin.data()), "cuModuleLoadData") &&
           check(cuModuleGetFunction(&kernel->function, kernel->module, "add_scalar"),
                 "cuModuleGetFunction") &&
           check(cuModuleGetGlobal(&bias_pointer, &bias_bytes, kernel->module,
                                   "g_add_scalar_bias"),
                 "cuModuleGetGlobal") &&
           bias_bytes == sizeof(int) &&
           check(cuMemcpyHtoD(bias_pointer, &kernel->bias, sizeof(int)), "cuMemcpyHtoD(bias)") &&
           check(cuMemAlloc(&kernel->output, sizeof(int)), "cuMemAlloc(output)");
}

bool launch_once(const LoadedKernel& kernel, int a, int b) {
    CUdeviceptr output = kernel.output;
    void* parameters[] = {&a, &b, &output};
    return cuLaunchKernel(kernel.function, 1, 1, 1, 1, 1, 1, 0, nullptr, parameters,
                          nullptr) == CUDA_SUCCESS &&
           cuCtxSynchronize() == CUDA_SUCCESS;
}

int run_launch(const Options& options) {
    CUcontext context = nullptr;
    LoadedKernel kernel;
    if (!create_context(&context) || !load_add_kernel(options.cubin, &kernel)) {
        return 1;
    }

    for (int index = 0; index < 50; ++index) {
        if (!launch_once(kernel, index, 1)) {
            std::fprintf(stderr, "[FAIL] warm-up launch %d\n", index);
            return 1;
        }
    }

    std::printf("runtime,index,latency_us\n");
    std::vector<double> samples;
    samples.reserve(options.count);
    for (size_t index = 0; index < options.count; ++index) {
        const int a = static_cast<int>(index);
        const int b = static_cast<int>(index % 97);
        const Clock::time_point begin = Clock::now();
        const bool launched = launch_once(kernel, a, b);
        const Clock::time_point end = Clock::now();
        if (!launched) {
            std::fprintf(stderr, "[FAIL] launch %zu\n", index);
            return 1;
        }
        samples.push_back(micros_between(begin, end));
        std::printf("%s,%zu,%.3f\n", options.label.c_str(), index, samples.back());

        if (index % 100 == 0) {
            int result = 0;
            if (cuMemcpyDtoH(&result, kernel.output, sizeof(result)) != CUDA_SUCCESS ||
                result != a + b + kernel.bias) {
                std::fprintf(stderr, "[FAIL] launch %zu returned %d, expected %d\n", index,
                             result, a + b + kernel.bias);
                return 1;
            }
        }
    }

    const Stats stats = summarize(samples);
    std::fprintf(stderr, "[OK]   %zu launches: median %.1f us, p95 %.1f us, mean %.1f us\n",
                 options.count, stats.median_us, stats.p95_us, stats.mean_us);
    check(cuMemFree(kernel.output), "cuMemFree");
    check(cuModuleUnload(kernel.module), "cuModuleUnload");
    check(cuCtxDestroy(context), "cuCtxDestroy");
    return 0;
}

int run_startup(const Options& options) {
    std::printf("runtime,phase,ms_since_start\n");
    const auto mark = [&](const char* phase) {
        std::printf("%s,%s,%.3f\n", options.label.c_str(), phase,
                    millis_since_start(Clock::now()));
    };
    mark("main");

    CUdevice device = 0;
    CUcontext context = nullptr;
    if (!check(cuInit(0), "cuInit")) return 1;
    mark("cuInit");
    if (!check(cuDeviceGet(&device, 0), "cuDeviceGet") ||
        !check(cuCtxCreate(&context, 0, device), "cuCtxCreate")) {
        return 1;
    }
    mark("cuCtxCreate");

    LoadedKernel kernel;
    if (!load_add_kernel(options.cubin, &kernel)) return 1;
    mark("module_loaded");

    if (!launch_once(kernel, 3, 4)) {
        std::fprintf(stderr, "[FAIL] first launch\n");
        return 1;
    }
    int result = 0;
    if (!check(cuMemcpyDtoH(&result, kernel.output, sizeof(result)), "cuMemcpyDtoH") ||
        result != 3 + 4 + kernel.bias) {
        std::fprintf(stderr, "[FAIL] first launch returned %d\n", result);
        return 1;
    }
    mark("first_kernel_done");
    std::fflush(stdout);

    if (options.hold) {
        std::fprintf(stderr, "READY\n");
        std::fflush(stderr);
        char line[16];
        if (std::fgets(line, sizeof(line), stdin) == nullptr) {
        }
    }

    check(cuMemFree(kernel.output), "cuMemFree");
    check(cuModuleUnload(kernel.module), "cuModuleUnload");
    check(cuCtxDestroy(context), "cuCtxDestroy");
    return 0;
}

}

int main(int argc, char** argv) {
    Options options;
    if (!parse(argc, argv, &options)) {
        std::fprintf(stderr,
                     "Usage: %s memcpy|launch|startup --label NAME [--max-bytes N] "
                     "[--count N] [--cubin PATH] [--hold] [--pinned]\n",
                     argv[0]);
        return 2;
    }
    if (options.mode == "memcpy") return run_memcpy(options);
    if (options.mode == "launch") return run_launch(options);
    if (options.mode == "startup") return run_startup(options);
    std::fprintf(stderr, "unknown mode %s\n", options.mode.c_str());
    return 2;
}

#include "include/mini_runtime/mini_api.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <vector>

namespace {

constexpr size_t kInlineLimit = 2047U * sizeof(uint32_t);
constexpr size_t kStagingSize = 1024U * 1024U;
constexpr size_t kMaximumSize = 8U * 1024U * 1024U;
constexpr auto kDeviceWarmupDuration = std::chrono::milliseconds(750);

enum class TransferDirection {
    HostToDevice,
    DeviceToHost,
    DeviceToDevice,
};

struct BenchmarkCase {
    size_t size;
    size_t iterations;
    size_t warmup_iterations;
};

struct SampleStats {
    double median_us;
    double p95_us;
    double mean_us;
    double bandwidth_gib_s;
};

class DeviceBuffer {
public:
    DeviceBuffer() = default;
    ~DeviceBuffer() {
        if (pointer_ != nullptr) {
            MiniFree(pointer_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    bool allocate(size_t size) {
        return MiniMalloc(&pointer_, size) == MINI_SUCCESS;
    }

    MiniError release() {
        if (pointer_ == nullptr) {
            return MINI_SUCCESS;
        }
        void* pointer = pointer_;
        pointer_ = nullptr;
        return MiniFree(pointer);
    }

    void* get() const { return pointer_; }

private:
    void* pointer_ = nullptr;
};

class MiniMemcpyBenchmark {
public:
    int run() {
        if (!initialize()) {
            return 1;
        }

        bool success = true;
        print_header();
        for (const BenchmarkCase& benchmark : benchmark_cases()) {
            if (!run_case(benchmark)) {
                success = false;
                break;
            }
        }

        return cleanup() && success ? 0 : 1;
    }

private:
    using Clock = std::chrono::steady_clock;

    static std::vector<BenchmarkCase> benchmark_cases() {
        const std::vector<size_t> sizes = {
            4,
            16,
            64,
            256,
            1024,
            4096,
            kInlineLimit,
            kInlineLimit + 1,
            16U * 1024U,
            64U * 1024U,
            256U * 1024U,
            kStagingSize,
            kStagingSize + 1,
            2U * 1024U * 1024U,
            8U * 1024U * 1024U,
        };

        std::vector<BenchmarkCase> result;
        result.reserve(sizes.size());
        for (const size_t size : sizes) {
            size_t iterations = 2000;
            if (size > 8U * 1024U) {
                iterations = 1000;
            }
            if (size > 64U * 1024U) {
                iterations = 400;
            }
            if (size > 256U * 1024U) {
                iterations = 150;
            }
            if (size > kStagingSize) {
                iterations = 60;
            }
            if (size > 2U * 1024U * 1024U) {
                iterations = 20;
            }
            result.push_back({size, iterations, std::min<size_t>(50, iterations / 5)});
        }
        return result;
    }

    bool initialize() {
        MiniError error = MiniInit();
        if (error != MINI_SUCCESS) {
            print_error("MiniInit", error);
            return false;
        }

        error = MiniSetDevice(0);
        if (error != MINI_SUCCESS) {
            print_error("MiniSetDevice(0)", error);
            cleanup();
            return false;
        }

        if (!device_source_.allocate(kMaximumSize) ||
            !device_destination_.allocate(kMaximumSize)) {
            std::fprintf(stderr, "device allocation failed\n");
            cleanup();
            return false;
        }

        host_source_.resize(kMaximumSize);
        host_destination_.resize(kMaximumSize);
        for (size_t index = 0; index < host_source_.size(); ++index) {
            host_source_[index] = static_cast<uint8_t>((index * 37U + 0x5aU) & 0xffU);
        }

        error = MiniMemcpy(device_source_.get(),
                           host_source_.data(),
                           4,
                           MINI_MEMCPY_HOST_TO_DEVICE);
        if (error == MINI_SUCCESS) {
            error = MiniMemcpy(host_destination_.data(),
                               device_source_.get(),
                               4,
                               MINI_MEMCPY_DEVICE_TO_HOST);
        }
        if (error != MINI_SUCCESS) {
            print_error("initial warmup", error);
            cleanup();
            return false;
        }
        if (!warm_device()) {
            cleanup();
            return false;
        }
        return true;
    }

    bool warm_device() {
        MiniError error = MiniMemcpy(device_source_.get(),
                                     host_source_.data(),
                                     kMaximumSize,
                                     MINI_MEMCPY_HOST_TO_DEVICE);
        if (error != MINI_SUCCESS) {
            print_error("device warmup H2D", error);
            return false;
        }

        const auto deadline = Clock::now() + kDeviceWarmupDuration;
        do {
            error = MiniMemcpy(device_destination_.get(),
                               device_source_.get(),
                               kMaximumSize,
                               MINI_MEMCPY_DEVICE_TO_DEVICE);
            if (error != MINI_SUCCESS) {
                print_error("device warmup D2D", error);
                return false;
            }
        } while (Clock::now() < deadline);
        return true;
    }

    bool cleanup() {
        bool success = true;
        MiniError error = device_destination_.release();
        if (error != MINI_SUCCESS) {
            print_error("MiniFree(destination)", error);
            success = false;
        }
        error = device_source_.release();
        if (error != MINI_SUCCESS) {
            print_error("MiniFree(source)", error);
            success = false;
        }
        error = MiniShutdown();
        if (error != MINI_SUCCESS) {
            print_error("MiniShutdown", error);
            success = false;
        }
        return success;
    }

    bool run_case(const BenchmarkCase& benchmark) {
        const TransferDirection directions[] = {
            TransferDirection::HostToDevice,
            TransferDirection::DeviceToHost,
            TransferDirection::DeviceToDevice,
        };

        for (const TransferDirection direction : directions) {
            if (!prepare(direction, benchmark.size)) {
                return false;
            }
            for (size_t iteration = 0; iteration < benchmark.warmup_iterations; ++iteration) {
                if (!copy_once(direction, benchmark.size)) {
                    return false;
                }
            }

            std::vector<double> samples_us;
            samples_us.reserve(benchmark.iterations);
            for (size_t iteration = 0; iteration < benchmark.iterations; ++iteration) {
                const auto start = Clock::now();
                if (!copy_once(direction, benchmark.size)) {
                    return false;
                }
                const auto finish = Clock::now();
                samples_us.push_back(
                    std::chrono::duration<double, std::micro>(finish - start).count());
            }

            if (!verify(direction, benchmark.size)) {
                return false;
            }
            print_result(benchmark, direction, compute_stats(benchmark.size, samples_us));
        }
        return true;
    }

    bool prepare(TransferDirection direction, size_t size) {
        MiniError error = MINI_SUCCESS;
        if (direction == TransferDirection::DeviceToHost ||
            direction == TransferDirection::DeviceToDevice) {
            error = MiniMemcpy(device_source_.get(),
                               host_source_.data(),
                               size,
                               MINI_MEMCPY_HOST_TO_DEVICE);
        }
        if (error != MINI_SUCCESS) {
            print_error("prepare transfer", error);
            return false;
        }
        std::fill(host_destination_.begin(), host_destination_.begin() + size, 0);
        return true;
    }

    bool copy_once(TransferDirection direction, size_t size) {
        MiniError error = MINI_ERROR_INVALID_VALUE;
        switch (direction) {
            case TransferDirection::HostToDevice:
                error = MiniMemcpy(device_source_.get(),
                                   host_source_.data(),
                                   size,
                                   MINI_MEMCPY_HOST_TO_DEVICE);
                break;
            case TransferDirection::DeviceToHost:
                error = MiniMemcpy(host_destination_.data(),
                                   device_source_.get(),
                                   size,
                                   MINI_MEMCPY_DEVICE_TO_HOST);
                break;
            case TransferDirection::DeviceToDevice:
                error = MiniMemcpy(device_destination_.get(),
                                   device_source_.get(),
                                   size,
                                   MINI_MEMCPY_DEVICE_TO_DEVICE);
                break;
        }
        if (error != MINI_SUCCESS) {
            print_error("timed MiniMemcpy", error);
            return false;
        }
        return true;
    }

    bool verify(TransferDirection direction, size_t size) {
        if (direction == TransferDirection::HostToDevice ||
            direction == TransferDirection::DeviceToDevice) {
            void* source = direction == TransferDirection::HostToDevice
                               ? device_source_.get()
                               : device_destination_.get();
            const MiniError error = MiniMemcpy(host_destination_.data(),
                                               source,
                                               size,
                                               MINI_MEMCPY_DEVICE_TO_HOST);
            if (error != MINI_SUCCESS) {
                print_error("verification D2H", error);
                return false;
            }
        }

        if (!std::equal(host_source_.begin(),
                        host_source_.begin() + size,
                        host_destination_.begin())) {
            std::fprintf(stderr,
                         "verification failed: direction=%s size=%zu\n",
                         direction_name(direction),
                         size);
            return false;
        }
        return true;
    }

    static SampleStats compute_stats(size_t size, std::vector<double> samples_us) {
        const double total = std::accumulate(samples_us.begin(), samples_us.end(), 0.0);
        const double mean = total / static_cast<double>(samples_us.size());
        std::sort(samples_us.begin(), samples_us.end());
        const size_t median_index = samples_us.size() / 2;
        const size_t p95_index = static_cast<size_t>(
            std::ceil(static_cast<double>(samples_us.size()) * 0.95)) - 1;
        const double gib = static_cast<double>(size) / (1024.0 * 1024.0 * 1024.0);
        return {
            samples_us[median_index],
            samples_us[std::min(p95_index, samples_us.size() - 1)],
            mean,
            gib / (mean / 1.0e6),
        };
    }

    static const char* direction_name(TransferDirection direction) {
        switch (direction) {
            case TransferDirection::HostToDevice:
                return "H2D";
            case TransferDirection::DeviceToHost:
                return "D2H";
            case TransferDirection::DeviceToDevice:
                return "D2D";
        }
        return "unknown";
    }

    static const char* path_name(TransferDirection direction, size_t size) {
        if (direction == TransferDirection::HostToDevice && size <= kInlineLimit) {
            return "inline";
        }
        if (direction == TransferDirection::DeviceToDevice) {
            return "copy-engine";
        }
        return size <= kStagingSize ? "copy-engine+staging"
                                    : "copy-engine+staging-chunked";
    }

    static void print_header() {
        std::printf("mini_runtime synchronous MiniMemcpy benchmark\n");
        std::printf("MiniInit, MiniSetDevice(0), allocation and GPU warmup are excluded\n");
        std::printf("size_B,direction,path,iterations,p50_us,p95_us,mean_us,mean_GiB_s\n");
    }

    static void print_result(const BenchmarkCase& benchmark,
                             TransferDirection direction,
                             const SampleStats& stats) {
        std::printf("%zu,%s,%s,%zu,%.3f,%.3f,%.3f,%.3f\n",
                    benchmark.size,
                    direction_name(direction),
                    path_name(direction, benchmark.size),
                    benchmark.iterations,
                    stats.median_us,
                    stats.p95_us,
                    stats.mean_us,
                    stats.bandwidth_gib_s);
    }

    static void print_error(const char* operation, MiniError error) {
        std::fprintf(stderr,
                     "%s failed: %s (%s)\n",
                     operation,
                     MiniGetErrorName(error),
                     MiniGetErrorString(error));
    }

    DeviceBuffer device_source_;
    DeviceBuffer device_destination_;
    std::vector<uint8_t> host_source_;
    std::vector<uint8_t> host_destination_;
};

}

int main() {
    MiniMemcpyBenchmark benchmark;
    return benchmark.run();
}

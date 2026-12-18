#include "src/channel.h"
#include "src/arch/backend.h"
#include "src/memory_manager.h"
#include "src/push_buffer.h"
#include "src/rm_client.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>

namespace {

constexpr uint32_t kGpFifoEntries = 4096;
constexpr uint64_t kPushBufferSize = 32 * 1024;
constexpr uint64_t kPageSize = 0x1000;
constexpr uint32_t kSemaphorePayload = 0xDEADBEEF;
constexpr int kMaxPolls = 1'000'000;
constexpr std::chrono::microseconds kPollInterval(1);

namespace mr = mini_runtime;

bool check(mr::RuntimeError error, const char* what) {
    if (mr::succeeded(error)) {
        std::printf("[OK]   %s\n", what);
        return true;
    }

    std::fprintf(stderr, "[FAIL] %s: %s\n", what, mr::to_string(error));
    return false;
}

void print_banner() {
    std::printf("============================================================\n");
    std::printf("  mini_runtime semaphore release demo\n");
    std::printf("============================================================\n");
}

class ScopedVaSpace {
public:
    ScopedVaSpace() = default;
    ~ScopedVaSpace() { reset(); }

    ScopedVaSpace(const ScopedVaSpace&) = delete;
    ScopedVaSpace& operator=(const ScopedVaSpace&) = delete;

    bool create(mr::RmClient& client) {
        reset();
        client_ = &client;
        if (!check(client_->create_va_space(&handle_), "create VA space")) {
            client_ = nullptr;
            handle_ = 0;
            return false;
        }
        return true;
    }

    mr::RmHandle handle() const { return handle_; }

private:
    void reset() {
        if (client_ != nullptr && handle_ != 0) {
            (void)client_->free_object(client_->device_handle(), handle_);
        }
        client_ = nullptr;
        handle_ = 0;
    }

    mr::RmClient* client_ = nullptr;
    mr::RmHandle handle_ = 0;
};

class ScopedDeviceMemory {
public:
    ScopedDeviceMemory() = default;
    ~ScopedDeviceMemory() { reset(); }

    ScopedDeviceMemory(const ScopedDeviceMemory&) = delete;
    ScopedDeviceMemory& operator=(const ScopedDeviceMemory&) = delete;

    bool allocate(mr::MemoryManager& manager, uint64_t size, const char* name) {
        reset();
        manager_ = &manager;
        if (!check(manager_->alloc(size, &memory_), name)) {
            manager_ = nullptr;
            memory_ = {};
            return false;
        }
        return true;
    }

    const mr::DeviceMemory& get() const { return memory_; }
    mr::GpuVa gpu_va() const { return memory_.gpu_va; }

private:
    void reset() {
        if (manager_ != nullptr) {
            (void)manager_->free(memory_);
        }
        manager_ = nullptr;
        memory_ = {};
    }

    mr::MemoryManager* manager_ = nullptr;
    mr::DeviceMemory memory_ = {};
};

class ScopedPinnedHostMemory {
public:
    ScopedPinnedHostMemory() = default;
    ~ScopedPinnedHostMemory() { reset(); }

    ScopedPinnedHostMemory(const ScopedPinnedHostMemory&) = delete;
    ScopedPinnedHostMemory& operator=(const ScopedPinnedHostMemory&) = delete;

    bool allocate(mr::MemoryManager& manager, uint64_t size, const char* name) {
        reset();
        manager_ = &manager;
        if (!check(manager_->alloc_pinned(size, &memory_), name)) {
            manager_ = nullptr;
            memory_ = {};
            return false;
        }
        return true;
    }

    const mr::PinnedHostMemory& get() const { return memory_; }

private:
    void reset() {
        if (manager_ != nullptr) {
            (void)manager_->free_pinned(memory_);
        }
        manager_ = nullptr;
        memory_ = {};
    }

    mr::MemoryManager* manager_ = nullptr;
    mr::PinnedHostMemory memory_ = {};
};

struct DemoMemory {
    ScopedDeviceMemory gpfifo;
    ScopedDeviceMemory push_buffer;
    ScopedDeviceMemory userd;
    ScopedDeviceMemory error_notifier;
    ScopedPinnedHostMemory software_gp_get;
    ScopedDeviceMemory semaphore;

    bool allocate(mr::MemoryManager& memory, const mr::arch::Backend& backend) {
        if (!gpfifo.allocate(memory,
                             kGpFifoEntries * 8,
                             "alloc GPFIFO device memory") ||
            !push_buffer.allocate(memory,
                                  kPushBufferSize,
                                  "alloc pushbuffer device memory") ||
            !userd.allocate(memory,
                            kPageSize,
                            "alloc USERD device memory") ||
            !error_notifier.allocate(memory,
                                     kPageSize,
                                     "alloc error notifier device memory")) {
            return false;
        }
        if (backend.uses_software_gp_get() &&
            !software_gp_get.allocate(memory,
                                      kPageSize,
                                      "alloc software GPGet memory")) {
            return false;
        }
        return semaphore.allocate(memory,
                                  kPageSize,
                                  "alloc semaphore device memory");
    }
};

struct SemaphoreSnapshot {
    uint32_t payload_lo = 0;
    uint32_t payload_hi = 0;
    uint32_t timestamp_lo = 0;
    uint32_t timestamp_hi = 0;

    uint64_t timestamp() const {
        return (static_cast<uint64_t>(timestamp_hi) << 32) | timestamp_lo;
    }

    bool completed() const {
        return payload_lo == kSemaphorePayload && payload_hi == 0 && timestamp() != 0;
    }
};

SemaphoreSnapshot read_semaphore(const mr::DeviceMemory& semaphore) {
    auto* sem = reinterpret_cast<volatile const mr::TimestampedSemaphoreHostLayout*>(
        semaphore.cpu_va);
    return {sem->payload_lo, sem->payload_hi, sem->timestamp_lo, sem->timestamp_hi};
}

bool wait_for_semaphore(const mr::DeviceMemory& semaphore, SemaphoreSnapshot* snapshot) {
    for (int poll = 0; poll < kMaxPolls; ++poll) {
        *snapshot = read_semaphore(semaphore);
        if (snapshot->completed()) {
            return true;
        }

        std::atomic_thread_fence(std::memory_order_acquire);
        std::this_thread::sleep_for(kPollInterval);
    }

    *snapshot = read_semaphore(semaphore);
    return snapshot->completed();
}

bool create_channel(mr::RmClient& client,
                    const mr::arch::Backend& backend,
                    mr::RmHandle va_space,
                    const DemoMemory& buffers,
                    mr::Channel* channel) {
    return check(mr::Channel::create(client,
                                     backend,
                                     va_space,
                                     buffers.gpfifo.get(),
                                     buffers.userd.get(),
                                     buffers.error_notifier.get(),
                                     buffers.software_gp_get.get(),
                                     kGpFifoEntries,
                                     channel),
                 "create GPU channel");
}

bool build_semaphore_release(mr::GpuVa semaphore_va, mr::PushBuffer* push) {
    return check(push->semaphore_release(semaphore_va,
                                         kSemaphorePayload,
                                         mr::SemaphoreTimestamp::Enable),
                 "build semaphore release pushbuffer");
}

void print_success(const SemaphoreSnapshot& snapshot, const mr::Channel& channel) {
    std::printf("[SUCCESS] payload=0x%08x timestamp=0x%016llx GPGet=%u GPPut=%u\n",
                snapshot.payload_lo,
                static_cast<unsigned long long>(snapshot.timestamp()),
                channel.gp_get(),
                channel.gp_put());
}

void print_timeout(const SemaphoreSnapshot& snapshot, const mr::Channel& channel) {
    std::fprintf(stderr,
                 "[FAIL] timeout: payload_lo=0x%08x payload_hi=0x%08x "
                 "timestamp_lo=0x%08x timestamp_hi=0x%08x GPGet=%u GPPut=%u\n",
                 snapshot.payload_lo,
                 snapshot.payload_hi,
                 snapshot.timestamp_lo,
                 snapshot.timestamp_hi,
                 channel.gp_get(),
                 channel.gp_put());
}

int run_demo() {
    print_banner();

    mr::RmClient client;
    if (!check(mr::RmClient::open(&client), "open RM client")) {
        return 1;
    }

    const mr::arch::Backend* backend = nullptr;
    if (!check(mr::arch::detect_backend(client, &backend), "select GPU backend")) {
        return 1;
    }

    ScopedVaSpace va_space;
    if (!va_space.create(client)) {
        return 1;
    }

    mr::MemoryManager memory(client, va_space.handle());
    DemoMemory buffers;
    if (!buffers.allocate(memory, *backend)) {
        return 1;
    }

    mr::Channel channel;
    if (!create_channel(client, *backend, va_space.handle(), buffers, &channel)) {
        return 1;
    }

    mr::PushBuffer push(*backend);
    if (!build_semaphore_release(buffers.semaphore.gpu_va(), &push)) {
        return 1;
    }
    if (!check(channel.submit(buffers.push_buffer.get(), push), "submit pushbuffer")) {
        return 1;
    }

    SemaphoreSnapshot snapshot;
    if (!wait_for_semaphore(buffers.semaphore.get(), &snapshot)) {
        print_timeout(snapshot, channel);
        return 1;
    }

    print_success(snapshot, channel);
    return 0;
}

}

int main() {
    return run_demo();
}

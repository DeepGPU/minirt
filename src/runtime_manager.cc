#include "src/runtime_manager.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>
#include <utility>

namespace mini_runtime {

namespace {

constexpr uint32_t kGpFifoEntries = 4096;
constexpr uint64_t kPushBufferSize = 64 * 1024;
constexpr uint64_t kControlBufferSize = 4096;
constexpr uint64_t kStagingBufferSize = 1024 * 1024;
constexpr uint64_t kPipelineThreshold = 256 * 1024;
constexpr uint32_t kMaxCopyEngineChunk = 16 * 1024 * 1024;
constexpr auto kCompletionTimeout = std::chrono::seconds(5);
constexpr auto kSpinDuration = std::chrono::milliseconds(20);
constexpr auto kPauseDuration = std::chrono::microseconds(100);

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

RuntimeError append_inline_upload(PushBuffer& push,
                                  const arch::Backend& backend,
                                  uint32_t engine,
                                  GpuVa destination,
                                  const void* source,
                                  size_t size) {
    for (size_t offset = 0; offset < size;) {
        const size_t chunk = std::min(size - offset, backend.max_inline_copy_bytes());
        const RuntimeError error =
            push.inline_copy(engine,
                             destination + offset,
                             static_cast<const uint8_t*>(source) + offset,
                             chunk);
        if (!succeeded(error)) {
            return error;
        }
        offset += chunk;
    }
    return RuntimeError::Ok;
}

}

MiniRuntimeManager& MiniRuntimeManager::instance() {
    static MiniRuntimeManager manager;
    return manager;
}

MiniRuntimeManager::~MiniRuntimeManager() {
    shutdown();
}

RuntimeError MiniRuntimeManager::initialize() {
    std::lock_guard<std::mutex> lock(mutex_);
    return initialize_locked();
}

RuntimeError MiniRuntimeManager::initialize_locked() {
    const RuntimeError error = open_device_locked();
    if (!succeeded(error)) {
        return error;
    }
    return create_context_locked();
}

RuntimeError MiniRuntimeManager::open_device_locked() {
    if (client_) {
        return RuntimeError::Ok;
    }

    auto client = std::make_unique<RmClient>();
    RuntimeError error = RmClient::open(client.get());
    if (!succeeded(error)) {
        return error;
    }

    const arch::Backend* backend = nullptr;
    error = arch::detect_backend(*client, &backend);
    if (!succeeded(error)) {
        return error;
    }

    GpuInfo gpu;
    error = query_gpu_info(*client, &gpu);
    if (!succeeded(error)) {
        return error;
    }

    client_ = std::move(client);
    backend_ = backend;
    gpu_ = gpu;
    return RuntimeError::Ok;
}

RuntimeError MiniRuntimeManager::create_context_locked() {
    if (channel_) {
        return RuntimeError::Ok;
    }

    RmHandle va_space = 0;
    RuntimeError error = client_->create_va_space(&va_space);
    if (!succeeded(error)) {
        return error;
    }
    va_space_ = va_space;
    memory_manager_ = std::make_unique<MemoryManager>(*client_, va_space_);

    error = memory_manager_->alloc(kGpFifoEntries * 8, &gpfifo_);
    if (!succeeded(error)) {
        shutdown_locked();
        return error;
    }
    error = memory_manager_->alloc(kPushBufferSize, &push_buffer_);
    if (!succeeded(error)) {
        shutdown_locked();
        return error;
    }
    error = memory_manager_->alloc(kControlBufferSize, &userd_);
    if (!succeeded(error)) {
        shutdown_locked();
        return error;
    }
    error = memory_manager_->alloc(kControlBufferSize, &error_notifier_);
    if (!succeeded(error)) {
        shutdown_locked();
        return error;
    }
    if (backend_->uses_software_gp_get()) {
        error = memory_manager_->alloc_pinned(kControlBufferSize, &software_gp_get_);
        if (!succeeded(error)) {
            shutdown_locked();
            return error;
        }
    }
    error = memory_manager_->alloc_pinned(kControlBufferSize, &completion_);
    if (!succeeded(error)) {
        shutdown_locked();
        return error;
    }
    error = memory_manager_->alloc_pinned(kStagingBufferSize, &staging_);
    if (!succeeded(error)) {
        shutdown_locked();
        return error;
    }
    error = memory_manager_->alloc_pinned(kStagingBufferSize, &staging2_);
    if (!succeeded(error)) {
        shutdown_locked();
        return error;
    }

    auto channel = std::make_unique<Channel>();
    error = Channel::create(*client_,
                            *backend_,
                            va_space_,
                            gpfifo_,
                            userd_,
                            error_notifier_,
                            software_gp_get_,
                            kGpFifoEntries,
                            channel.get());
    if (!succeeded(error)) {
        shutdown_locked();
        return error;
    }
    channel_ = std::move(channel);
    __atomic_store_n(static_cast<uint32_t*>(completion_.cpu_va), 0u, __ATOMIC_RELEASE);
    return RuntimeError::Ok;
}

RuntimeError MiniRuntimeManager::shutdown() {
    std::lock_guard<std::mutex> lock(mutex_);
    return shutdown_locked();
}

RuntimeError MiniRuntimeManager::shutdown_locked() {
    RuntimeError first_error = RuntimeError::Ok;

    channel_.reset();

    if (memory_manager_) {
        for (auto& entry : modules_) {
            memory_manager_->free(entry.second->qmd);
            memory_manager_->free(entry.second->constants);
            memory_manager_->free(entry.second->code);
        }
        memory_manager_->free(local_memory_);
        for (auto& entry : events_) {
            RuntimeError error = memory_manager_->free(entry.second->push_buffer);
            if (succeeded(first_error) && !succeeded(error)) {
                first_error = error;
            }
            error = memory_manager_->free_pinned(entry.second->semaphore);
            if (succeeded(first_error) && !succeeded(error)) {
                first_error = error;
            }
        }
        for (auto& entry : pinned_host_) {
            const RuntimeError error = memory_manager_->free_pinned(entry.second);
            if (succeeded(first_error) && !succeeded(error)) {
                first_error = error;
            }
        }
        pinned_host_.clear();
        for (auto& entry : allocations_) {
            const RuntimeError error = memory_manager_->free(entry.second.memory);
            if (succeeded(first_error) && !succeeded(error)) {
                first_error = error;
            }
        }
    }
    modules_.clear();
    events_.clear();
    allocations_.clear();

    if (memory_manager_) {
        auto remember_error = [&first_error](RuntimeError error) {
            if (succeeded(first_error) && !succeeded(error)) {
                first_error = error;
            }
        };
        remember_error(memory_manager_->free_pinned(staging2_));
        remember_error(memory_manager_->free_pinned(staging_));
        remember_error(memory_manager_->free_pinned(completion_));
        remember_error(memory_manager_->free_pinned(software_gp_get_));
        remember_error(memory_manager_->free(error_notifier_));
        remember_error(memory_manager_->free(userd_));
        remember_error(memory_manager_->free(push_buffer_));
        remember_error(memory_manager_->free(gpfifo_));
    }
    completion_payload_ = 0;
    memory_manager_.reset();

    if (client_ && va_space_ != 0) {
        const RuntimeError error = client_->free_object(client_->device_handle(), va_space_);
        if (succeeded(first_error) && !succeeded(error)) {
            first_error = error;
        }
    }
    va_space_ = 0;
    client_.reset();
    backend_ = nullptr;
    gpu_ = {};
    return first_error;
}

RuntimeError MiniRuntimeManager::get_device_count(int* count) {
    if (count == nullptr) {
        return RuntimeError::InvalidArgument;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const RuntimeError error = open_device_locked();
    if (!succeeded(error)) {
        *count = 0;
        return error;
    }
    *count = 1;
    return RuntimeError::Ok;
}

RuntimeError MiniRuntimeManager::get_device(int* device) {
    if (device == nullptr) {
        return RuntimeError::InvalidArgument;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const RuntimeError error = initialize_locked();
    if (!succeeded(error)) {
        return error;
    }
    *device = 0;
    return RuntimeError::Ok;
}

RuntimeError MiniRuntimeManager::set_device(int device) {
    if (device != 0) {
        return RuntimeError::InvalidArgument;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    return initialize_locked();
}

RuntimeError MiniRuntimeManager::get_device_name(char* name, uint64_t length) {
    if (name == nullptr || length == 0) {
        return RuntimeError::InvalidArgument;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const RuntimeError error = open_device_locked();
    if (!succeeded(error)) {
        return error;
    }
    std::snprintf(name, length, "mini_runtime %s (SASS 0x%x)", backend_->name(),
                  gpu_.sass_version);
    return RuntimeError::Ok;
}

RuntimeError MiniRuntimeManager::alloc(void** device_ptr, uint64_t size) {
    if (device_ptr == nullptr || size == 0) {
        return RuntimeError::InvalidArgument;
    }
    *device_ptr = nullptr;

    std::lock_guard<std::mutex> lock(mutex_);
    const RuntimeError error = initialize_locked();
    if (!succeeded(error)) {
        return error;
    }
    return alloc_locked(size, device_ptr);
}

RuntimeError MiniRuntimeManager::alloc_host(void** host_ptr, uint64_t size) {
    if (host_ptr == nullptr || size == 0) {
        return RuntimeError::InvalidArgument;
    }
    *host_ptr = nullptr;

    std::lock_guard<std::mutex> lock(mutex_);
    RuntimeError error = initialize_locked();
    if (!succeeded(error)) {
        return error;
    }
    PinnedHostMemory memory;
    error = memory_manager_->alloc_pinned(size, &memory);
    if (!succeeded(error)) {
        return error;
    }
    pinned_host_.emplace(reinterpret_cast<uintptr_t>(memory.cpu_va), memory);
    *host_ptr = memory.cpu_va;
    return RuntimeError::Ok;
}

RuntimeError MiniRuntimeManager::free_host(void* host_ptr) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto found = pinned_host_.find(reinterpret_cast<uintptr_t>(host_ptr));
    if (found == pinned_host_.end() || !memory_manager_) {
        return RuntimeError::InvalidArgument;
    }
    PinnedHostMemory memory = found->second;
    pinned_host_.erase(found);
    return memory_manager_->free_pinned(memory);
}

bool MiniRuntimeManager::pinned_gpu_address_locked(const void* ptr,
                                                   uint64_t size,
                                                   GpuVa* gpu_va) const {
    const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
    auto found = pinned_host_.upper_bound(address);
    if (found == pinned_host_.begin()) {
        return false;
    }
    --found;
    const uint64_t offset = address - found->first;
    if (offset > found->second.size || size > found->second.size - offset) {
        return false;
    }
    *gpu_va = found->second.gpu_va + offset;
    return true;
}

RuntimeError MiniRuntimeManager::copy_engine_range_locked(GpuVa source,
                                                          GpuVa destination,
                                                          uint64_t size,
                                                          bool flush_system_memory) {
    uint64_t offset = 0;
    while (offset < size) {
        const uint32_t chunk = static_cast<uint32_t>(
            std::min<uint64_t>(size - offset, kMaxCopyEngineChunk));
        const RuntimeError error = submit_copy_engine_locked(source + offset,
                                                              destination + offset,
                                                              chunk,
                                                              flush_system_memory);
        if (!succeeded(error)) {
            return error;
        }
        offset += chunk;
    }
    return RuntimeError::Ok;
}

RuntimeError MiniRuntimeManager::alloc_locked(uint64_t size, void** device_ptr) {
    DeviceMemory memory;
    RuntimeError error = memory_manager_->alloc(size, &memory);
    if (!succeeded(error)) {
        return error;
    }
    if (memory.gpu_va == 0 || memory.cpu_va == nullptr) {
        memory_manager_->free(memory);
        return RuntimeError::RmError;
    }

    const GpuVa gpu_va = memory.gpu_va;
    const auto inserted = allocations_.emplace(gpu_va, Allocation{memory, size});
    if (!inserted.second) {
        memory_manager_->free(memory);
        return RuntimeError::RmError;
    }

    *device_ptr = reinterpret_cast<void*>(gpu_va);
    return RuntimeError::Ok;
}

RuntimeError MiniRuntimeManager::free(void* device_ptr) {
    if (device_ptr == nullptr) {
        return RuntimeError::Ok;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (!memory_manager_) {
        return RuntimeError::NotInitialized;
    }

    const GpuVa gpu_va = reinterpret_cast<GpuVa>(device_ptr);
    auto allocation = allocations_.find(gpu_va);
    if (allocation == allocations_.end()) {
        return RuntimeError::InvalidArgument;
    }

    RuntimeError error = memory_manager_->free(allocation->second.memory);
    if (succeeded(error)) {
        allocations_.erase(allocation);
    }
    return error;
}

MiniRuntimeManager::AllocationMap::iterator
MiniRuntimeManager::find_containing_locked(const void* ptr) {
    const GpuVa address = reinterpret_cast<GpuVa>(ptr);
    auto allocation = allocations_.upper_bound(address);
    if (allocation == allocations_.begin()) {
        return allocations_.end();
    }
    --allocation;

    const GpuVa base = allocation->first;
    const uint64_t offset = address - base;
    if (offset >= allocation->second.requested_size) {
        return allocations_.end();
    }
    return allocation;
}

bool MiniRuntimeManager::contains_range_locked(AllocationMap::iterator allocation,
                                               const void* ptr,
                                               uint64_t size) {
    if (allocation == allocations_.end()) {
        return false;
    }

    const GpuVa address = reinterpret_cast<GpuVa>(ptr);
    const uint64_t offset = address - allocation->first;
    return offset <= allocation->second.requested_size &&
           size <= allocation->second.requested_size - offset;
}

void* MiniRuntimeManager::cpu_pointer_locked(AllocationMap::iterator allocation,
                                             const void* ptr) {
    const GpuVa address = reinterpret_cast<GpuVa>(ptr);
    const uint64_t offset = address - allocation->first;
    auto* cpu_base = static_cast<unsigned char*>(allocation->second.memory.cpu_va);
    return cpu_base + offset;
}

GpuVa MiniRuntimeManager::gpu_address_locked(AllocationMap::iterator allocation,
                                             const void* ptr) {
    const GpuVa address = reinterpret_cast<GpuVa>(ptr);
    return allocation->second.memory.gpu_va + (address - allocation->first);
}

static uint32_t pipeline_chunk_size(uint64_t size) {
    const uint64_t quarter = (size / 4 + 4095) & ~uint64_t{4095};
    return static_cast<uint32_t>(
        std::min<uint64_t>(kStagingBufferSize, std::max<uint64_t>(kPipelineThreshold, quarter)));
}

uint32_t MiniRuntimeManager::next_completion_payload_locked() {
    ++completion_payload_;
    if (completion_payload_ == 0) {
        ++completion_payload_;
    }
    return completion_payload_;
}

RuntimeError MiniRuntimeManager::query_payload_locked(const void* cpu_va,
                                                      uint32_t payload) const {
    if (cpu_va == nullptr) {
        return RuntimeError::NotInitialized;
    }

    const auto* value = static_cast<const uint32_t*>(cpu_va);
    return __atomic_load_n(value, __ATOMIC_ACQUIRE) == payload
        ? RuntimeError::Ok
        : RuntimeError::NotReady;
}

RuntimeError MiniRuntimeManager::wait_for_payload_locked(const void* cpu_va,
                                                         uint32_t payload) const {
    const auto start = std::chrono::steady_clock::now();
    const auto deadline = start + kCompletionTimeout;
    for (;;) {
        const RuntimeError query = query_payload_locked(cpu_va, payload);
        if (query != RuntimeError::NotReady) {
            if (succeeded(query)) {
                std::atomic_thread_fence(std::memory_order_acquire);
            }
            return query;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            return RuntimeError::Timeout;
        }
        if (now - start < kPauseDuration) {
            cpu_relax();
        } else if (now - start < kSpinDuration) {
            std::this_thread::yield();
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
}

RuntimeError MiniRuntimeManager::wait_for_completion_locked(uint32_t payload) {
    return wait_for_payload_locked(completion_.cpu_va, payload);
}

MiniRuntimeManager::EventMap::iterator
MiniRuntimeManager::find_event_locked(void* event_handle) {
    return events_.find(event_handle);
}

RuntimeError MiniRuntimeManager::query_event_locked(const Event& event) const {
    if (!event.recorded) {
        return RuntimeError::Ok;
    }
    return query_payload_locked(event.semaphore.cpu_va, event.payload);
}

RuntimeError MiniRuntimeManager::synchronize_event_locked(const Event& event) const {
    if (!event.recorded) {
        return RuntimeError::Ok;
    }
    return wait_for_payload_locked(event.semaphore.cpu_va, event.payload);
}

RuntimeError MiniRuntimeManager::upload_locked(GpuVa destination,
                                               const void* src,
                                               uint64_t size) {
    if (backend_->supports(arch::BackendCapability::Compute) &&
        size <= backend_->max_inline_copy_bytes()) {
        return submit_inline_copy_locked(destination, src, size);
    }

    const auto* source = static_cast<const uint8_t*>(src);
    if (size > kPipelineThreshold && can_pipeline_copies_locked()) {
        return upload_pipelined_locked(destination, source, size);
    }
    uint64_t offset = 0;
    while (offset < size) {
        const uint32_t chunk = static_cast<uint32_t>(
            std::min<uint64_t>(size - offset, staging_.size));
        std::memcpy(staging_.cpu_va, source + offset, chunk);
        __builtin___clear_cache(static_cast<char*>(staging_.cpu_va),
                                static_cast<char*>(staging_.cpu_va) + chunk);
        std::atomic_thread_fence(std::memory_order_release);
        const RuntimeError error = submit_copy_engine_locked(staging_.gpu_va,
                                                              destination + offset,
                                                              chunk,
                                                              false);
        if (!succeeded(error)) {
            return error;
        }
        offset += chunk;
    }
    return RuntimeError::Ok;
}

bool MiniRuntimeManager::can_pipeline_copies_locked() const {
    return backend_ != nullptr && backend_->uses_software_gp_get() &&
           staging2_.cpu_va != nullptr && staging2_.gpu_va != 0;
}

RuntimeError MiniRuntimeManager::start_copy_engine_locked(uint32_t slot,
                                                          GpuVa source,
                                                          GpuVa destination,
                                                          uint32_t size,
                                                          bool flush_system_memory,
                                                          PipelinedCopy* copy) {
    const uint32_t payload = next_completion_payload_locked();
    PushBuffer push(*backend_);
    RuntimeError error = push.copy_engine_copy(channel_->copy_class_engine_id(),
                                               source,
                                               destination,
                                               size,
                                               flush_system_memory);
    if (succeeded(error)) {
        error = push.copy_engine_semaphore_release(completion_.gpu_va, payload);
    }
    if (!succeeded(error)) {
        return error;
    }
    DeviceMemory segment = push_buffer_;
    segment.size = push_buffer_.size / 2;
    segment.gpu_va = push_buffer_.gpu_va + slot * segment.size;
    segment.cpu_va = static_cast<uint8_t*>(push_buffer_.cpu_va) + slot * segment.size;
    error = channel_->submit(segment, push);
    if (succeeded(error)) {
        copy->payload = payload;
        copy->gp_put = channel_->gp_put();
    }
    return error;
}

RuntimeError MiniRuntimeManager::wait_for_copy_locked(const PipelinedCopy& copy,
                                                      uint32_t later_gp_put) const {
    const auto* value = static_cast<const uint32_t*>(completion_.cpu_va);
    const auto deadline = std::chrono::steady_clock::now() + kCompletionTimeout;
    for (;;) {
        const uint32_t seen = __atomic_load_n(value, __ATOMIC_ACQUIRE);
        if (seen != 0 && static_cast<int32_t>(seen - copy.payload) >= 0) {
            const uint32_t gp_get = channel_->gp_get();
            if (gp_get == copy.gp_put || gp_get == later_gp_put) {
                std::atomic_thread_fence(std::memory_order_acquire);
                return RuntimeError::Ok;
            }
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            return RuntimeError::Timeout;
        }
        std::this_thread::yield();
    }
}

RuntimeError MiniRuntimeManager::upload_pipelined_locked(GpuVa destination,
                                                         const uint8_t* source,
                                                         uint64_t size) {
    PinnedHostMemory* const buffers[2] = {&staging_, &staging2_};
    PipelinedCopy in_flight[2];
    __atomic_store_n(static_cast<uint32_t*>(completion_.cpu_va), 0u, __ATOMIC_RELEASE);

    const uint32_t chunk_size = pipeline_chunk_size(size);
    RuntimeError error = RuntimeError::Ok;
    uint64_t offset = 0;
    for (uint32_t index = 0; offset < size && succeeded(error); ++index) {
        const uint32_t slot = index & 1U;
        if (in_flight[slot].payload != 0) {
            error = wait_for_copy_locked(in_flight[slot], in_flight[slot ^ 1U].gp_put);
            in_flight[slot].payload = 0;
            if (!succeeded(error)) {
                break;
            }
        }
        const uint32_t chunk = static_cast<uint32_t>(
            std::min<uint64_t>(size - offset, chunk_size));
        std::memcpy(buffers[slot]->cpu_va, source + offset, chunk);
        std::atomic_thread_fence(std::memory_order_release);
        error = start_copy_engine_locked(slot, buffers[slot]->gpu_va, destination + offset,
                                         chunk, false, &in_flight[slot]);
        offset += chunk;
    }
    const uint32_t older = in_flight[0].payload != 0 && in_flight[1].payload != 0 &&
                               static_cast<int32_t>(in_flight[1].payload - in_flight[0].payload) < 0
                               ? 1U
                               : 0U;
    for (uint32_t step = 0; step < 2; ++step) {
        const uint32_t slot = step == 0 ? older : older ^ 1U;
        if (in_flight[slot].payload != 0) {
            const RuntimeError waited =
                wait_for_copy_locked(in_flight[slot], in_flight[slot ^ 1U].gp_put);
            in_flight[slot].payload = 0;
            if (succeeded(error)) {
                error = waited;
            }
        }
    }
    return error;
}

RuntimeError MiniRuntimeManager::download_pipelined_locked(uint8_t* destination,
                                                           GpuVa source,
                                                           uint64_t size) {
    PinnedHostMemory* const buffers[2] = {&staging_, &staging2_};
    struct Pending {
        PipelinedCopy copy;
        uint32_t slot = 0;
        uint32_t chunk = 0;
        uint64_t offset = 0;
    } previous;
    __atomic_store_n(static_cast<uint32_t*>(completion_.cpu_va), 0u, __ATOMIC_RELEASE);

    const auto drain = [&](const Pending& pending, uint32_t later_gp_put) {
        const RuntimeError error = wait_for_copy_locked(pending.copy, later_gp_put);
        if (succeeded(error)) {
            std::memcpy(destination + pending.offset, buffers[pending.slot]->cpu_va,
                        pending.chunk);
        }
        return error;
    };

    const uint32_t chunk_size = pipeline_chunk_size(size);
    RuntimeError error = RuntimeError::Ok;
    uint64_t offset = 0;
    for (uint32_t index = 0; offset < size && succeeded(error); ++index) {
        Pending current;
        current.slot = index & 1U;
        current.offset = offset;
        current.chunk = static_cast<uint32_t>(std::min<uint64_t>(size - offset, chunk_size));
        error = start_copy_engine_locked(current.slot, source + offset,
                                         buffers[current.slot]->gpu_va, current.chunk, true,
                                         &current.copy);
        if (previous.copy.payload != 0) {
            const RuntimeError drained =
                drain(previous, succeeded(error) ? current.copy.gp_put : previous.copy.gp_put);
            if (succeeded(error)) {
                error = drained;
            }
        }
        previous = current;
        offset += current.chunk;
    }
    if (previous.copy.payload != 0) {
        const RuntimeError drained = drain(previous, previous.copy.gp_put);
        if (succeeded(error)) {
            error = drained;
        }
    }
    return error;
}

RuntimeError MiniRuntimeManager::submit_inline_copy_locked(GpuVa destination,
                                                            const void* source,
                                                            uint64_t size) {
    if (!channel_ || backend_ == nullptr) {
        return RuntimeError::NotInitialized;
    }
    if (!backend_->supports(arch::BackendCapability::Compute)) {
        return RuntimeError::NotSupported;
    }
    if (size > backend_->max_inline_copy_bytes()) {
        return RuntimeError::InvalidArgument;
    }

    const uint32_t payload = next_completion_payload_locked();
    __atomic_store_n(static_cast<uint32_t*>(completion_.cpu_va), 0u, __ATOMIC_RELEASE);

    PushBuffer push(*backend_);
    RuntimeError error = push.inline_copy(channel_->compute_class_engine_id(),
                                           destination,
                                           source,
                                           static_cast<size_t>(size));
    if (!succeeded(error)) {
        return error;
    }
    error = push.semaphore_release(completion_.gpu_va,
                                   payload,
                                   SemaphoreTimestamp::Disable);
    if (!succeeded(error)) {
        return error;
    }
    error = channel_->submit(push_buffer_, push);
    if (!succeeded(error)) {
        return error;
    }
    return wait_for_completion_locked(payload);
}

RuntimeError MiniRuntimeManager::submit_copy_engine_locked(GpuVa source,
                                                            GpuVa destination,
                                                            uint32_t size,
                                                            bool flush_system_memory) {
    if (!channel_ || backend_ == nullptr) {
        return RuntimeError::NotInitialized;
    }
    if (!backend_->supports(arch::BackendCapability::Copy)) {
        return RuntimeError::NotSupported;
    }

    const uint32_t payload = next_completion_payload_locked();
    __atomic_store_n(static_cast<uint32_t*>(completion_.cpu_va), 0u, __ATOMIC_RELEASE);

    PushBuffer push(*backend_);
    RuntimeError error = push.copy_engine_copy(channel_->copy_class_engine_id(),
                                                source,
                                                destination,
                                                size,
                                                flush_system_memory);
    if (!succeeded(error)) {
        return error;
    }
    error = push.copy_engine_semaphore_release(completion_.gpu_va, payload);
    if (!succeeded(error)) {
        return error;
    }
    error = channel_->submit(push_buffer_, push);
    if (!succeeded(error)) {
        return error;
    }
    return wait_for_completion_locked(payload);
}

RuntimeError MiniRuntimeManager::create_event(void** event_handle) {
    if (event_handle == nullptr) {
        return RuntimeError::InvalidArgument;
    }
    *event_handle = nullptr;

    std::lock_guard<std::mutex> lock(mutex_);
    RuntimeError error = initialize_locked();
    if (!succeeded(error)) {
        return error;
    }

    auto event = std::make_unique<Event>();
    Event* handle = event.get();
    const auto inserted = events_.emplace(handle, std::move(event));
    if (!inserted.second) {
        return RuntimeError::RmError;
    }

    Event& registered = *inserted.first->second;
    error = memory_manager_->alloc_pinned(kControlBufferSize, &registered.semaphore);
    if (!succeeded(error)) {
        events_.erase(inserted.first);
        return error;
    }

    error = memory_manager_->alloc(kControlBufferSize, &registered.push_buffer);
    if (!succeeded(error)) {
        memory_manager_->free_pinned(registered.semaphore);
        events_.erase(inserted.first);
        return error;
    }

    __atomic_store_n(static_cast<uint32_t*>(registered.semaphore.cpu_va),
                     0u,
                     __ATOMIC_RELEASE);
    *event_handle = handle;
    return RuntimeError::Ok;
}

RuntimeError MiniRuntimeManager::destroy_event(void* event_handle) {
    if (event_handle == nullptr) {
        return RuntimeError::InvalidArgument;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    auto event = find_event_locked(event_handle);
    if (event == events_.end() || !memory_manager_) {
        return RuntimeError::InvalidArgument;
    }

    RuntimeError error = synchronize_event_locked(*event->second);
    if (!succeeded(error)) {
        return error;
    }

    RuntimeError first_error = memory_manager_->free(event->second->push_buffer);
    error = memory_manager_->free_pinned(event->second->semaphore);
    if (succeeded(first_error) && !succeeded(error)) {
        first_error = error;
    }
    events_.erase(event);
    return first_error;
}

RuntimeError MiniRuntimeManager::record_event(void* event_handle) {
    if (event_handle == nullptr) {
        return RuntimeError::InvalidArgument;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    auto event = find_event_locked(event_handle);
    if (event == events_.end() || !channel_ || backend_ == nullptr) {
        return RuntimeError::InvalidArgument;
    }

    Event& target = *event->second;
    RuntimeError error = synchronize_event_locked(target);
    if (!succeeded(error)) {
        return error;
    }

    uint32_t payload = target.payload + 1;
    if (payload == 0) {
        ++payload;
    }

    PushBuffer push(*backend_);
    error = push.semaphore_release(target.semaphore.gpu_va,
                                   payload,
                                   SemaphoreTimestamp::Disable);
    if (!succeeded(error)) {
        return error;
    }
    error = channel_->submit(target.push_buffer, push);
    if (!succeeded(error)) {
        return error;
    }

    target.payload = payload;
    target.recorded = true;
    return RuntimeError::Ok;
}

RuntimeError MiniRuntimeManager::query_event(void* event_handle) {
    if (event_handle == nullptr) {
        return RuntimeError::InvalidArgument;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const auto event = find_event_locked(event_handle);
    if (event == events_.end()) {
        return RuntimeError::InvalidArgument;
    }
    return query_event_locked(*event->second);
}

RuntimeError MiniRuntimeManager::synchronize_event(void* event_handle) {
    if (event_handle == nullptr) {
        return RuntimeError::InvalidArgument;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const auto event = find_event_locked(event_handle);
    if (event == events_.end()) {
        return RuntimeError::InvalidArgument;
    }
    return synchronize_event_locked(*event->second);
}

RuntimeError MiniRuntimeManager::copy(void* dst,
                                      const void* src,
                                      uint64_t size,
                                      CopyKind kind) {
    if (size == 0) {
        return RuntimeError::Ok;
    }
    if (dst == nullptr || src == nullptr) {
        return RuntimeError::InvalidArgument;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const auto dst_allocation = find_containing_locked(dst);
    const auto src_allocation = find_containing_locked(src);
    const bool dst_is_device = dst_allocation != allocations_.end();
    const bool src_is_device = src_allocation != allocations_.end();

    if (kind == CopyKind::Default) {
        if (dst_is_device && src_is_device) {
            kind = CopyKind::DeviceToDevice;
        } else if (dst_is_device) {
            kind = CopyKind::HostToDevice;
        } else if (src_is_device) {
            kind = CopyKind::DeviceToHost;
        } else {
            kind = CopyKind::HostToHost;
        }
    }

    switch (kind) {
        case CopyKind::HostToHost:
            if (dst_is_device || src_is_device) {
                return RuntimeError::InvalidArgument;
            }
            std::memmove(dst, src, size);
            return RuntimeError::Ok;
        case CopyKind::HostToDevice:
            if (!dst_is_device || src_is_device ||
                !contains_range_locked(dst_allocation, dst, size)) {
                return RuntimeError::InvalidArgument;
            }
            break;
        case CopyKind::DeviceToHost:
            if (dst_is_device || !src_is_device ||
                !contains_range_locked(src_allocation, src, size)) {
                return RuntimeError::InvalidArgument;
            }
            break;
        case CopyKind::DeviceToDevice:
            if (!dst_is_device || !src_is_device ||
                !contains_range_locked(dst_allocation, dst, size) ||
                !contains_range_locked(src_allocation, src, size)) {
                return RuntimeError::InvalidArgument;
            }
            break;
        case CopyKind::Default:
            return RuntimeError::InvalidArgument;
    }

    if (!channel_ || backend_ == nullptr || staging_.cpu_va == nullptr ||
        staging_.gpu_va == 0) {
        return RuntimeError::NotInitialized;
    }

    GpuVa pinned = 0;
    if (kind == CopyKind::HostToDevice) {
        if (pinned_gpu_address_locked(src, size, &pinned)) {
            return copy_engine_range_locked(pinned, gpu_address_locked(dst_allocation, dst),
                                            size, false);
        }
        return upload_locked(gpu_address_locked(dst_allocation, dst), src, size);
    }
    if (kind == CopyKind::DeviceToHost && pinned_gpu_address_locked(dst, size, &pinned)) {
        return copy_engine_range_locked(gpu_address_locked(src_allocation, src), pinned, size,
                                        true);
    }

    if (kind == CopyKind::DeviceToHost) {
        const GpuVa source = gpu_address_locked(src_allocation, src);
        auto* destination = static_cast<uint8_t*>(dst);
        if (size > kPipelineThreshold && can_pipeline_copies_locked()) {
            return download_pipelined_locked(destination, source, size);
        }
        uint64_t offset = 0;
        while (offset < size) {
            const uint32_t chunk = static_cast<uint32_t>(
                std::min<uint64_t>(size - offset, staging_.size));
            const RuntimeError error = submit_copy_engine_locked(source + offset,
                                                                  staging_.gpu_va,
                                                                  chunk,
                                                                  true);
            if (!succeeded(error)) {
                return error;
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            std::memcpy(destination + offset, staging_.cpu_va, chunk);
            offset += chunk;
        }
        return RuntimeError::Ok;
    }

    const GpuVa source = gpu_address_locked(src_allocation, src);
    const GpuVa destination = gpu_address_locked(dst_allocation, dst);
    uint64_t offset = 0;
    while (offset < size) {
        const uint32_t chunk = static_cast<uint32_t>(
            std::min<uint64_t>(size - offset, kMaxCopyEngineChunk));
        const RuntimeError error = submit_copy_engine_locked(source + offset,
                                                              destination + offset,
                                                              chunk,
                                                              false);
        if (!succeeded(error)) {
            return error;
        }
        offset += chunk;
    }
    return RuntimeError::Ok;
}

RuntimeError MiniRuntimeManager::memset(void* device_ptr, int value, uint64_t size) {
    if (size == 0) {
        return RuntimeError::Ok;
    }
    if (device_ptr == nullptr) {
        return RuntimeError::InvalidArgument;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const auto allocation = find_containing_locked(device_ptr);
    if (!contains_range_locked(allocation, device_ptr, size)) {
        return RuntimeError::InvalidArgument;
    }

    std::memset(cpu_pointer_locked(allocation, device_ptr), value, size);
    return RuntimeError::Ok;
}

RuntimeError MiniRuntimeManager::synchronize() {
    std::lock_guard<std::mutex> lock(mutex_);
    RuntimeError error = initialize_locked();
    if (!succeeded(error)) {
        return error;
    }
    for (const auto& event : events_) {
        error = synchronize_event_locked(*event.second);
        if (!succeeded(error)) {
            return error;
        }
    }
    return RuntimeError::Ok;
}

RuntimeError MiniRuntimeManager::load_module(const void* image,
                                             uint64_t size,
                                             void** module) {
    if (image == nullptr || size == 0 || module == nullptr) {
        return RuntimeError::InvalidArgument;
    }
    *module = nullptr;

    std::lock_guard<std::mutex> lock(mutex_);
    RuntimeError error = initialize_locked();
    if (!succeeded(error)) {
        return error;
    }

    auto loaded = std::make_unique<Module>();
    if (!load_cubin(image, size, nullptr, &loaded->kernel, nullptr)) {
        return RuntimeError::InvalidImage;
    }
    const CubinKernel& kernel = loaded->kernel;
    std::vector<uint8_t> code(kernel_code_size(kernel), 0);
    std::memcpy(code.data(), kernel.code.data(), kernel.code.size() * sizeof(uint32_t));
    const uint64_t global_size = kernel.global_init.size() * sizeof(uint32_t);

    void* global = nullptr;
    error = memory_manager_->alloc(code.size(), &loaded->code);
    if (succeeded(error)) {
        error = memory_manager_->alloc(kConstantBufferSize, &loaded->constants);
    }
    if (succeeded(error)) {
        error = memory_manager_->alloc(kControlBufferSize, &loaded->qmd);
    }
    if (succeeded(error)) {
        error = alloc_locked(std::max<uint64_t>(global_size, sizeof(uint32_t)), &global);
        loaded->global = reinterpret_cast<GpuVa>(global);
    }
    if (succeeded(error)) {
        error = upload_locked(loaded->code.gpu_va, code.data(), code.size());
    }
    if (succeeded(error) && global_size != 0) {
        error = upload_locked(loaded->global, kernel.global_init.data(), global_size);
    }
    if (!succeeded(error)) {
        free_module_locked(*loaded);
        return error;
    }

    *module = loaded.get();
    modules_.emplace(loaded.get(), std::move(loaded));
    return RuntimeError::Ok;
}

void MiniRuntimeManager::free_module_locked(Module& module) {
    memory_manager_->free(module.qmd);
    memory_manager_->free(module.constants);
    memory_manager_->free(module.code);
    auto global = allocations_.find(module.global);
    if (global != allocations_.end()) {
        memory_manager_->free(global->second.memory);
        allocations_.erase(global);
    }
}

RuntimeError MiniRuntimeManager::unload_module(void* module) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto found = modules_.find(module);
    if (found == modules_.end()) {
        return RuntimeError::InvalidArgument;
    }
    free_module_locked(*found->second);
    modules_.erase(found);
    return RuntimeError::Ok;
}

RuntimeError MiniRuntimeManager::get_function(void* module,
                                              const char* name,
                                              void** function) {
    if (name == nullptr || function == nullptr) {
        return RuntimeError::InvalidArgument;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    auto found = modules_.find(module);
    if (found == modules_.end()) {
        return RuntimeError::InvalidArgument;
    }
    if (found->second->kernel.name != name) {
        return RuntimeError::NotFound;
    }
    *function = module;
    return RuntimeError::Ok;
}

RuntimeError MiniRuntimeManager::get_global(void* module,
                                            const char* name,
                                            void** device_ptr,
                                            uint64_t* size) {
    if (name == nullptr) {
        return RuntimeError::InvalidArgument;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    auto found = modules_.find(module);
    if (found == modules_.end()) {
        return RuntimeError::InvalidArgument;
    }
    for (const CubinGlobal& global : found->second->kernel.globals) {
        if (global.name != name) {
            continue;
        }
        if (device_ptr != nullptr) {
            *device_ptr = reinterpret_cast<void*>(found->second->global + global.offset);
        }
        if (size != nullptr) {
            *size = global.size;
        }
        return RuntimeError::Ok;
    }
    return RuntimeError::NotFound;
}

RuntimeError MiniRuntimeManager::launch_kernel(void* function,
                                               const LaunchGeometry& geometry,
                                               void** args) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto found = modules_.find(function);
    if (found == modules_.end()) {
        return RuntimeError::InvalidArgument;
    }
    const Module& module = *found->second;
    const CubinKernel& kernel = module.kernel;

    if (local_memory_.gpu_va == 0) {
        const RuntimeError error = memory_manager_->alloc(local_memory_size(gpu_), &local_memory_);
        if (!succeeded(error)) {
            return error;
        }
    }

    std::vector<uint8_t> params(kernel.param_size, 0);
    for (size_t index = 0; index < kernel.params.size(); ++index) {
        const KernelParam& param = kernel.params[index];
        if (args == nullptr || args[index] == nullptr ||
            param.offset + param.size > params.size()) {
            return RuntimeError::InvalidArgument;
        }
        std::memcpy(params.data() + param.offset, args[index], param.size);
    }

    const uint32_t payload = next_completion_payload_locked();
    __atomic_store_n(static_cast<uint32_t*>(completion_.cpu_va), 0u, __ATOMIC_RELEASE);
    const KernelAddresses addresses{module.code.gpu_va,
                                    module.constants.gpu_va,
                                    module.global,
                                    module.qmd.gpu_va,
                                    local_memory_.gpu_va,
                                    completion_.gpu_va};
    LaunchImage image;
    RuntimeError error = build_launch_image(*backend_, gpu_, kernel, params.data(),
                                            params.size(), geometry, addresses, payload,
                                            &image);
    if (!succeeded(error)) {
        return error;
    }

    PushBuffer push(*backend_);
    const uint32_t engine = channel_->compute_class_engine_id();
    error = append_inline_upload(push, *backend_, engine, addresses.constants,
                                 image.constants.data(), image.constants.size());
    if (succeeded(error)) {
        error = append_inline_upload(push, *backend_, engine, addresses.qmd,
                                     image.qmd.data(), image.qmd.size() * sizeof(uint32_t));
    }
    if (succeeded(error)) {
        error = push.compute_launch(engine, image.launch);
    }
    if (succeeded(error)) {
        error = channel_->submit(push_buffer_, push);
    }
    if (!succeeded(error)) {
        return error;
    }
    return wait_for_completion_locked(payload);
}

}

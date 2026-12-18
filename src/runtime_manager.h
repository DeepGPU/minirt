#pragma once

#include "src/channel.h"
#include "src/cubin_loader.h"
#include "src/gpu_info.h"
#include "src/launch_image.h"
#include "src/memory_manager.h"
#include "src/push_buffer.h"
#include "src/result.h"
#include "src/rm_client.h"
#include "src/types.h"

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>

namespace mini_runtime {

enum class CopyKind {
    HostToHost,
    HostToDevice,
    DeviceToHost,
    DeviceToDevice,
    Default,
};

class MiniRuntimeManager final {
public:
    static MiniRuntimeManager& instance();

    RuntimeError initialize();
    RuntimeError shutdown();

    RuntimeError get_device_count(int* count);
    RuntimeError get_device(int* device);
    RuntimeError set_device(int device);
    RuntimeError get_device_name(char* name, uint64_t length);

    RuntimeError alloc(void** device_ptr, uint64_t size);
    RuntimeError free(void* device_ptr);
    RuntimeError alloc_host(void** host_ptr, uint64_t size);
    RuntimeError free_host(void* host_ptr);
    RuntimeError copy(void* dst, const void* src, uint64_t size, CopyKind kind);
    RuntimeError memset(void* device_ptr, int value, uint64_t size);
    RuntimeError synchronize();

    RuntimeError create_event(void** event_handle);
    RuntimeError destroy_event(void* event_handle);
    RuntimeError record_event(void* event_handle);
    RuntimeError query_event(void* event_handle);
    RuntimeError synchronize_event(void* event_handle);

    RuntimeError load_module(const void* image, uint64_t size, void** module);
    RuntimeError unload_module(void* module);
    RuntimeError get_function(void* module, const char* name, void** function);
    RuntimeError get_global(void* module, const char* name, void** device_ptr, uint64_t* size);
    RuntimeError launch_kernel(void* function, const LaunchGeometry& geometry, void** args);

    MiniRuntimeManager(const MiniRuntimeManager&) = delete;
    MiniRuntimeManager& operator=(const MiniRuntimeManager&) = delete;

private:
    struct Allocation {
        DeviceMemory memory;
        uint64_t requested_size = 0;
    };

    struct Event {
        PinnedHostMemory semaphore;
        DeviceMemory push_buffer;
        uint32_t payload = 0;
        bool recorded = false;
    };

    struct Module {
        CubinKernel kernel;
        DeviceMemory code;
        DeviceMemory constants;
        DeviceMemory qmd;
        GpuVa global = 0;
    };

    using AllocationMap = std::map<GpuVa, Allocation>;
    using EventMap = std::map<void*, std::unique_ptr<Event>>;
    using PinnedHostMap = std::map<uintptr_t, PinnedHostMemory>;
    using ModuleMap = std::map<void*, std::unique_ptr<Module>>;

    MiniRuntimeManager() = default;
    ~MiniRuntimeManager();

    RuntimeError initialize_locked();
    RuntimeError open_device_locked();
    RuntimeError create_context_locked();
    RuntimeError shutdown_locked();
    RuntimeError alloc_locked(uint64_t size, void** device_ptr);
    void free_module_locked(Module& module);
    AllocationMap::iterator find_containing_locked(const void* ptr);
    bool contains_range_locked(AllocationMap::iterator allocation,
                               const void* ptr,
                               uint64_t size);
    void* cpu_pointer_locked(AllocationMap::iterator allocation, const void* ptr);
    GpuVa gpu_address_locked(AllocationMap::iterator allocation, const void* ptr);
    bool pinned_gpu_address_locked(const void* ptr, uint64_t size, GpuVa* gpu_va) const;
    RuntimeError copy_engine_range_locked(GpuVa source,
                                          GpuVa destination,
                                          uint64_t size,
                                          bool flush_system_memory);
    uint32_t next_completion_payload_locked();
    RuntimeError query_payload_locked(const void* cpu_va, uint32_t payload) const;
    RuntimeError wait_for_payload_locked(const void* cpu_va, uint32_t payload) const;
    RuntimeError wait_for_completion_locked(uint32_t payload);
    EventMap::iterator find_event_locked(void* event_handle);
    RuntimeError query_event_locked(const Event& event) const;
    RuntimeError synchronize_event_locked(const Event& event) const;
    RuntimeError upload_locked(GpuVa destination, const void* src, uint64_t size);
    RuntimeError submit_inline_copy_locked(GpuVa destination,
                                           const void* source,
                                           uint64_t size);
    RuntimeError submit_copy_engine_locked(GpuVa source,
                                           GpuVa destination,
                                           uint32_t size,
                                           bool flush_system_memory);
    bool can_pipeline_copies_locked() const;
    struct PipelinedCopy {
        uint32_t payload = 0;
        uint32_t gp_put = 0;
    };
    RuntimeError start_copy_engine_locked(uint32_t slot,
                                          GpuVa source,
                                          GpuVa destination,
                                          uint32_t size,
                                          bool flush_system_memory,
                                          PipelinedCopy* copy);
    RuntimeError wait_for_copy_locked(const PipelinedCopy& copy, uint32_t later_gp_put) const;
    RuntimeError upload_pipelined_locked(GpuVa destination, const uint8_t* source, uint64_t size);
    RuntimeError download_pipelined_locked(uint8_t* destination, GpuVa source, uint64_t size);

    std::unique_ptr<RmClient> client_;
    std::unique_ptr<MemoryManager> memory_manager_;
    std::unique_ptr<Channel> channel_;
    const arch::Backend* backend_ = nullptr;
    RmHandle va_space_ = 0;
    DeviceMemory gpfifo_;
    DeviceMemory push_buffer_;
    DeviceMemory userd_;
    DeviceMemory error_notifier_;
    PinnedHostMemory software_gp_get_;
    PinnedHostMemory completion_;
    PinnedHostMemory staging_;
    PinnedHostMemory staging2_;
    uint32_t completion_payload_ = 0;
    GpuInfo gpu_;
    DeviceMemory local_memory_;
    AllocationMap allocations_;
    PinnedHostMap pinned_host_;
    EventMap events_;
    ModuleMap modules_;
    std::mutex mutex_;
};

}

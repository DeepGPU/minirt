#pragma once

#include "src/result.h"
#include "src/rm_client.h"
#include "src/arch/word_buffer.h"
#include "src/types.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mini_runtime {
namespace arch {

enum class GpuArchitecture {
    Ampere,
    Blackwell,
};

enum class BackendCapability {
    Semaphore,
    Compute,
    Copy,
};

struct ComputeLaunchConfig {
    GpuVa qmd_gpu_va = 0;
    GpuVa local_memory_gpu_va = 0;
    uint64_t local_memory_bytes_per_tpc = 0;
    uint32_t max_tpc_count = 0;
    GpuVa shared_memory_window = 0;
    GpuVa local_memory_window = 0;
};

class Backend {
public:
    virtual ~Backend() = default;

    virtual const char* name() const = 0;
    virtual GpuArchitecture architecture() const = 0;
    virtual bool supports(BackendCapability capability) const = 0;
    virtual size_t max_inline_copy_bytes() const = 0;
    virtual uint64_t usermode_region_size() const = 0;
    virtual uint32_t usermode_map_flags() const = 0;
    virtual bool uses_software_gp_get() const = 0;

    virtual RuntimeError alloc_channel_group(RmClient& client,
                                             RmHandle va_space,
                                             RmHandle* tsg) const = 0;
    virtual RuntimeError alloc_channel(RmClient& client,
                                       RmHandle tsg,
                                       RmHandle va_space,
                                       const DeviceMemory& gpfifo,
                                       const DeviceMemory& userd,
                                       const DeviceMemory& error_notifier,
                                       uint32_t gpfifo_entries,
                                       RmHandle* channel) const = 0;
    virtual RuntimeError alloc_compute_engine(RmClient& client,
                                              RmHandle channel,
                                              RmHandle* engine) const = 0;
    virtual RuntimeError alloc_copy_engine(RmClient& client,
                                           RmHandle channel,
                                           RmHandle* engine) const = 0;
    virtual RuntimeError get_class_engine_id(RmClient& client,
                                             RmHandle channel,
                                             RmHandle engine,
                                             uint32_t* class_engine_id) const = 0;
    virtual RuntimeError alloc_usermode(RmClient& client,
                                        RmHandle* usermode) const = 0;
    virtual RuntimeError get_work_submit_token(RmClient& client,
                                               RmHandle channel,
                                               uint32_t* token) const = 0;

    virtual uint32_t read_gp_get(const void* control,
                                 const void* software_gp_get) const = 0;
    virtual uint32_t read_gp_put(const void* control) const = 0;
    virtual void write_gp_put(void* control, uint32_t value) const = 0;
    virtual void ring_doorbell(void* usermode_region,
                               uint32_t doorbell_token) const = 0;

    virtual RuntimeError append_semaphore_release(WordBuffer& words,
                                                  GpuVa semaphore_gpu_va,
                                                  uint32_t payload_lo,
                                                  bool timestamp_enabled) const = 0;
    virtual RuntimeError append_inline_copy(WordBuffer& words,
                                            uint32_t compute_class_engine_id,
                                            GpuVa destination_gpu_va,
                                            const void* source,
                                            size_t size) const = 0;
    virtual RuntimeError append_copy_engine_copy(WordBuffer& words,
                                                 uint32_t copy_class_engine_id,
                                                 GpuVa source_gpu_va,
                                                 GpuVa destination_gpu_va,
                                                 uint32_t size,
                                                 bool flush_system_memory) const = 0;
    virtual RuntimeError append_copy_engine_semaphore_release(
        WordBuffer& words,
        GpuVa semaphore_gpu_va,
        uint32_t payload) const = 0;

    virtual RuntimeError append_compute_launch(WordBuffer&,
                                               uint32_t,
                                               const ComputeLaunchConfig&) const {
        return RuntimeError::NotSupported;
    }
};

RuntimeError select_backend_for_classes(const std::vector<uint32_t>& classes,
                                        const Backend** backend);
RuntimeError detect_backend(RmClient& client, const Backend** backend);

}
}

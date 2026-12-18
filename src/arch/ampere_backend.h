#pragma once

#include "src/arch/backend.h"
#include "src/result.h"
#include "src/rm_client.h"
#include "src/types.h"

#include <class/clc361.h>
#include <nvos.h>

#include <cstdint>
#include <cstddef>
#include <vector>

namespace mini_runtime {
namespace arch {
namespace ampere {

constexpr uint64_t kUsermodeRegionSize = NVC361_NV_USERMODE__SIZE;
constexpr uint32_t kUsermodeMapFlags = NVOS33_FLAGS_ACCESS_WRITE_ONLY;

const Backend& get_backend();

RuntimeError alloc_channel_group(RmClient& client,
                                 RmHandle va_space,
                                 RmHandle* tsg);
RuntimeError alloc_channel(RmClient& client,
                           RmHandle tsg,
                           RmHandle va_space,
                           const DeviceMemory& gpfifo,
                           const DeviceMemory& userd,
                           const DeviceMemory& error_notifier,
                           uint32_t gpfifo_entries,
                           RmHandle* channel);
RuntimeError alloc_compute_engine(RmClient& client,
                                  RmHandle channel,
                                  RmHandle* engine);
RuntimeError alloc_copy_engine(RmClient& client,
                               RmHandle channel,
                               RmHandle* engine);
RuntimeError get_class_engine_id(RmClient& client,
                                 RmHandle channel,
                                 RmHandle engine,
                                 uint32_t* class_engine_id);
RuntimeError alloc_usermode(RmClient& client, RmHandle* usermode);
RuntimeError get_work_submit_token(RmClient& client,
                                   RmHandle channel,
                                   uint32_t* token);

uint32_t read_gp_get(const void* control);
uint32_t read_gp_put(const void* control);
void write_gp_put(void* control, uint32_t value);
void ring_doorbell(void* usermode_region, uint32_t doorbell_token);

RuntimeError append_semaphore_release(WordBuffer& words,
                                      GpuVa semaphore_gpu_va,
                                      uint32_t payload_lo,
                                      bool timestamp_enabled);
RuntimeError append_inline_copy(WordBuffer& words,
                                uint32_t compute_class_engine_id,
                                GpuVa destination_gpu_va,
                                const void* source,
                                size_t size);
RuntimeError append_copy_engine_copy(WordBuffer& words,
                                     uint32_t copy_class_engine_id,
                                     GpuVa source_gpu_va,
                                     GpuVa destination_gpu_va,
                                     uint32_t size,
                                     bool flush_system_memory);
RuntimeError append_copy_engine_semaphore_release(WordBuffer& words,
                                                  GpuVa semaphore_gpu_va,
                                                  uint32_t payload);

constexpr size_t kMaxInlineCopyBytes = 2047U * sizeof(uint32_t);

}
}
}

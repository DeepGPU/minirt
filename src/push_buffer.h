#pragma once

#include "src/arch/backend.h"
#include "src/result.h"
#include "src/types.h"

#include <cstddef>
#include <cstdint>

namespace mini_runtime {

enum class SemaphoreTimestamp {
    Disable,
    Enable,
};

struct TimestampedSemaphoreHostLayout {
    uint32_t payload_lo;
    uint32_t payload_hi;
    uint32_t timestamp_lo;
    uint32_t timestamp_hi;
};

static_assert(sizeof(TimestampedSemaphoreHostLayout) == 16,
              "timestamped semaphore release writes four 32-bit words");

class PushBuffer {
public:
    explicit PushBuffer(const arch::Backend& backend);

    RuntimeError semaphore_release(GpuVa semaphore_gpu_va,
                                   uint32_t payload_lo,
                                   SemaphoreTimestamp timestamp);
    RuntimeError inline_copy(uint32_t compute_class_engine_id,
                             GpuVa destination_gpu_va,
                             const void* source,
                             size_t size);
    RuntimeError copy_engine_copy(uint32_t copy_class_engine_id,
                                  GpuVa source_gpu_va,
                                  GpuVa destination_gpu_va,
                                  uint32_t size,
                                  bool flush_system_memory);
    RuntimeError copy_engine_semaphore_release(GpuVa semaphore_gpu_va,
                                               uint32_t payload);

    RuntimeError compute_launch(uint32_t compute_class_engine_id,
                                const arch::ComputeLaunchConfig& config);

    void clear();
    const uint32_t* data() const;
    size_t word_count() const;
    size_t byte_size() const;
    bool uses_backend(const arch::Backend& backend) const;

private:
    RuntimeError checked(RuntimeError error) const;

    const arch::Backend* backend_;
    arch::WordBuffer words_;
};

}

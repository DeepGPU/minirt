#include "src/push_buffer.h"

namespace mini_runtime {

PushBuffer::PushBuffer(const arch::Backend& backend) : backend_(&backend) {}

RuntimeError PushBuffer::checked(RuntimeError error) const {
    if (succeeded(error) && words_.overflowed()) {
        return RuntimeError::InvalidArgument;
    }
    return error;
}

RuntimeError PushBuffer::semaphore_release(GpuVa semaphore_gpu_va,
                                           uint32_t payload_lo,
                                           SemaphoreTimestamp timestamp) {
    return checked(backend_->append_semaphore_release(words_,
                                              semaphore_gpu_va,
                                              payload_lo,
                                              timestamp == SemaphoreTimestamp::Enable));
}

RuntimeError PushBuffer::inline_copy(uint32_t compute_class_engine_id,
                                     GpuVa destination_gpu_va,
                                     const void* source,
                                     size_t size) {
    return checked(backend_->append_inline_copy(words_,
                                        compute_class_engine_id,
                                        destination_gpu_va,
                                        source,
                                        size));
}

RuntimeError PushBuffer::copy_engine_copy(uint32_t copy_class_engine_id,
                                          GpuVa source_gpu_va,
                                          GpuVa destination_gpu_va,
                                          uint32_t size,
                                          bool flush_system_memory) {
    return checked(backend_->append_copy_engine_copy(words_,
                                             copy_class_engine_id,
                                             source_gpu_va,
                                             destination_gpu_va,
                                             size,
                                             flush_system_memory));
}

RuntimeError PushBuffer::copy_engine_semaphore_release(GpuVa semaphore_gpu_va,
                                                       uint32_t payload) {
    return checked(backend_->append_copy_engine_semaphore_release(words_,
                                                          semaphore_gpu_va,
                                                          payload));
}

void PushBuffer::clear() {
    words_.clear();
}

RuntimeError PushBuffer::compute_launch(uint32_t compute_class_engine_id,
                                        const arch::ComputeLaunchConfig& config) {
    return checked(backend_->append_compute_launch(words_, compute_class_engine_id, config));
}

const uint32_t* PushBuffer::data() const {
    return words_.data();
}

size_t PushBuffer::word_count() const {
    return words_.size();
}

size_t PushBuffer::byte_size() const {
    return words_.size() * sizeof(uint32_t);
}

bool PushBuffer::uses_backend(const arch::Backend& backend) const {
    return backend_ == &backend;
}

}

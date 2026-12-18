#include "src/channel.h"

#include <nvtypes.h>
#include <nvos.h>
#include <nv_escape.h>

#include <ctrl/ctrla06c.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace mini_runtime {

namespace {

constexpr uint64_t kPageSize = 0x1000;

uint64_t align_up(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

RuntimeError from_status(uint32_t status) {
    if (status == NV_OK) {
        return RuntimeError::Ok;
    }
    if (status == NV_ERR_OPERATING_SYSTEM) {
        return RuntimeError::OsError;
    }
    return RuntimeError::RmError;
}

void ignore_error(RuntimeError error) {
    (void)error;
}

RuntimeError map_object_cpu(RmClient& client,
                            RmHandle memory,
                            uint64_t size,
                            uint32_t flags,
                            void** cpu_va) {
    if (cpu_va == nullptr) {
        return RuntimeError::InvalidArgument;
    }
    char devpath[64] = {};
    std::snprintf(devpath, sizeof(devpath), "/proc/self/fd/%d", client.device_fd());
    int map_fd = ::open(devpath, O_RDWR);
    if (map_fd < 0) {
        map_fd = ::open("/dev/nvidia0", O_RDWR);
    }
    if (map_fd < 0) {
        return RuntimeError::OsError;
    }

    struct MmapParams {
        NVOS33_PARAMETERS params;
        int fd;
    } mmap_params = {};
    mmap_params.params.hClient = client.client_handle();
    mmap_params.params.hDevice = client.subdevice_handle();
    mmap_params.params.hMemory = memory;
    mmap_params.params.offset = 0;
    mmap_params.params.length = size;
    mmap_params.params.flags = flags;
    mmap_params.fd = map_fd;

    RuntimeError error = client.ioctl_control(NV_ESC_RM_MAP_MEMORY,
                                              &mmap_params,
                                              sizeof(mmap_params));
    if (!succeeded(error)) {
        ::close(map_fd);
        return error;
    }
    if (mmap_params.params.status != NV_OK) {
        ::close(map_fd);
        return from_status(mmap_params.params.status);
    }

    void* mapped = ::mmap(nullptr,
                          align_up(size, kPageSize),
                          PROT_READ | PROT_WRITE,
                          MAP_SHARED,
                          map_fd,
                          0);
    ::close(map_fd);
    if (mapped == MAP_FAILED) {
        return RuntimeError::OsError;
    }

    NVOS56_PARAMETERS update = {};
    update.hClient = client.client_handle();
    update.hDevice = client.subdevice_handle();
    update.hMemory = memory;
    update.pOldCpuAddress = mmap_params.params.pLinearAddress;
    update.pNewCpuAddress = reinterpret_cast<NvP64>(mapped);
    ignore_error(client.ioctl_control(NV_ESC_RM_UPDATE_DEVICE_MAPPING_INFO,
                                      &update,
                                      sizeof(update)));
    *cpu_va = mapped;
    return RuntimeError::Ok;
}

void unmap_object_cpu(RmClient& client, RmHandle memory, void* cpu_va, uint64_t size) {
    if (memory == 0 || cpu_va == nullptr) {
        return;
    }
    ::munmap(cpu_va, align_up(size, kPageSize));
    NVOS34_PARAMETERS params = {};
    params.hClient = client.client_handle();
    params.hDevice = client.subdevice_handle();
    params.hMemory = memory;
    params.pLinearAddress = reinterpret_cast<NvP64>(cpu_va);
    ignore_error(client.ioctl_control(NV_ESC_RM_UNMAP_MEMORY, &params, sizeof(params)));
}

}

Channel::Channel() = default;

Channel::~Channel() {
    cleanup();
}

Channel::Channel(Channel&& other) noexcept {
    *this = std::move(other);
}

Channel& Channel::operator=(Channel&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    cleanup();
    client_ = other.client_;
    backend_ = other.backend_;
    tsg_ = other.tsg_;
    channel_ = other.channel_;
    compute_engine_ = other.compute_engine_;
    copy_engine_ = other.copy_engine_;
    compute_class_engine_id_ = other.compute_class_engine_id_;
    copy_class_engine_id_ = other.copy_class_engine_id_;
    usermode_ = other.usermode_;
    usermode_region_ = other.usermode_region_;
    control_ = other.control_;
    gpfifo_ = other.gpfifo_;
    software_gp_get_ = other.software_gp_get_;
    gpfifo_entries_ = other.gpfifo_entries_;
    doorbell_token_ = other.doorbell_token_;
    next_gpput_ = other.next_gpput_;
    scheduled_ = other.scheduled_;

    other.client_ = nullptr;
    other.backend_ = nullptr;
    other.tsg_ = 0;
    other.channel_ = 0;
    other.compute_engine_ = 0;
    other.copy_engine_ = 0;
    other.compute_class_engine_id_ = 0;
    other.copy_class_engine_id_ = 0;
    other.usermode_ = 0;
    other.usermode_region_ = nullptr;
    other.control_ = nullptr;
    other.gpfifo_ = {};
    other.software_gp_get_ = {};
    other.gpfifo_entries_ = 0;
    other.doorbell_token_ = 0;
    other.next_gpput_ = 0;
    other.scheduled_ = false;
    return *this;
}

RuntimeError Channel::create(RmClient& client,
                             const arch::Backend& backend,
                             RmHandle va_space,
                             const DeviceMemory& gpfifo,
                             const DeviceMemory& userd,
                             const DeviceMemory& error_notifier,
                             const PinnedHostMemory& software_gp_get,
                             uint32_t gpfifo_entries,
                             Channel* channel_output) {
    if (va_space == 0 || gpfifo.handle == 0 || gpfifo.gpu_va == 0 ||
        userd.handle == 0 || userd.cpu_va == nullptr || error_notifier.handle == 0 ||
        gpfifo_entries == 0 || channel_output == nullptr) {
        return RuntimeError::InvalidArgument;
    }
    if (backend.uses_software_gp_get() &&
        (software_gp_get.cpu_va == nullptr || software_gp_get.gpu_va == 0 ||
         software_gp_get.size < sizeof(uint32_t))) {
        return RuntimeError::InvalidArgument;
    }

    Channel result;
    result.client_ = &client;
    result.backend_ = &backend;
    result.gpfifo_ = gpfifo;
    result.software_gp_get_ = software_gp_get;
    result.gpfifo_entries_ = gpfifo_entries;
    result.control_ = userd.cpu_va;

    RuntimeError error = backend.alloc_channel_group(client,
                                                      va_space,
                                                      &result.tsg_);
    if (!succeeded(error)) {
        return error;
    }

    error = backend.alloc_channel(client,
                                  result.tsg_,
                                  va_space,
                                  gpfifo,
                                  userd,
                                  error_notifier,
                                  gpfifo_entries,
                                  &result.channel_);
    if (!succeeded(error)) {
        return error;
    }

    if (backend.supports(arch::BackendCapability::Compute)) {
        error = backend.alloc_compute_engine(client,
                                             result.channel_,
                                             &result.compute_engine_);
        if (!succeeded(error)) {
            return error;
        }

        error = backend.get_class_engine_id(client,
                                            result.channel_,
                                            result.compute_engine_,
                                            &result.compute_class_engine_id_);
        if (!succeeded(error)) {
            return error;
        }
    }

    if (backend.supports(arch::BackendCapability::Copy)) {
        error = backend.alloc_copy_engine(client,
                                          result.channel_,
                                          &result.copy_engine_);
        if (!succeeded(error)) {
            return error;
        }

        error = backend.get_class_engine_id(client,
                                            result.channel_,
                                            result.copy_engine_,
                                            &result.copy_class_engine_id_);
        if (!succeeded(error)) {
            return error;
        }
    }

    error = backend.get_work_submit_token(client,
                                          result.channel_,
                                          &result.doorbell_token_);
    if (!succeeded(error)) {
        return error;
    }

    error = backend.alloc_usermode(client, &result.usermode_);
    if (!succeeded(error)) {
        return error;
    }

    error = map_object_cpu(client,
                           result.usermode_,
                           backend.usermode_region_size(),
                           backend.usermode_map_flags(),
                           &result.usermode_region_);
    if (!succeeded(error)) {
        return error;
    }

    error = result.schedule(true);
    if (!succeeded(error)) {
        return error;
    }

    result.next_gpput_ = backend.read_gp_put(result.control_) % gpfifo_entries;
    if (backend.uses_software_gp_get()) {
        __atomic_store_n(static_cast<uint32_t*>(result.software_gp_get_.cpu_va),
                         result.next_gpput_,
                         __ATOMIC_RELEASE);
    }

    *channel_output = std::move(result);
    return RuntimeError::Ok;
}

RuntimeError Channel::schedule(bool enable) {
    if (client_ == nullptr || tsg_ == 0) {
        return RuntimeError::NotInitialized;
    }
    NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS params = {};
    params.bEnable = enable ? NV_TRUE : NV_FALSE;
    RuntimeError error = client_->control(tsg_,
                                          NVA06C_CTRL_CMD_GPFIFO_SCHEDULE,
                                          &params,
                                          sizeof(params));
    if (!succeeded(error)) {
        return error;
    }
    scheduled_ = enable;
    return RuntimeError::Ok;
}

RuntimeError Channel::submit(const DeviceMemory& push_buffer, const PushBuffer& push) {
    if (client_ == nullptr || backend_ == nullptr || control_ == nullptr ||
        usermode_region_ == nullptr ||
        push_buffer.cpu_va == nullptr || push_buffer.gpu_va == 0 ||
        gpfifo_.cpu_va == nullptr || gpfifo_entries_ < 2 ||
        push.word_count() == 0 || push.word_count() > 0xfffffU ||
        push.byte_size() > push_buffer.size || !push.uses_backend(*backend_)) {
        return RuntimeError::InvalidArgument;
    }

    std::lock_guard<std::mutex> lock(mutex_);

    const uint32_t put = next_gpput_;
    const uint32_t next_put = (put + 1) % gpfifo_entries_;
    if (next_put == backend_->read_gp_get(control_, software_gp_get_.cpu_va)) {
        return RuntimeError::Timeout;
    }

    arch::WordBuffer trailer;
    if (backend_->uses_software_gp_get()) {
        const RuntimeError error = backend_->append_semaphore_release(
            trailer,
            software_gp_get_.gpu_va,
            next_put,
            false);
        if (!succeeded(error)) {
            return error;
        }
    }
    const size_t submitted_words = push.word_count() + trailer.size();
    const size_t submitted_bytes = submitted_words * sizeof(uint32_t);
    if (submitted_words > 0xfffffU || submitted_bytes > push_buffer.size) {
        return RuntimeError::InvalidArgument;
    }
    auto* segment = static_cast<uint8_t*>(push_buffer.cpu_va);
    std::memcpy(segment, push.data(), push.byte_size());
    std::memcpy(segment + push.byte_size(), trailer.data(), trailer.size() * sizeof(uint32_t));

    auto* entry = reinterpret_cast<uint32_t*>(gpfifo_.cpu_va) + put * 2;
    const uint32_t lo = static_cast<uint32_t>(push_buffer.gpu_va);
    const uint32_t hi = static_cast<uint32_t>(push_buffer.gpu_va >> 32);
    const uint32_t push_words = static_cast<uint32_t>(submitted_words);

    entry[0] = lo & ~3u;
    entry[1] = (hi & 0xffu) |
               (1u << 9) |
               ((push_words & 0xfffffu) << 10) |
               (0u << 31);

    __builtin___clear_cache(reinterpret_cast<char*>(push_buffer.cpu_va),
                            reinterpret_cast<char*>(push_buffer.cpu_va) + submitted_bytes);
    __builtin___clear_cache(reinterpret_cast<char*>(entry),
                            reinterpret_cast<char*>(entry) + 8);

    std::atomic_thread_fence(std::memory_order_release);
    backend_->write_gp_put(control_, next_put);
    std::atomic_thread_fence(std::memory_order_release);

    backend_->ring_doorbell(usermode_region_, doorbell_token_);
    std::atomic_thread_fence(std::memory_order_release);
    next_gpput_ = next_put;
    return RuntimeError::Ok;
}

uint32_t Channel::gp_get() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return backend_ == nullptr
        ? 0
        : backend_->read_gp_get(control_, software_gp_get_.cpu_va);
}

uint32_t Channel::gp_put() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return backend_ == nullptr ? 0 : backend_->read_gp_put(control_);
}

uint32_t Channel::compute_class_engine_id() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return compute_class_engine_id_;
}

uint32_t Channel::copy_class_engine_id() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return copy_class_engine_id_;
}

void Channel::cleanup() {
    if (client_ == nullptr || backend_ == nullptr) {
        return;
    }
    if (scheduled_) {
        ignore_error(schedule(false));
        scheduled_ = false;
    }
    if (usermode_region_ != nullptr && usermode_ != 0) {
        unmap_object_cpu(*client_,
                         usermode_,
                         usermode_region_,
                         backend_->usermode_region_size());
        usermode_region_ = nullptr;
    }
    if (usermode_ != 0) {
        ignore_error(client_->free_object(client_->subdevice_handle(), usermode_));
        usermode_ = 0;
    }
    if (copy_engine_ != 0) {
        ignore_error(client_->free_object(channel_, copy_engine_));
        copy_engine_ = 0;
    }
    if (compute_engine_ != 0) {
        ignore_error(client_->free_object(channel_, compute_engine_));
        compute_engine_ = 0;
    }
    if (channel_ != 0) {
        ignore_error(client_->free_object(tsg_, channel_));
        channel_ = 0;
    }
    if (tsg_ != 0) {
        ignore_error(client_->free_object(client_->device_handle(), tsg_));
        tsg_ = 0;
    }
    client_ = nullptr;
    backend_ = nullptr;
    control_ = nullptr;
    gpfifo_ = {};
    software_gp_get_ = {};
    gpfifo_entries_ = 0;
    doorbell_token_ = 0;
    next_gpput_ = 0;
    compute_class_engine_id_ = 0;
    copy_class_engine_id_ = 0;
}

}

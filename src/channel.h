#pragma once

#include "src/arch/backend.h"
#include "src/push_buffer.h"
#include "src/result.h"
#include "src/rm_client.h"
#include "src/types.h"

#include <cstdint>
#include <mutex>

namespace mini_runtime {

class Channel {
public:
    static RuntimeError create(RmClient& client,
                               const arch::Backend& backend,
                               RmHandle va_space,
                               const DeviceMemory& gpfifo,
                               const DeviceMemory& userd,
                               const DeviceMemory& error_notifier,
                               const PinnedHostMemory& software_gp_get,
                               uint32_t gpfifo_entries,
                               Channel* channel);

    Channel();
    ~Channel();

    Channel(const Channel&) = delete;
    Channel& operator=(const Channel&) = delete;
    Channel(Channel&& other) noexcept;
    Channel& operator=(Channel&& other) noexcept;

    RuntimeError schedule(bool enable);
    RuntimeError submit(const DeviceMemory& push_buffer, const PushBuffer& push);

    uint32_t gp_get() const;
    uint32_t gp_put() const;
    uint32_t compute_class_engine_id() const;
    uint32_t copy_class_engine_id() const;

private:
    void cleanup();

    RmClient* client_ = nullptr;
    const arch::Backend* backend_ = nullptr;
    RmHandle tsg_ = 0;
    RmHandle channel_ = 0;
    RmHandle compute_engine_ = 0;
    RmHandle copy_engine_ = 0;
    uint32_t compute_class_engine_id_ = 0;
    uint32_t copy_class_engine_id_ = 0;
    RmHandle usermode_ = 0;
    void* usermode_region_ = nullptr;
    void* control_ = nullptr;
    DeviceMemory gpfifo_ = {};
    PinnedHostMemory software_gp_get_ = {};
    uint32_t gpfifo_entries_ = 0;
    uint32_t doorbell_token_ = 0;
    uint32_t next_gpput_ = 0;
    bool scheduled_ = false;
    mutable std::mutex mutex_;
};

}

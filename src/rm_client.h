#pragma once

#include "src/result.h"
#include "src/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace mini_runtime {

class RmClient {
public:
    static RuntimeError open(RmClient* client);

    RmClient();
    ~RmClient();

    RmClient(const RmClient&) = delete;
    RmClient& operator=(const RmClient&) = delete;
    RmClient(RmClient&& other) noexcept;
    RmClient& operator=(RmClient&& other) noexcept;

    int control_fd() const;
    int device_fd() const;
    RmHandle client_handle() const;
    RmHandle device_handle() const;
    RmHandle subdevice_handle() const;

    RuntimeError get_supported_classes(std::vector<uint32_t>* classes);

    RuntimeError ioctl_control(int command, void* params, size_t size);
    RuntimeError ioctl_device(int command, void* params, size_t size);

    RuntimeError alloc_object(RmHandle parent,
                              uint32_t object_class,
                              void* params,
                              RmHandle* object);
    RuntimeError alloc_object_with_handle(RmHandle parent,
                                          RmHandle requested_object,
                                          uint32_t object_class,
                                          void* params,
                                          RmHandle* object);
    RuntimeError create_va_space(RmHandle* va_space);
    RuntimeError register_host_memory(void* cpu_va,
                                      uint64_t size,
                                      RmHandle* memory);
    RuntimeError control(RmHandle object,
                         uint32_t command,
                         void* params,
                         uint32_t params_size);
    RuntimeError free_object(RmHandle parent, RmHandle object);

private:
    struct Impl;
    explicit RmClient(std::unique_ptr<Impl> impl);

    std::unique_ptr<Impl> impl_;
};

}

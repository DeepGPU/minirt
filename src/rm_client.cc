#include "src/rm_client.h"

#include <nvtypes.h>
#include <nvos.h>
#include <nv_escape.h>

#include <class/cl0000.h>
#include <class/cl0071.h>
#include <class/cl0080.h>
#include <class/cl2080.h>
#include <class/cl90f1.h>

#include <ctrl/ctrl0000/ctrl0000gpu.h>
#include <ctrl/ctrl0080/ctrl0080gpu.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <sys/ioctl.h>
#include <unistd.h>

namespace mini_runtime {

namespace {

constexpr const char* kControlDevicePath = "/dev/nvidiactl";
constexpr const char* kDevicePathFormat = "/dev/nvidia%d";
constexpr int kIoctlBase = 200;
constexpr int kCardInfoCommand = kIoctlBase + 0;
constexpr int kRegisterFdCommand = kIoctlBase + 1;
constexpr char kIoctlMagic = 'F';

struct CardInfo {
    uint32_t valid;
    struct {
        uint32_t domain;
        uint8_t bus;
        uint8_t slot;
        uint8_t function;
        uint16_t vendor_id;
        uint16_t device_id;
    } pci_info;
    uint32_t gpu_id;
    uint16_t interrupt_line;
    uint64_t reg_address NV_ALIGN_BYTES(8);
    uint64_t reg_size NV_ALIGN_BYTES(8);
    uint64_t fb_address NV_ALIGN_BYTES(8);
    uint64_t fb_size NV_ALIGN_BYTES(8);
    uint32_t minor_number;
    uint8_t dev_name[10];
};

std::atomic<uint32_t> g_next_handle{0x10000};

uint32_t allocate_handle() {
    return g_next_handle.fetch_add(1, std::memory_order_relaxed);
}

NV_STATUS raw_ioctl(int fd, int command, void* params, size_t size) {
    unsigned long request = _IOWR(kIoctlMagic, command, char[size]);
    if (::ioctl(fd, request, params) < 0) {
        return NV_ERR_OPERATING_SYSTEM;
    }
    return NV_OK;
}

RuntimeError from_status(NV_STATUS status) {
    if (status == NV_OK) {
        return RuntimeError::Ok;
    }
    if (status == NV_ERR_OPERATING_SYSTEM) {
        return RuntimeError::OsError;
    }
    return RuntimeError::RmError;
}

NV_STATUS raw_control(int fd,
                      uint32_t client,
                      uint32_t object,
                      uint32_t command,
                      void* params,
                      uint32_t params_size) {
    NVOS54_PARAMETERS control = {};
    control.hClient = client;
    control.hObject = object;
    control.cmd = command;
    control.params = reinterpret_cast<NvP64>(params);
    control.paramsSize = params_size;

    NV_STATUS ioctl_status = raw_ioctl(fd, NV_ESC_RM_CONTROL, &control, sizeof(control));
    if (ioctl_status != NV_OK) {
        return ioctl_status;
    }
    return control.status;
}

NV_STATUS raw_free(int fd, uint32_t client, uint32_t parent, uint32_t object) {
    NVOS00_PARAMETERS params = {};
    params.hRoot = client;
    params.hObjectParent = parent;
    params.hObjectOld = object;
    NV_STATUS ioctl_status = raw_ioctl(fd, NV_ESC_RM_FREE, &params, sizeof(params));
    if (ioctl_status != NV_OK) {
        return ioctl_status;
    }
    return params.status;
}

}

struct RmClient::Impl {
    int control_fd = -1;
    int device_fd = -1;
    uint32_t client = 0;
    uint32_t device = 0;
    uint32_t subdevice = 0;
    std::mutex mutex;
};

RmClient::RmClient() = default;

RmClient::RmClient(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

RmClient::~RmClient() {
    if (!impl_) {
        return;
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->subdevice != 0) {
        raw_free(impl_->control_fd, impl_->client, impl_->device, impl_->subdevice);
        impl_->subdevice = 0;
    }
    if (impl_->device != 0) {
        raw_free(impl_->control_fd, impl_->client, impl_->client, impl_->device);
        impl_->device = 0;
    }
    if (impl_->client != 0) {
        raw_free(impl_->control_fd, impl_->client, impl_->client, impl_->client);
        impl_->client = 0;
    }
    if (impl_->device_fd >= 0) {
        ::close(impl_->device_fd);
        impl_->device_fd = -1;
    }
    if (impl_->control_fd >= 0) {
        ::close(impl_->control_fd);
        impl_->control_fd = -1;
    }
}

RmClient::RmClient(RmClient&& other) noexcept = default;

RmClient& RmClient::operator=(RmClient&& other) noexcept = default;

RuntimeError RmClient::open(RmClient* client) {
    if (client == nullptr) {
        return RuntimeError::InvalidArgument;
    }
    auto impl = std::unique_ptr<Impl>(new Impl());

    impl->control_fd = ::open(kControlDevicePath, O_RDWR);
    if (impl->control_fd < 0) {
        return RuntimeError::OsError;
    }

    CardInfo cards[32] = {};
    NV_STATUS status = raw_ioctl(impl->control_fd, kCardInfoCommand, cards, sizeof(cards));
    if (status != NV_OK) {
        return RuntimeError::OsError;
    }

    int minor = -1;
    uint32_t selected_gpu_id = NV0000_CTRL_GPU_INVALID_ID;
    for (const auto& card : cards) {
        if (card.valid) {
            minor = static_cast<int>(card.minor_number);
            selected_gpu_id = card.gpu_id;
            break;
        }
    }
    if (minor < 0 || selected_gpu_id == NV0000_CTRL_GPU_INVALID_ID) {
        return RuntimeError::NoGpu;
    }

    char path[64] = {};
    std::snprintf(path, sizeof(path), kDevicePathFormat, minor);
    impl->device_fd = ::open(path, O_RDWR);
    if (impl->device_fd < 0) {
        return RuntimeError::OsError;
    }

    struct RegisterFdParams {
        int control_fd;
    } reg = {impl->control_fd};
    unsigned long reg_request = _IOWR(kIoctlMagic, kRegisterFdCommand, RegisterFdParams);
    if (::ioctl(impl->device_fd, reg_request, &reg) < 0) {
        return RuntimeError::OsError;
    }

    NVOS21_PARAMETERS root_params = {};
    root_params.hRoot = NV01_NULL_OBJECT;
    root_params.hObjectParent = NV01_NULL_OBJECT;
    root_params.hObjectNew = NV01_NULL_OBJECT;
    root_params.hClass = NV01_ROOT;
    status = raw_ioctl(impl->control_fd, NV_ESC_RM_ALLOC, &root_params, sizeof(root_params));
    if (status != NV_OK || root_params.status != NV_OK) {
        return RuntimeError::RmError;
    }
    impl->client = root_params.hObjectNew;

    uint32_t device_instance = 0;
    uint32_t subdevice_instance = 0;
    {
        NV0000_CTRL_GPU_GET_PROBED_IDS_PARAMS probed = {};
        status = raw_control(impl->control_fd,
                             impl->client,
                             impl->client,
                             NV0000_CTRL_CMD_GPU_GET_PROBED_IDS,
                             &probed,
                             sizeof(probed));
        if (status != NV_OK) {
            return RuntimeError::RmError;
        }

        bool found = false;
        for (uint32_t gpu_id : probed.gpuIds) {
            if (gpu_id == selected_gpu_id) {
                found = true;
                break;
            }
        }
        if (!found) {
            return RuntimeError::NoGpu;
        }

        NV0000_CTRL_GPU_GET_ID_INFO_PARAMS id_info = {};
        id_info.gpuId = selected_gpu_id;
        status = raw_control(impl->control_fd,
                             impl->client,
                             impl->client,
                             NV0000_CTRL_CMD_GPU_GET_ID_INFO,
                             &id_info,
                             sizeof(id_info));
        if (status != NV_OK) {
            return RuntimeError::RmError;
        }
        device_instance = id_info.deviceInstance;
        subdevice_instance = id_info.subDeviceInstance;
    }

    impl->device = allocate_handle();
    NV0080_ALLOC_PARAMETERS device_params = {};
    device_params.deviceId = device_instance;
    device_params.hClientShare = impl->client;
    NVOS64_PARAMETERS alloc_device = {};
    alloc_device.hRoot = impl->client;
    alloc_device.hObjectParent = impl->client;
    alloc_device.hObjectNew = impl->device;
    alloc_device.hClass = NV01_DEVICE_0;
    alloc_device.pAllocParms = reinterpret_cast<NvP64>(&device_params);
    status = raw_ioctl(impl->control_fd, NV_ESC_RM_ALLOC, &alloc_device, sizeof(alloc_device));
    if (status != NV_OK || alloc_device.status != NV_OK) {
        return RuntimeError::RmError;
    }

    impl->subdevice = allocate_handle();
    NV2080_ALLOC_PARAMETERS subdevice_params = {};
    subdevice_params.subDeviceId = subdevice_instance;
    NVOS64_PARAMETERS alloc_subdevice = {};
    alloc_subdevice.hRoot = impl->client;
    alloc_subdevice.hObjectParent = impl->device;
    alloc_subdevice.hObjectNew = impl->subdevice;
    alloc_subdevice.hClass = NV20_SUBDEVICE_0;
    alloc_subdevice.pAllocParms = reinterpret_cast<NvP64>(&subdevice_params);
    status = raw_ioctl(impl->control_fd, NV_ESC_RM_ALLOC, &alloc_subdevice, sizeof(alloc_subdevice));
    if (status != NV_OK || alloc_subdevice.status != NV_OK) {
        return RuntimeError::RmError;
    }

    *client = RmClient(std::move(impl));
    return RuntimeError::Ok;
}

int RmClient::control_fd() const {
    return impl_ ? impl_->control_fd : -1;
}

int RmClient::device_fd() const {
    return impl_ ? impl_->device_fd : -1;
}

RmHandle RmClient::client_handle() const {
    return impl_ ? impl_->client : 0;
}

RmHandle RmClient::device_handle() const {
    return impl_ ? impl_->device : 0;
}

RmHandle RmClient::subdevice_handle() const {
    return impl_ ? impl_->subdevice : 0;
}

RuntimeError RmClient::get_supported_classes(std::vector<uint32_t>* classes) {
    if (!impl_) {
        return RuntimeError::NotInitialized;
    }
    if (classes == nullptr) {
        return RuntimeError::InvalidArgument;
    }

    NV0080_CTRL_GPU_GET_CLASSLIST_V2_PARAMS params = {};
    RuntimeError error = control(impl_->device,
                                 NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2,
                                 &params,
                                 sizeof(params));
    if (!succeeded(error)) {
        return error;
    }
    if (params.numClasses > NV0080_CTRL_GPU_CLASSLIST_MAX_SIZE) {
        return RuntimeError::RmError;
    }
    classes->assign(params.classList, params.classList + params.numClasses);
    return RuntimeError::Ok;
}

RuntimeError RmClient::ioctl_control(int command, void* params, size_t size) {
    if (!impl_) {
        return RuntimeError::NotInitialized;
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return from_status(raw_ioctl(impl_->control_fd, command, params, size));
}

RuntimeError RmClient::ioctl_device(int command, void* params, size_t size) {
    if (!impl_) {
        return RuntimeError::NotInitialized;
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return from_status(raw_ioctl(impl_->device_fd, command, params, size));
}

RuntimeError RmClient::alloc_object(RmHandle parent,
                                    uint32_t object_class,
                                    void* params,
                                    RmHandle* object) {
    return alloc_object_with_handle(parent,
                                    allocate_handle(),
                                    object_class,
                                    params,
                                    object);
}

RuntimeError RmClient::alloc_object_with_handle(RmHandle parent,
                                                RmHandle requested_object,
                                                uint32_t object_class,
                                                void* params,
                                                RmHandle* object) {
    if (!impl_) {
        return RuntimeError::NotInitialized;
    }
    if (object == nullptr) {
        return RuntimeError::InvalidArgument;
    }

    NVOS64_PARAMETERS alloc = {};
    alloc.hRoot = impl_->client;
    alloc.hObjectParent = parent;
    alloc.hObjectNew = requested_object;
    alloc.hClass = object_class;
    alloc.pAllocParms = reinterpret_cast<NvP64>(params);
    alloc.pRightsRequested = 0;

    std::lock_guard<std::mutex> lock(impl_->mutex);
    NV_STATUS status = raw_ioctl(impl_->control_fd, NV_ESC_RM_ALLOC, &alloc, sizeof(alloc));
    if (status != NV_OK) {
        return from_status(status);
    }
    if (alloc.status != NV_OK) {
        return RuntimeError::RmError;
    }
    *object = requested_object;
    return RuntimeError::Ok;
}

RuntimeError RmClient::create_va_space(RmHandle* va_space) {
    if (!impl_) {
        return RuntimeError::NotInitialized;
    }
    if (va_space == nullptr) {
        return RuntimeError::InvalidArgument;
    }
    NV_VASPACE_ALLOCATION_PARAMETERS params = {};
    params.index = 0;
    params.flags = 0;
    return alloc_object(impl_->device, FERMI_VASPACE_A, &params, va_space);
}

RuntimeError RmClient::register_host_memory(void* cpu_va,
                                            uint64_t size,
                                            RmHandle* memory) {
    if (!impl_) {
        return RuntimeError::NotInitialized;
    }
    if (cpu_va == nullptr || size == 0 || memory == nullptr) {
        return RuntimeError::InvalidArgument;
    }

    struct AllocMemoryParams {
        NVOS02_PARAMETERS params;
        int fd;
    } alloc = {};
    const RmHandle requested_handle = allocate_handle();
    alloc.params.hRoot = impl_->client;
    alloc.params.hObjectParent = impl_->device;
    alloc.params.hObjectNew = requested_handle;
    alloc.params.hClass = NV01_MEMORY_SYSTEM_OS_DESCRIPTOR;
    alloc.params.flags =
        (NVOS02_FLAGS_LOCATION_PCI << 8) |
        (NVOS02_FLAGS_PHYSICALITY_NONCONTIGUOUS << 4) |
        (NVOS02_FLAGS_COHERENCY_CACHED << 12) |
        (NVOS02_FLAGS_MAPPING_NO_MAP << 30);
    alloc.params.pMemory = reinterpret_cast<NvP64>(cpu_va);
    alloc.params.limit = size - 1;
    alloc.fd = impl_->device_fd;

    std::lock_guard<std::mutex> lock(impl_->mutex);
    const NV_STATUS status = raw_ioctl(impl_->device_fd,
                                       NV_ESC_RM_ALLOC_MEMORY,
                                       &alloc,
                                       sizeof(alloc));
    if (status != NV_OK) {
        return from_status(status);
    }
    if (alloc.params.status != NV_OK) {
        return RuntimeError::RmError;
    }
    *memory = requested_handle;
    return RuntimeError::Ok;
}

RuntimeError RmClient::control(RmHandle object,
                               uint32_t command,
                               void* params,
                               uint32_t params_size) {
    if (!impl_) {
        return RuntimeError::NotInitialized;
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return from_status(raw_control(impl_->control_fd,
                                   impl_->client,
                                   object,
                                   command,
                                   params,
                                   params_size));
}

RuntimeError RmClient::free_object(RmHandle parent, RmHandle object) {
    if (!impl_) {
        return RuntimeError::NotInitialized;
    }
    if (object == 0) {
        return RuntimeError::Ok;
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return from_status(raw_free(impl_->control_fd, impl_->client, parent, object));
}

}

#include "src/arch/blackwell_backend.h"

#include <nvtypes.h>
#include <nvos.h>

#include <alloc/alloc_channel.h>
#include <class/cla06c.h>
#include <class/cl85b5sw.h>
#include <class/clc361.h>
#include <class/clc8b5.h>
#include <class/clc9b5.h>
#include <class/clc761.h>
#include <class/clc96f.h>
#include <class/clca6f.h>
#include <class/clcab5.h>
#include <class/clcdc0.h>
#include <class/clcec0.h>
#include <class/cl2080_notification.h>
#include <ctrl/ctrl2080/ctrl2080gpu.h>
#include <ctrl/ctrl906f.h>
#include <ctrl/ctrlc36f.h>

#include <nvmisc.h>

#include <algorithm>
#include <cstring>
#include <initializer_list>

namespace mini_runtime {
namespace arch {
namespace blackwell {
namespace {

constexpr uint32_t kSemaphoreExecuteTimestampEnable = 1u << 25;
constexpr uint64_t kUsermodeRegionSize = NVC361_NV_USERMODE__SIZE;
constexpr uint32_t kUsermodeMapFlags = NVOS33_FLAGS_ACCESS_WRITE_ONLY;
constexpr uint32_t kComputeSubchannel = 1;
constexpr uint32_t kCopySubchannel = 4;
constexpr size_t kMaxInlineCopyBytes = 2047U * sizeof(uint32_t);
constexpr uint32_t kInlineLaunchDmaControl = 0x00000041;

uint32_t encode_incr_method(uint32_t subchannel, uint32_t count, uint32_t method) {
    return (0x01u << 29) |
           ((count & 0x1fffu) << 16) |
           ((subchannel & 0x7u) << 13) |
           ((method >> 2) & 0x1fffu);
}

uint32_t encode_noninc_method(uint32_t subchannel,
                              uint32_t count,
                              uint32_t method) {
    return encode_incr_method(subchannel, count, method) | (1u << 30);
}

uint32_t copy_engine_control(bool flush_system_memory) {
    uint32_t control =
        DRF_DEF(C8B5, _LAUNCH_DMA, _DATA_TRANSFER_TYPE, _NON_PIPELINED) |
        DRF_DEF(C8B5, _LAUNCH_DMA, _SRC_MEMORY_LAYOUT, _PITCH) |
        DRF_DEF(C8B5, _LAUNCH_DMA, _DST_MEMORY_LAYOUT, _PITCH) |
        DRF_DEF(C8B5, _LAUNCH_DMA, _MULTI_LINE_ENABLE, _FALSE) |
        DRF_DEF(C8B5, _LAUNCH_DMA, _REMAP_ENABLE, _FALSE) |
        DRF_DEF(C8B5, _LAUNCH_DMA, _SRC_TYPE, _VIRTUAL) |
        DRF_DEF(C8B5, _LAUNCH_DMA, _DST_TYPE, _VIRTUAL) |
        DRF_DEF(C8B5, _LAUNCH_DMA, _COPY_TYPE, _DEFAULT) |
        DRF_DEF(C8B5, _LAUNCH_DMA, _DISABLE_PLC, _TRUE);
    control |= flush_system_memory
        ? DRF_DEF(C8B5, _LAUNCH_DMA, _FLUSH_ENABLE, _TRUE)
        : DRF_DEF(C8B5, _LAUNCH_DMA, _FLUSH_ENABLE, _FALSE);
    return control;
}

Nvca6fControl* control_page(void* control) {
    return reinterpret_cast<Nvca6fControl*>(control);
}

const Nvca6fControl* control_page_const(const void* control) {
    return reinterpret_cast<const Nvca6fControl*>(control);
}

class BlackwellBackend final : public Backend {
public:
    const char* name() const override { return "blackwell"; }

    GpuArchitecture architecture() const override {
        return GpuArchitecture::Blackwell;
    }

    bool supports(BackendCapability capability) const override {
        switch (capability) {
            case BackendCapability::Semaphore:
            case BackendCapability::Compute:
            case BackendCapability::Copy:
                return true;
        }
        return false;
    }

    size_t max_inline_copy_bytes() const override {
        return kMaxInlineCopyBytes;
    }

    uint64_t usermode_region_size() const override {
        return kUsermodeRegionSize;
    }

    uint32_t usermode_map_flags() const override {
        return kUsermodeMapFlags;
    }

    bool uses_software_gp_get() const override { return true; }

    RuntimeError alloc_channel_group(RmClient& client,
                                     RmHandle va_space,
                                     RmHandle* tsg) const override {
        NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS params = {};
        params.engineType = NV2080_ENGINE_TYPE_GRAPHICS;
        params.hVASpace = va_space;
        return client.alloc_object(client.device_handle(),
                                   KEPLER_CHANNEL_GROUP_A,
                                   &params,
                                   tsg);
    }

    RuntimeError alloc_channel(RmClient& client,
                               RmHandle tsg,
                               RmHandle va_space,
                               const DeviceMemory& gpfifo,
                               const DeviceMemory& userd,
                               const DeviceMemory& error_notifier,
                               uint32_t gpfifo_entries,
                               RmHandle* channel) const override {
        NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS params = {};
        params.hObjectError = error_notifier.handle;
        params.hObjectBuffer = gpfifo.handle;
        params.gpFifoOffset = gpfifo.gpu_va;
        params.gpFifoEntries = gpfifo_entries;
        (void)va_space;
        params.hVASpace = 0;
        params.engineType = NV2080_ENGINE_TYPE_GRAPHICS;
        params.hUserdMemory[0] = userd.handle;
        params.userdOffset[0] = 0;

        RuntimeError error = client.alloc_object(tsg,
                                                 BLACKWELL_CHANNEL_GPFIFO_B,
                                                 &params,
                                                 channel);
        if (!succeeded(error)) {
            error = client.alloc_object(tsg,
                                        BLACKWELL_CHANNEL_GPFIFO_A,
                                        &params,
                                        channel);
        }
        return error;
    }

    RuntimeError alloc_compute_engine(RmClient& client,
                                      RmHandle channel,
                                      RmHandle* engine) const override {
        RuntimeError error = client.alloc_object(channel,
                                                 BLACKWELL_COMPUTE_B,
                                                 nullptr,
                                                 engine);
        if (!succeeded(error)) {
            error = client.alloc_object(channel,
                                        BLACKWELL_COMPUTE_A,
                                        nullptr,
                                        engine);
        }
        return error;
    }

    RuntimeError alloc_copy_engine(RmClient& client,
                                   RmHandle channel,
                                   RmHandle* engine) const override {
        NV85B5_ALLOCATION_PARAMETERS params = {};
        params.version = 0;
        params.engineInstance = 0;
        RuntimeError error = client.alloc_object(channel,
                                                 BLACKWELL_DMA_COPY_B,
                                                 &params,
                                                 engine);
        if (!succeeded(error)) {
            error = client.alloc_object(channel,
                                        BLACKWELL_DMA_COPY_A,
                                        &params,
                                        engine);
        }
        return error;
    }

    RuntimeError get_class_engine_id(RmClient& client,
                                     RmHandle channel,
                                     RmHandle engine,
                                     uint32_t* class_engine_id) const override {
        if (engine == 0 || class_engine_id == nullptr) {
            return RuntimeError::InvalidArgument;
        }
        NV906F_CTRL_GET_CLASS_ENGINEID_PARAMS params = {};
        params.hObject = engine;
        RuntimeError error = client.control(channel,
                                            NV906F_CTRL_GET_CLASS_ENGINEID,
                                            &params,
                                            sizeof(params));
        if (!succeeded(error)) {
            return error;
        }
        *class_engine_id = params.classEngineID;
        return params.classEngineID == 0
            ? RuntimeError::RmError
            : RuntimeError::Ok;
    }

    RuntimeError alloc_usermode(RmClient& client,
                                RmHandle* usermode) const override {
        NV_HOPPER_USERMODE_A_PARAMS params = {};
        params.bBar1Mapping = NV_TRUE;
        return client.alloc_object(client.subdevice_handle(),
                                   BLACKWELL_USERMODE_A,
                                   &params,
                                   usermode);
    }

    RuntimeError get_work_submit_token(RmClient& client,
                                       RmHandle channel,
                                       uint32_t* token) const override {
        if (token == nullptr) {
            return RuntimeError::InvalidArgument;
        }
        NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS params = {};
        RuntimeError error = client.control(
            channel,
            NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN,
            &params,
            sizeof(params));
        if (!succeeded(error)) {
            return error;
        }
        *token = params.workSubmitToken;
        return RuntimeError::Ok;
    }

    uint32_t read_gp_get(const void*,
                         const void* software_gp_get) const override {
        if (software_gp_get == nullptr) {
            return 0;
        }
        return __atomic_load_n(static_cast<const uint32_t*>(software_gp_get),
                               __ATOMIC_ACQUIRE);
    }

    uint32_t read_gp_put(const void* control) const override {
        return control_page_const(control)->GPPut;
    }

    void write_gp_put(void* control, uint32_t value) const override {
        control_page(control)->GPPut = value;
    }

    void ring_doorbell(void* usermode_region,
                       uint32_t doorbell_token) const override {
        auto* doorbell = reinterpret_cast<volatile uint32_t*>(
            static_cast<uint8_t*>(usermode_region) + NVC361_NOTIFY_CHANNEL_PENDING);
        *doorbell = doorbell_token;
    }

    RuntimeError append_semaphore_release(WordBuffer& words,
                                          GpuVa semaphore_gpu_va,
                                          uint32_t payload_lo,
                                          bool timestamp_enabled) const override {
        if (semaphore_gpu_va == 0) {
            return RuntimeError::InvalidArgument;
        }

        uint32_t execute = NVCA6F_SEM_EXECUTE_OPERATION_RELEASE;
        if (timestamp_enabled) {
            execute |= kSemaphoreExecuteTimestampEnable;
        }
        words.push_back(encode_incr_method(0, 5, NVCA6F_SEM_ADDR_LO));
        words.push_back(static_cast<uint32_t>(semaphore_gpu_va));
        words.push_back(static_cast<uint32_t>(semaphore_gpu_va >> 32));
        words.push_back(payload_lo);
        words.push_back(0u);
        words.push_back(execute);
        return RuntimeError::Ok;
    }

    RuntimeError append_inline_copy(WordBuffer& words,
                                    uint32_t compute_class_engine_id,
                                    GpuVa destination_gpu_va,
                                    const void* source,
                                    size_t size) const override {
        if (compute_class_engine_id == 0 || destination_gpu_va == 0 ||
            source == nullptr || size == 0 || size > kMaxInlineCopyBytes) {
            return RuntimeError::InvalidArgument;
        }

        const uint32_t data_words = static_cast<uint32_t>((size + 3) / 4);
        words.push_back(encode_incr_method(kComputeSubchannel,
                                           1,
                                           NVCA6F_SET_OBJECT));
        words.push_back(compute_class_engine_id);
        words.push_back(encode_incr_method(kComputeSubchannel,
                                           2,
                                           NVCDC0_OFFSET_OUT_UPPER));
        words.push_back(static_cast<uint32_t>(destination_gpu_va >> 32));
        words.push_back(static_cast<uint32_t>(destination_gpu_va));
        words.push_back(encode_incr_method(kComputeSubchannel,
                                           2,
                                           NVCDC0_LINE_LENGTH_IN));
        words.push_back(static_cast<uint32_t>(size));
        words.push_back(1u);
        words.push_back(encode_incr_method(kComputeSubchannel,
                                           1,
                                           NVCDC0_LAUNCH_DMA));
        words.push_back(kInlineLaunchDmaControl);
        words.push_back(encode_noninc_method(kComputeSubchannel,
                                             data_words,
                                             NVCDC0_LOAD_INLINE_DATA));

        const auto* bytes = static_cast<const uint8_t*>(source);
        for (size_t offset = 0; offset < size; offset += sizeof(uint32_t)) {
            uint32_t data = 0;
            std::memcpy(&data,
                        bytes + offset,
                        std::min(sizeof(data), size - offset));
            words.push_back(data);
        }
        return RuntimeError::Ok;
    }

    RuntimeError append_compute_launch(WordBuffer& words,
                                       uint32_t compute_class_engine_id,
                                       const ComputeLaunchConfig& config) const override {
        if (compute_class_engine_id == 0 || config.qmd_gpu_va == 0 ||
            (config.qmd_gpu_va & 0xff) != 0 || (config.qmd_gpu_va >> 40) != 0 ||
            config.local_memory_gpu_va == 0 || (config.local_memory_gpu_va & 0xff) != 0 ||
            (config.local_memory_gpu_va >> 57) != 0 ||
            config.local_memory_bytes_per_tpc == 0 ||
            (config.local_memory_bytes_per_tpc & 0x7fff) != 0 ||
            (config.local_memory_bytes_per_tpc >> 40) != 0 ||
            config.max_tpc_count == 0 || config.max_tpc_count > 0x1ff ||
            config.shared_memory_window == 0 || config.local_memory_window == 0 ||
            (config.shared_memory_window >> 49) != 0 ||
            (config.local_memory_window >> 49) != 0) {
            return RuntimeError::InvalidArgument;
        }

        const auto method = [&](uint32_t address, std::initializer_list<uint32_t> values) {
            words.push_back(encode_incr_method(kComputeSubchannel, values.size(), address));
            words.append(values.begin(), values.size());
        };
        const auto address = [&](uint32_t name, uint64_t value) {
            method(name, {static_cast<uint32_t>(value >> 32), static_cast<uint32_t>(value)});
        };
        method(NVCA6F_SET_OBJECT, {compute_class_engine_id});
        method(NVCDC0_WAIT_FOR_IDLE, {0});
        address(NVCDC0_SET_SHADER_SHARED_MEMORY_WINDOW_A, config.shared_memory_window);
        address(NVCDC0_SET_SHADER_LOCAL_MEMORY_WINDOW_A, config.local_memory_window);
        address(NVCDC0_SET_SHADER_LOCAL_MEMORY_A, config.local_memory_gpu_va);
        method(NVCDC0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A,
               {static_cast<uint32_t>(config.local_memory_bytes_per_tpc >> 32),
                static_cast<uint32_t>(config.local_memory_bytes_per_tpc), config.max_tpc_count});
        method(NVCDC0_INVALIDATE_SHADER_CACHES_NO_WFI,
               {DRF_DEF(CDC0, _INVALIDATE_SHADER_CACHES_NO_WFI, _INSTRUCTION, _TRUE) |
                DRF_DEF(CDC0, _INVALIDATE_SHADER_CACHES_NO_WFI, _GLOBAL_DATA, _TRUE) |
                DRF_DEF(CDC0, _INVALIDATE_SHADER_CACHES_NO_WFI, _CONSTANT, _TRUE)});
        method(NVCDC0_SEND_PCAS_A, {static_cast<uint32_t>(config.qmd_gpu_va >> 8)});
        method(NVCDC0_SEND_SIGNALING_PCAS2_B,
               {NVCDC0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_PREFETCH_SCHEDULE});
        return RuntimeError::Ok;
    }

    RuntimeError append_copy_engine_copy(WordBuffer& words,
                                         uint32_t copy_class_engine_id,
                                         GpuVa source_gpu_va,
                                         GpuVa destination_gpu_va,
                                         uint32_t size,
                                         bool flush_system_memory) const override {
        if (copy_class_engine_id == 0 || source_gpu_va == 0 ||
            destination_gpu_va == 0 || size == 0) {
            return RuntimeError::InvalidArgument;
        }

        words.push_back(encode_incr_method(kCopySubchannel,
                                           1,
                                           NVCA6F_SET_OBJECT));
        words.push_back(copy_class_engine_id);
        words.push_back(encode_incr_method(kCopySubchannel,
                                           4,
                                           NVC8B5_OFFSET_IN_UPPER));
        words.push_back(static_cast<uint32_t>(source_gpu_va >> 32));
        words.push_back(static_cast<uint32_t>(source_gpu_va));
        words.push_back(static_cast<uint32_t>(destination_gpu_va >> 32));
        words.push_back(static_cast<uint32_t>(destination_gpu_va));
        words.push_back(encode_incr_method(kCopySubchannel,
                                           1,
                                           NVC8B5_LINE_LENGTH_IN));
        words.push_back(size);
        words.push_back(encode_incr_method(kCopySubchannel,
                                           1,
                                           NVC8B5_LAUNCH_DMA));
        words.push_back(copy_engine_control(flush_system_memory));
        return RuntimeError::Ok;
    }

    RuntimeError append_copy_engine_semaphore_release(WordBuffer& words,
                                                      GpuVa semaphore_gpu_va,
                                                      uint32_t payload) const override {
        if (semaphore_gpu_va == 0) {
            return RuntimeError::InvalidArgument;
        }

        words.push_back(encode_incr_method(kCopySubchannel,
                                           3,
                                           NVC8B5_SET_SEMAPHORE_A));
        words.push_back(static_cast<uint32_t>(semaphore_gpu_va >> 32));
        words.push_back(static_cast<uint32_t>(semaphore_gpu_va));
        words.push_back(payload);
        words.push_back(encode_incr_method(kCopySubchannel,
                                           1,
                                           NVC8B5_LAUNCH_DMA));
        words.push_back(
            DRF_DEF(C8B5, _LAUNCH_DMA, _DATA_TRANSFER_TYPE, _NONE) |
            DRF_DEF(C8B5, _LAUNCH_DMA, _FLUSH_ENABLE, _TRUE) |
            DRF_DEF(C8B5, _LAUNCH_DMA, _FLUSH_TYPE, _SYS) |
            DRF_DEF(C8B5, _LAUNCH_DMA, _SEMAPHORE_TYPE,
                    _RELEASE_ONE_WORD_SEMAPHORE) |
            DRF_DEF(C8B5, _LAUNCH_DMA, _DISABLE_PLC, _TRUE) |
            DRF_DEF(C8B5, _LAUNCH_DMA, _SEMAPHORE_PAYLOAD_SIZE, _ONE_WORD));
        return RuntimeError::Ok;
    }
};

const BlackwellBackend kBlackwellBackend;

}

const Backend& get_backend() {
    return kBlackwellBackend;
}

}
}
}

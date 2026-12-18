#include "src/arch/ampere_backend.h"

#include <nvtypes.h>
#include <nvos.h>

#include <alloc/alloc_channel.h>
#include <class/cla06c.h>
#include <class/cl85b5sw.h>
#include <class/cl2080_notification.h>
#include <class/clc361.h>
#include <class/clc461.h>
#include <class/clc56f.h>
#include <class/clc6b5.h>
#include <class/clc6c0.h>
#include <class/clc7b5.h>
#include <class/clc7c0.h>
#include <ctrl/ctrl2080/ctrl2080gpu.h>
#include <ctrl/ctrl906f.h>
#include <ctrl/ctrlc36f.h>

#include <nvmisc.h>

#include <algorithm>
#include <cstring>

namespace mini_runtime {
namespace arch {
namespace ampere {
namespace {

constexpr uint32_t kSemaphoreExecuteTimestampEnable = 1u << 25;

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

constexpr uint32_t kComputeSubchannel = 1;
constexpr uint32_t kCopySubchannel = 4;
constexpr uint32_t kInlineLaunchDmaControl = 0x00000041;

uint32_t copy_engine_control(bool flush_system_memory) {
    uint32_t control =
        DRF_DEF(C7B5, _LAUNCH_DMA, _DATA_TRANSFER_TYPE, _NON_PIPELINED) |
        DRF_DEF(C7B5, _LAUNCH_DMA, _SEMAPHORE_TYPE, _NONE) |
        DRF_DEF(C7B5, _LAUNCH_DMA, _INTERRUPT_TYPE, _NONE) |
        DRF_DEF(C7B5, _LAUNCH_DMA, _SRC_MEMORY_LAYOUT, _PITCH) |
        DRF_DEF(C7B5, _LAUNCH_DMA, _DST_MEMORY_LAYOUT, _PITCH) |
        DRF_DEF(C7B5, _LAUNCH_DMA, _MULTI_LINE_ENABLE, _FALSE) |
        DRF_DEF(C7B5, _LAUNCH_DMA, _REMAP_ENABLE, _FALSE);
    control |= flush_system_memory
        ? DRF_DEF(C7B5, _LAUNCH_DMA, _FLUSH_ENABLE, _TRUE)
        : DRF_DEF(C7B5, _LAUNCH_DMA, _FLUSH_ENABLE, _FALSE);
    return control;
}

Nvc56fControl* control_page(void* control) {
    return reinterpret_cast<Nvc56fControl*>(control);
}

const Nvc56fControl* control_page_const(const void* control) {
    return reinterpret_cast<const Nvc56fControl*>(control);
}

}

RuntimeError alloc_channel_group(RmClient& client,
                                 RmHandle va_space,
                                 RmHandle* tsg) {
    NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS params = {};
    params.engineType = NV2080_ENGINE_TYPE_GRAPHICS;
    params.hVASpace = va_space;
    return client.alloc_object(client.device_handle(), KEPLER_CHANNEL_GROUP_A, &params, tsg);
}

RuntimeError alloc_channel(RmClient& client,
                           RmHandle tsg,
                           RmHandle va_space,
                           const DeviceMemory& gpfifo,
                           const DeviceMemory& userd,
                           const DeviceMemory& error_notifier,
                           uint32_t gpfifo_entries,
                           RmHandle* channel) {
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
    return client.alloc_object(tsg, AMPERE_CHANNEL_GPFIFO_A, &params, channel);
}

RuntimeError alloc_compute_engine(RmClient& client,
                                  RmHandle channel,
                                  RmHandle* engine) {
    RuntimeError error = client.alloc_object(channel, AMPERE_COMPUTE_A, nullptr, engine);
    if (!succeeded(error)) {
        error = client.alloc_object(channel, AMPERE_COMPUTE_B, nullptr, engine);
    }
    return error;
}

RuntimeError alloc_copy_engine(RmClient& client,
                               RmHandle channel,
                               RmHandle* engine) {
    NV85B5_ALLOCATION_PARAMETERS params = {};
    params.version = 0;
    params.engineInstance = 0;
    RuntimeError error = client.alloc_object(channel, AMPERE_DMA_COPY_B, &params, engine);
    if (!succeeded(error)) {
        error = client.alloc_object(channel, AMPERE_DMA_COPY_A, &params, engine);
    }
    return error;
}

RuntimeError get_class_engine_id(RmClient& client,
                                 RmHandle channel,
                                 RmHandle engine,
                                 uint32_t* class_engine_id) {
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
    return params.classEngineID == 0 ? RuntimeError::RmError : RuntimeError::Ok;
}

RuntimeError alloc_usermode(RmClient& client, RmHandle* usermode) {
    return client.alloc_object(client.subdevice_handle(),
                               TURING_USERMODE_A,
                               nullptr,
                               usermode);
}

RuntimeError get_work_submit_token(RmClient& client,
                                   RmHandle channel,
                                   uint32_t* token) {
    if (token == nullptr) {
        return RuntimeError::InvalidArgument;
    }
    NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS params = {};
    RuntimeError error = client.control(channel,
                                        NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN,
                                        &params,
                                        sizeof(params));
    if (!succeeded(error)) {
        return error;
    }
    *token = params.workSubmitToken;
    return RuntimeError::Ok;
}

uint32_t read_gp_get(const void* control) {
    return control ? control_page_const(control)->GPGet : 0;
}

uint32_t read_gp_put(const void* control) {
    return control ? control_page_const(control)->GPPut : 0;
}

void write_gp_put(void* control, uint32_t value) {
    if (control != nullptr) {
        control_page(control)->GPPut = value;
    }
}

void ring_doorbell(void* usermode_region, uint32_t doorbell_token) {
    auto* doorbell = reinterpret_cast<volatile uint32_t*>(
        static_cast<uint8_t*>(usermode_region) + NVC361_NOTIFY_CHANNEL_PENDING);
    *doorbell = doorbell_token;
}

RuntimeError append_semaphore_release(WordBuffer& words,
                                      GpuVa semaphore_gpu_va,
                                      uint32_t payload_lo,
                                      bool timestamp_enabled) {
    if (semaphore_gpu_va == 0) {
        return RuntimeError::InvalidArgument;
    }

    uint32_t execute = NVC56F_SEM_EXECUTE_OPERATION_RELEASE;
    if (timestamp_enabled) {
        execute |= kSemaphoreExecuteTimestampEnable;
    }

    words.push_back(encode_incr_method(0, 5, NVC56F_SEM_ADDR_LO));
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
                                size_t size) {
    if (compute_class_engine_id == 0 || destination_gpu_va == 0 ||
        source == nullptr || size == 0 || size > kMaxInlineCopyBytes) {
        return RuntimeError::InvalidArgument;
    }

    const uint32_t data_words = static_cast<uint32_t>((size + 3) / 4);
    words.push_back(encode_incr_method(kComputeSubchannel, 1, NVC56F_SET_OBJECT));
    words.push_back(compute_class_engine_id);
    words.push_back(encode_incr_method(kComputeSubchannel, 2, NVC7C0_OFFSET_OUT_UPPER));
    words.push_back(static_cast<uint32_t>(destination_gpu_va >> 32));
    words.push_back(static_cast<uint32_t>(destination_gpu_va));
    words.push_back(encode_incr_method(kComputeSubchannel, 2, NVC7C0_LINE_LENGTH_IN));
    words.push_back(static_cast<uint32_t>(size));
    words.push_back(1u);
    words.push_back(encode_incr_method(kComputeSubchannel, 1, NVC7C0_LAUNCH_DMA));
    words.push_back(kInlineLaunchDmaControl);
    words.push_back(encode_noninc_method(kComputeSubchannel,
                                         data_words,
                                         NVC7C0_LOAD_INLINE_DATA));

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

RuntimeError append_copy_engine_copy(WordBuffer& words,
                                     uint32_t copy_class_engine_id,
                                     GpuVa source_gpu_va,
                                     GpuVa destination_gpu_va,
                                     uint32_t size,
                                     bool flush_system_memory) {
    if (copy_class_engine_id == 0 || source_gpu_va == 0 ||
        destination_gpu_va == 0 || size == 0) {
        return RuntimeError::InvalidArgument;
    }

    words.push_back(encode_incr_method(kCopySubchannel, 1, NVC56F_SET_OBJECT));
    words.push_back(copy_class_engine_id);
    words.push_back(encode_incr_method(kCopySubchannel, 4, NVC7B5_OFFSET_IN_UPPER));
    words.push_back(static_cast<uint32_t>(source_gpu_va >> 32));
    words.push_back(static_cast<uint32_t>(source_gpu_va));
    words.push_back(static_cast<uint32_t>(destination_gpu_va >> 32));
    words.push_back(static_cast<uint32_t>(destination_gpu_va));
    words.push_back(encode_incr_method(kCopySubchannel, 1, NVC7B5_LINE_LENGTH_IN));
    words.push_back(size);
    words.push_back(encode_incr_method(kCopySubchannel, 1, NVC7B5_LAUNCH_DMA));
    words.push_back(copy_engine_control(flush_system_memory));
    return RuntimeError::Ok;
}

RuntimeError append_copy_engine_semaphore_release(WordBuffer& words,
                                                  GpuVa semaphore_gpu_va,
                                                  uint32_t payload) {
    if (semaphore_gpu_va == 0) {
        return RuntimeError::InvalidArgument;
    }

    words.push_back(encode_incr_method(kCopySubchannel,
                                       3,
                                       NVC7B5_SET_SEMAPHORE_A));
    words.push_back(static_cast<uint32_t>(semaphore_gpu_va >> 32));
    words.push_back(static_cast<uint32_t>(semaphore_gpu_va));
    words.push_back(payload);
    words.push_back(encode_incr_method(kCopySubchannel, 1, NVC7B5_LAUNCH_DMA));
    words.push_back(
        DRF_DEF(C7B5, _LAUNCH_DMA, _DATA_TRANSFER_TYPE, _NONE) |
        DRF_DEF(C7B5, _LAUNCH_DMA, _FLUSH_ENABLE, _TRUE) |
        DRF_DEF(C7B5, _LAUNCH_DMA, _SEMAPHORE_TYPE, _RELEASE_ONE_WORD_SEMAPHORE) |
        DRF_DEF(C7B5, _LAUNCH_DMA, _INTERRUPT_TYPE, _NONE));
    return RuntimeError::Ok;
}

namespace {

class AmpereBackend final : public Backend {
public:
    const char* name() const override { return "ampere"; }

    GpuArchitecture architecture() const override {
        return GpuArchitecture::Ampere;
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

    bool uses_software_gp_get() const override { return false; }

    RuntimeError alloc_channel_group(RmClient& client,
                                     RmHandle va_space,
                                     RmHandle* tsg) const override {
        return ampere::alloc_channel_group(client, va_space, tsg);
    }

    RuntimeError alloc_channel(RmClient& client,
                               RmHandle tsg,
                               RmHandle va_space,
                               const DeviceMemory& gpfifo,
                               const DeviceMemory& userd,
                               const DeviceMemory& error_notifier,
                               uint32_t gpfifo_entries,
                               RmHandle* channel) const override {
        return ampere::alloc_channel(client,
                                     tsg,
                                     va_space,
                                     gpfifo,
                                     userd,
                                     error_notifier,
                                     gpfifo_entries,
                                     channel);
    }

    RuntimeError alloc_compute_engine(RmClient& client,
                                      RmHandle channel,
                                      RmHandle* engine) const override {
        return ampere::alloc_compute_engine(client, channel, engine);
    }

    RuntimeError alloc_copy_engine(RmClient& client,
                                   RmHandle channel,
                                   RmHandle* engine) const override {
        return ampere::alloc_copy_engine(client, channel, engine);
    }

    RuntimeError get_class_engine_id(RmClient& client,
                                     RmHandle channel,
                                     RmHandle engine,
                                     uint32_t* class_engine_id) const override {
        return ampere::get_class_engine_id(client,
                                           channel,
                                           engine,
                                           class_engine_id);
    }

    RuntimeError alloc_usermode(RmClient& client,
                                RmHandle* usermode) const override {
        return ampere::alloc_usermode(client, usermode);
    }

    RuntimeError get_work_submit_token(RmClient& client,
                                       RmHandle channel,
                                       uint32_t* token) const override {
        return ampere::get_work_submit_token(client, channel, token);
    }

    uint32_t read_gp_get(const void* control,
                         const void*) const override {
        return ampere::read_gp_get(control);
    }

    uint32_t read_gp_put(const void* control) const override {
        return ampere::read_gp_put(control);
    }

    void write_gp_put(void* control, uint32_t value) const override {
        ampere::write_gp_put(control, value);
    }

    void ring_doorbell(void* usermode_region,
                       uint32_t doorbell_token) const override {
        ampere::ring_doorbell(usermode_region, doorbell_token);
    }

    RuntimeError append_semaphore_release(WordBuffer& words,
                                          GpuVa semaphore_gpu_va,
                                          uint32_t payload_lo,
                                          bool timestamp_enabled) const override {
        return ampere::append_semaphore_release(words,
                                                semaphore_gpu_va,
                                                payload_lo,
                                                timestamp_enabled);
    }

    RuntimeError append_inline_copy(WordBuffer& words,
                                    uint32_t compute_class_engine_id,
                                    GpuVa destination_gpu_va,
                                    const void* source,
                                    size_t size) const override {
        return ampere::append_inline_copy(words,
                                          compute_class_engine_id,
                                          destination_gpu_va,
                                          source,
                                          size);
    }

    RuntimeError append_copy_engine_copy(WordBuffer& words,
                                         uint32_t copy_class_engine_id,
                                         GpuVa source_gpu_va,
                                         GpuVa destination_gpu_va,
                                         uint32_t size,
                                         bool flush_system_memory) const override {
        return ampere::append_copy_engine_copy(words,
                                               copy_class_engine_id,
                                               source_gpu_va,
                                               destination_gpu_va,
                                               size,
                                               flush_system_memory);
    }

    RuntimeError append_copy_engine_semaphore_release(
        WordBuffer& words,
        GpuVa semaphore_gpu_va,
        uint32_t payload) const override {
        return ampere::append_copy_engine_semaphore_release(words,
                                                            semaphore_gpu_va,
                                                            payload);
    }
};

const AmpereBackend kAmpereBackend;

}

const Backend& get_backend() {
    return kAmpereBackend;
}

}
}
}

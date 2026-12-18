#include "src/arch/blackwell_launch.h"

#include "src/arch/clcec0qmd.h"
#include <nvmisc.h>

#include <algorithm>
#include <cstring>

namespace mini_runtime {
namespace arch {
namespace blackwell {
namespace {

constexpr uint64_t kSharedWindow = 0x729400000000ULL;
constexpr uint64_t kLocalWindow = 0x729300000000ULL;
constexpr size_t kQmdWords = 96;
constexpr uint32_t kCubinSmArch = 120;

size_t align_up(size_t value, size_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

void write_u32(std::vector<uint8_t>& buffer, size_t offset, uint32_t value) {
    std::memcpy(buffer.data() + offset, &value, sizeof(value));
}

void write_u64(std::vector<uint8_t>& buffer, size_t offset, uint64_t value) {
    std::memcpy(buffer.data() + offset, &value, sizeof(value));
}

void bind_constant(uint32_t* qmd, uint32_t bank, uint64_t address, size_t size) {
    const uint64_t shifted = address >> 6;
    FLD_IDX_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, CONSTANT_BUFFER_ADDR_LOWER_SHIFTED6,
                           bank, static_cast<uint32_t>(shifted), qmd);
    FLD_IDX_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, CONSTANT_BUFFER_ADDR_UPPER_SHIFTED6,
                           bank, static_cast<uint32_t>(shifted >> 32), qmd);
    FLD_IDX_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, CONSTANT_BUFFER_SIZE_SHIFTED4,
                           bank, static_cast<uint32_t>(align_up(size, 16) >> 4), qmd);
    FLD_IDX_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, CONSTANT_BUFFER_VALID, bank, 1, qmd);
    FLD_IDX_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, CONSTANT_BUFFER_INVALIDATE, bank, 1, qmd);
}

bool valid_geometry(const LaunchGeometry& geometry) {
    return geometry.grid_x != 0 && geometry.grid_y != 0 && geometry.grid_z != 0 &&
           geometry.block_x != 0 && geometry.block_y != 0 && geometry.block_z != 0 &&
           geometry.grid_y <= 0xffff && geometry.grid_z <= 0xffff &&
           geometry.block_x <= 1024 && geometry.block_y <= 1024 && geometry.block_z <= 64 &&
           uint64_t(geometry.block_x) * geometry.block_y * geometry.block_z <= 1024;
}

bool valid_addresses(const KernelAddresses& addresses) {
    return addresses.code != 0 && (addresses.code & 0xff) == 0 &&
           addresses.code <= (1ULL << 57) - 8192 &&
           addresses.constants != 0 && (addresses.constants & 0xff) == 0 &&
           addresses.constants <= (1ULL << 57) - kConstantBufferSize &&
           addresses.global != 0 && (addresses.global >> 57) == 0 &&
           (addresses.global & 3) == 0 &&
           addresses.completion != 0 && (addresses.completion >> 57) == 0 &&
           (addresses.completion & 3) == 0;
}

}

RuntimeError build_launch_image(const GpuInfo& gpu,
                                const CubinKernel& kernel,
                                const void* params,
                                size_t params_size,
                                const LaunchGeometry& geometry,
                                const KernelAddresses& addresses,
                                uint32_t completion_payload,
                                LaunchImage* image) {
    if (image == nullptr || params == nullptr || params_size != kernel.param_size ||
        !valid_geometry(geometry) || !valid_addresses(addresses)) {
        return RuntimeError::InvalidArgument;
    }
    if (kernel.sm_arch != kCubinSmArch ||
        (gpu.sass_version != 0xa4 && gpu.sass_version != 0xc0)) {
        return RuntimeError::NotSupported;
    }
    const size_t code_size = kernel.code.size() * sizeof(uint32_t);
    if (code_size == 0 || code_size > 4096 || (code_size & 15) != 0 ||
        kernel.param_size == 0 || kernel.param_size > kConstantBufferSize ||
        kernel.param_const_offset < 0x380 ||
        kernel.param_const_offset > kConstantBufferSize - kernel.param_size ||
        kernel.reg_count == 0 || kernel.reg_count > 255 || kernel.barrier_count > 31 ||
        kernel.constant_banks.size() > 7) {
        return RuntimeError::InvalidImage;
    }

    LaunchImage result;
    result.constants.resize(kConstantBufferSize, 0);
    write_u64(result.constants, 0x2f0, kSharedWindow);
    write_u64(result.constants, 0x2f8, kLocalWindow);
    write_u32(result.constants, 0x37c, 0x00fffdc0);
    std::memcpy(result.constants.data() + kernel.param_const_offset, params, params_size);

    result.qmd.resize(kQmdWords, 0);
    uint32_t* qmd = result.qmd.data();
    FLD_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, QMD_MAJOR_VERSION, 5, qmd);
    FLD_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, QMD_MINOR_VERSION, 0, qmd);
    FLD_SET_DRF_DEF_MW(CEC0, _QMDV05_00_, QMD_TYPE, _GRID_CTA, qmd);
    FLD_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, QMD_GROUP_ID, 0x3f, qmd);
    FLD_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, SASS_VERSION, gpu.sass_version, qmd);
    FLD_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, REGISTER_COUNT, kernel.reg_count, qmd);
    FLD_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, BARRIER_COUNT, std::max(kernel.barrier_count, 1U), qmd);
    FLD_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, SHARED_MEMORY_SIZE_SHIFTED7, 0x400 >> 7, qmd);
    FLD_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, MIN_SM_CONFIG_SHARED_MEM_SIZE, 9, qmd);
    FLD_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, TARGET_SM_CONFIG_SHARED_MEM_SIZE, 9, qmd);
    FLD_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, MAX_SM_CONFIG_SHARED_MEM_SIZE, 0x1a, qmd);
    FLD_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, SHADER_LOCAL_MEMORY_HIGH_SIZE_SHIFTED4,
                       kLocalBytesPerThread >> 4, qmd);
    FLD_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, GRID_WIDTH, geometry.grid_x, qmd);
    FLD_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, GRID_HEIGHT, geometry.grid_y, qmd);
    FLD_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, GRID_DEPTH, geometry.grid_z, qmd);
    FLD_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, CTA_THREAD_DIMENSION0, geometry.block_x, qmd);
    FLD_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, CTA_THREAD_DIMENSION1, geometry.block_y, qmd);
    FLD_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, CTA_THREAD_DIMENSION2, geometry.block_z, qmd);
    FLD_SET_DRF_DEF_MW(CEC0, _QMDV05_00_, API_VISIBLE_CALL_LIMIT, _NO_CHECK, qmd);
    FLD_SET_DRF_DEF_MW(CEC0, _QMDV05_00_, SAMPLER_INDEX, _VIA_HEADER_INDEX, qmd);
    FLD_SET_DRF_DEF_MW(CEC0, _QMDV05_00_, CWD_MEMBAR_TYPE, _L1_SYSMEMBAR, qmd);
    FLD_SET_DRF_DEF_MW(CEC0, _QMDV05_00_, INVALIDATE_TEXTURE_HEADER_CACHE, _TRUE, qmd);
    FLD_SET_DRF_DEF_MW(CEC0, _QMDV05_00_, INVALIDATE_TEXTURE_SAMPLER_CACHE, _TRUE, qmd);
    FLD_SET_DRF_DEF_MW(CEC0, _QMDV05_00_, INVALIDATE_TEXTURE_DATA_CACHE, _TRUE, qmd);
    FLD_SET_DRF_DEF_MW(CEC0, _QMDV05_00_, INVALIDATE_SHADER_DATA_CACHE, _TRUE, qmd);
    FLD_SET_DRF_DEF_MW(CEC0, _QMDV05_00_, INVALIDATE_INSTRUCTION_CACHE, _TRUE, qmd);
    FLD_SET_DRF_DEF_MW(CEC0, _QMDV05_00_, INVALIDATE_SHADER_CONSTANT_CACHE, _TRUE, qmd);

    const uint64_t program = addresses.code >> 4;
    const uint64_t prefetch = addresses.code >> 8;
    FLD_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, PROGRAM_ADDRESS_LOWER_SHIFTED4,
                       static_cast<uint32_t>(program), qmd);
    FLD_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, PROGRAM_ADDRESS_UPPER_SHIFTED4,
                       static_cast<uint32_t>(program >> 32), qmd);
    FLD_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED,
                       static_cast<uint32_t>(prefetch), qmd);
    FLD_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED,
                       static_cast<uint32_t>(prefetch >> 32), qmd);
    FLD_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, PROGRAM_PREFETCH_SIZE,
                       static_cast<uint32_t>(align_up(code_size, 256) >> 8), qmd);

    bind_constant(qmd, 0, addresses.constants, kernel.param_const_offset + kernel.param_size);
    size_t offset = align_up(kernel.param_const_offset + kernel.param_size, 256);
    uint32_t seen = 1;
    for (const ConstantBankImage& bank : kernel.constant_banks) {
        if (bank.bank == 0 || bank.bank > 7 || (seen & (1U << bank.bank)) != 0 ||
            bank.data.empty() || offset > result.constants.size() ||
            bank.data.size() > result.constants.size() - offset) {
            return RuntimeError::InvalidImage;
        }
        seen |= 1U << bank.bank;
        std::memcpy(result.constants.data() + offset, bank.data.data(), bank.data.size());
        for (uint32_t relocation : bank.global_va_relocations) {
            if ((relocation & 7) != 0 ||
                uint64_t(relocation) + sizeof(uint64_t) > bank.data.size()) {
                return RuntimeError::InvalidImage;
            }
            write_u64(result.constants, offset + relocation, addresses.global);
        }
        bind_constant(qmd, bank.bank, addresses.constants + offset, bank.data.size());
        offset = align_up(offset + bank.data.size(), 256);
    }

    FLD_IDX_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, RELEASE_ENABLE, 0, 1, qmd);
    FLD_IDX_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, RELEASE_STRUCTURE_SIZE, 0,
                           NVCEC0_QMDV05_00_RELEASE_STRUCTURE_SIZE_SEMAPHORE_ONE_WORD, qmd);
    FLD_IDX_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, RELEASE_MEMBAR_TYPE, 0,
                           NVCEC0_QMDV05_00_RELEASE_MEMBAR_TYPE_FE_SYSMEMBAR, qmd);
    FLD_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, RELEASE_SEMAPHORE0_ADDR_LOWER,
                       static_cast<uint32_t>(addresses.completion), qmd);
    FLD_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, RELEASE_SEMAPHORE0_ADDR_UPPER,
                       static_cast<uint32_t>(addresses.completion >> 32), qmd);
    FLD_SET_DRF_NUM_MW(CEC0, _QMDV05_00_, RELEASE_SEMAPHORE0_PAYLOAD_LOWER, completion_payload, qmd);

    result.launch.qmd_gpu_va = addresses.qmd;
    result.launch.local_memory_gpu_va = addresses.local_memory;
    result.launch.local_memory_bytes_per_tpc = local_memory_bytes_per_tpc(gpu);
    result.launch.max_tpc_count = gpu.tpc_count();
    result.launch.shared_memory_window = kSharedWindow;
    result.launch.local_memory_window = kLocalWindow;
    *image = std::move(result);
    return RuntimeError::Ok;
}

}
}
}

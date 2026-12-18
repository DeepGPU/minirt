#include "src/arch/ampere_backend.h"
#include "src/arch/blackwell_backend.h"
#include "src/arch/clcec0qmd.h"
#include "src/cubin_loader.h"
#include "src/launch_image.h"
#include "src/push_buffer.h"

#include <nvmisc.h>

#include <cassert>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

namespace mr = mini_runtime;

namespace {

template<typename T>
T read(const std::vector<uint8_t>& bytes, size_t offset) {
    T value;
    std::memcpy(&value, bytes.data() + offset, sizeof(value));
    return value;
}

struct AddParams {
    int32_t a;
    int32_t b;
    uint64_t output;
};

}

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "demo/cu_add/testdata/add_scalar_sm120.cubin";
    std::ifstream file(path, std::ios::binary);
    const std::vector<char> cubin{std::istreambuf_iterator<char>(file), {}};
    mr::CubinKernel kernel;
    std::string error;
    if (!mr::load_cubin(cubin.data(), cubin.size(), "add_scalar", &kernel, &error)) {
        std::fprintf(stderr, "[FAIL] load_cubin(%s): %s\n", path, error.c_str());
        return 1;
    }

    const auto& blackwell = mr::arch::blackwell::get_backend();
    mr::GpuInfo gpu;
    gpu.sm_version = 0xa04;
    gpu.sass_version = 0xa4;
    gpu.gpc_count = 12;
    gpu.tpc_per_gpc = 8;
    gpu.sm_per_tpc = 2;
    gpu.warps_per_sm = 48;
    const mr::KernelAddresses addresses{0x129abcdef000ULL, 0x13abcde00000ULL,
                                        0x14abcdef0000ULL, 0x20000100ULL,
                                        0x300000000ULL,    0x15abcdef0000ULL};
    const AddParams params{-7, 2, 0x16abcdef0000ULL};
    const mr::LaunchGeometry geometry;
    mr::LaunchImage image;
    assert(mr::build_launch_image(blackwell, gpu, kernel, &params, sizeof(params), geometry,
                                  addresses, 0x12345678, &image) == mr::RuntimeError::Ok);
    assert(mr::kernel_code_size(kernel) == 8192);
    assert(mr::local_memory_bytes_per_tpc(gpu) == 0x1b0000);
    assert(read<int32_t>(image.constants, 0x380) == -7);
    assert(read<int32_t>(image.constants, 0x384) == 2);
    assert(read<uint64_t>(image.constants, 0x388) == params.output);
    assert(read<uint64_t>(image.constants, 0x400) == addresses.global);
    const auto* qmd = image.qmd.data();
    assert(DRF_VAL_MW(CEC0, _QMDV05_00_, QMD_MAJOR_VERSION, qmd) == 5);
    const uint64_t program = uint64_t(DRF_VAL_MW(CEC0, _QMDV05_00_, PROGRAM_ADDRESS_UPPER_SHIFTED4, qmd)) << 32 |
                             DRF_VAL_MW(CEC0, _QMDV05_00_, PROGRAM_ADDRESS_LOWER_SHIFTED4, qmd);
    assert(program << 4 == addresses.code);
    const uint64_t constant4 = uint64_t(DRF_IDX_VAL_MW(CEC0, _QMDV05_00_, CONSTANT_BUFFER_ADDR_UPPER_SHIFTED6, 4, qmd)) << 32 |
                               DRF_IDX_VAL_MW(CEC0, _QMDV05_00_, CONSTANT_BUFFER_ADDR_LOWER_SHIFTED6, 4, qmd);
    assert(constant4 << 6 == addresses.constants + 0x400);
    assert(DRF_IDX_VAL_MW(CEC0, _QMDV05_00_, CONSTANT_BUFFER_SIZE_SHIFTED4, 0, qmd) == 0x39);
    assert(DRF_IDX_VAL_MW(CEC0, _QMDV05_00_, CONSTANT_BUFFER_SIZE_SHIFTED4, 4, qmd) == 1);
    assert(DRF_IDX_VAL_MW(CEC0, _QMDV05_00_, RELEASE_ENABLE, 0, qmd) == 1);
    assert(DRF_IDX_VAL_MW(CEC0, _QMDV05_00_, RELEASE_MEMBAR_TYPE, 0, qmd) ==
           NVCEC0_QMDV05_00_RELEASE_MEMBAR_TYPE_FE_SYSMEMBAR);
    assert(DRF_VAL_MW(CEC0, _QMDV05_00_, RELEASE_SEMAPHORE0_PAYLOAD_LOWER, qmd) == 0x12345678);
    assert(image.launch.qmd_gpu_va == addresses.qmd);
    assert(image.launch.local_memory_gpu_va == addresses.local_memory);
    assert(image.launch.max_tpc_count == 96);
    assert(read<uint64_t>(image.constants, 0x2f0) == image.launch.shared_memory_window);
    assert(read<uint64_t>(image.constants, 0x2f8) == image.launch.local_memory_window);

    const auto valid_qmd = image.qmd;
    const auto build = [&](const mr::CubinKernel& candidate, const mr::KernelAddresses& at) {
        return mr::build_launch_image(blackwell, gpu, candidate, &params, sizeof(params),
                                      geometry, at, 1, &image);
    };
    auto invalid_addresses = addresses;
    invalid_addresses.code += 4;
    assert(build(kernel, invalid_addresses) == mr::RuntimeError::InvalidArgument);
    invalid_addresses = addresses;
    invalid_addresses.completion = 1ULL << 57;
    assert(build(kernel, invalid_addresses) == mr::RuntimeError::InvalidArgument);
    auto invalid = kernel;
    invalid.param_const_offset = 0x160;
    assert(build(invalid, addresses) == mr::RuntimeError::InvalidImage);
    invalid = kernel;
    invalid.constant_banks[0].data.resize(4096);
    assert(build(invalid, addresses) == mr::RuntimeError::InvalidImage);
    invalid = kernel;
    invalid.sm_arch = 86;
    assert(build(invalid, addresses) == mr::RuntimeError::NotSupported);
    assert(image.qmd == valid_qmd);
    assert(mr::build_launch_image(mr::arch::ampere::get_backend(), gpu, kernel, &params,
                                  sizeof(params), geometry, addresses, 1, &image) ==
           mr::RuntimeError::NotSupported);

    mr::PushBuffer push(blackwell);
    mr::arch::ComputeLaunchConfig launch = image.launch;
    launch.qmd_gpu_va = 0x200001000ULL;
    assert(push.compute_launch(0x1234, launch) == mr::RuntimeError::Ok);
    const size_t word_count = push.word_count();
    launch.qmd_gpu_va = 1ULL << 40;
    assert(push.compute_launch(0x1234, launch) == mr::RuntimeError::InvalidArgument);
    assert(push.word_count() == word_count);
    launch.qmd_gpu_va = 0x200001001ULL;
    assert(push.compute_launch(0x1234, launch) == mr::RuntimeError::InvalidArgument);
    assert(push.word_count() == word_count);
    mr::PushBuffer ampere(mr::arch::ampere::get_backend());
    assert(ampere.compute_launch(0x1234, launch) == mr::RuntimeError::NotSupported);
    assert(ampere.word_count() == 0);
    std::printf("[SUCCESS] launch image checks passed\n");
    return 0;
}

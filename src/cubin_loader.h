#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mini_runtime {

struct KernelParam {
    uint32_t ordinal = 0;
    uint32_t offset = 0;
    uint32_t size = 0;
};

struct ConstantBankImage {
    uint32_t bank = 0;
    std::vector<uint8_t> data;
    std::vector<uint32_t> global_va_relocations;
};

struct CubinGlobal {
    std::string name;
    uint32_t offset = 0;
    uint32_t size = 0;
};

struct CubinKernel {
    std::string name;
    std::vector<uint32_t> code;
    std::vector<uint32_t> global_init;
    std::vector<CubinGlobal> globals;
    std::vector<ConstantBankImage> constant_banks;
    std::vector<KernelParam> params;
    uint32_t reg_count = 0;
    uint32_t barrier_count = 0;
    uint32_t param_size = 0;
    uint32_t param_const_offset = 0;
    uint32_t sm_arch = 0;
};

bool load_cubin(const void* image,
                size_t size,
                const char* kernel_name,
                CubinKernel* out,
                std::string* error);

}

#include "src/cubin_loader.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void expect_eq(unsigned long long actual,
               unsigned long long expected,
               const char* what) {
    if (actual == expected) {
        std::printf("[OK]   %s = 0x%llx\n", what, actual);
        return;
    }
    std::fprintf(stderr,
                 "[FAIL] %s: got 0x%llx, want 0x%llx\n",
                 what,
                 actual,
                 expected);
    ++g_failures;
}

bool read_file(const char* path, std::vector<unsigned char>* out) {
    std::FILE* file = std::fopen(path, "rb");
    if (file == nullptr) {
        std::fprintf(stderr, "[FAIL] cannot open %s\n", path);
        return false;
    }
    std::fseek(file, 0, SEEK_END);
    const long size = std::ftell(file);
    std::fseek(file, 0, SEEK_SET);
    if (size <= 0) {
        std::fclose(file);
        return false;
    }
    out->resize(static_cast<size_t>(size));
    const size_t got = std::fread(out->data(), 1, out->size(), file);
    std::fclose(file);
    return got == out->size();
}

}

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "demo/cu_add/testdata/add_scalar_sm120.cubin";

    std::vector<unsigned char> image;
    if (!read_file(path, &image)) {
        return 1;
    }

    mini_runtime::CubinKernel kernel;
    std::string error;
    if (!mini_runtime::load_cubin(image.data(), image.size(), "add_scalar", &kernel, &error)) {
        std::fprintf(stderr, "[FAIL] load_cubin: %s\n", error.c_str());
        return 1;
    }

    expect_eq(kernel.sm_arch, 120, "sm arch");
    expect_eq(kernel.code.size() * sizeof(uint32_t), 0x200, "code size");
    expect_eq(kernel.reg_count, 10, "reg count");
    expect_eq(kernel.barrier_count, 0, "barrier count");
    expect_eq(kernel.param_size, 16, "param size");
    expect_eq(kernel.param_const_offset, 0x380, "param cbank offset");
    expect_eq(kernel.global_init.size(), 1, "global init words");
    if (!kernel.global_init.empty()) {
        expect_eq(kernel.global_init[0], 5, "g_add_scalar_bias initial value");
    }
    expect_eq(kernel.constant_banks.size(), 1, "constant bank count");
    if (!kernel.constant_banks.empty()) {
        const mini_runtime::ConstantBankImage& bank = kernel.constant_banks[0];
        expect_eq(bank.bank, 4, "constant bank index");
        expect_eq(bank.data.size(), 8, "constant bank size");
        expect_eq(bank.global_va_relocations.size(), 1, "constant bank relocations");
        if (!bank.global_va_relocations.empty()) {
            expect_eq(bank.global_va_relocations[0], 0, "relocation offset");
        }
    }

    expect_eq(kernel.params.size(), 3, "parameter count");
    if (kernel.params.size() == 3) {
        expect_eq(kernel.params[0].offset, 0, "param 0 offset");
        expect_eq(kernel.params[0].size, 4, "param 0 size");
        expect_eq(kernel.params[1].offset, 4, "param 1 offset");
        expect_eq(kernel.params[1].size, 4, "param 1 size");
        expect_eq(kernel.params[2].offset, 8, "param 2 offset");
        expect_eq(kernel.params[2].size, 8, "param 2 size");
    }

    mini_runtime::CubinKernel first;
    if (!mini_runtime::load_cubin(image.data(), image.size(), nullptr, &first, &error)) {
        std::fprintf(stderr, "[FAIL] load_cubin(nullptr): %s\n", error.c_str());
        return 1;
    }
    expect_eq(first.name == "add_scalar", 1, "default kernel is add_scalar");
    expect_eq(first.code == kernel.code, 1, "default kernel code matches");

    if (g_failures != 0) {
        std::fprintf(stderr, "[FAIL] %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("[SUCCESS] runtime cubin reader matches the offline generator\n");
    return 0;
}

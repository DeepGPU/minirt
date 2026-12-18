#include "include/mini_runtime/mini_api.h"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

bool check(MiniError error, const char* operation) {
    if (error == MINI_SUCCESS) {
        std::printf("[OK]   %s\n", operation);
        return true;
    }
    std::fprintf(stderr,
                 "[FAIL] %s: %s (%s)\n",
                 operation,
                 MiniGetErrorName(error),
                 MiniGetErrorString(error));
    return false;
}

int run() {
    constexpr size_t kBytes = 2 * 1024 * 1024 + 123;
    const uint32_t small_source[] = {
        0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u,
    };

    if (!check(MiniInit(), "initialize runtime")) {
        return 1;
    }

    void* first = nullptr;
    void* second = nullptr;
    if (!check(MiniMalloc(&first, kBytes), "allocate first device buffer") ||
        !check(MiniMalloc(&second, kBytes), "allocate second device buffer")) {
        MiniShutdown();
        return 1;
    }

    std::vector<uint8_t> input(kBytes);
    std::vector<uint8_t> output(input.size(), 0);
    for (size_t index = 0; index < input.size(); ++index) {
        input[index] = static_cast<uint8_t>((index * 37u + 0x5au) & 0xffu);
    }

    bool ok = check(MiniMemcpy(first,
                               small_source,
                               sizeof(small_source),
                               MINI_MEMCPY_HOST_TO_DEVICE),
                    "Small H2D") &&
              check(MiniMemcpy(output.data(),
                               first,
                               sizeof(small_source),
                               MINI_MEMCPY_DEVICE_TO_HOST),
                    "D2H after small H2D");
    const auto* small_bytes = reinterpret_cast<const uint8_t*>(small_source);
    for (size_t index = 0; ok && index < sizeof(small_source); ++index) {
        ok = output[index] == small_bytes[index];
    }

    ok = ok && check(MiniMemcpy(first,
                                input.data(),
                                kBytes,
                                MINI_MEMCPY_HOST_TO_DEVICE),
                     "Copy Engine H2D") &&
         check(MiniMemcpy(second,
                          first,
                          kBytes,
                          MINI_MEMCPY_DEVICE_TO_DEVICE),
               "Copy Engine D2D") &&
         check(MiniMemcpy(output.data(),
                          second,
                          kBytes,
                          MINI_MEMCPY_DEVICE_TO_HOST),
               "Copy Engine D2H");
    if (ok) {
        ok = input == output;
    }

    bool cleanup_ok = check(MiniFree(second), "free second device buffer");
    cleanup_ok = check(MiniFree(first), "free first device buffer") && cleanup_ok;
    cleanup_ok = check(MiniShutdown(), "shutdown runtime") && cleanup_ok;
    ok = ok && cleanup_ok;

    if (!ok) {
        std::fprintf(stderr, "[FAIL] copied data does not match\n");
        return 1;
    }
    std::printf("[SUCCESS] Small/large H2D and CE D2D/D2H verified\n");
    return 0;
}

}

int main() {
    return run();
}

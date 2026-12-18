#include "src/arch/blackwell_backend.h"

#include <cassert>
#include <cstdint>
#include <vector>

int main() {
    namespace arch = mini_runtime::arch;

    const arch::Backend& backend = arch::blackwell::get_backend();
    assert(backend.supports(arch::BackendCapability::Semaphore));
    assert(backend.supports(arch::BackendCapability::Compute));
    assert(backend.supports(arch::BackendCapability::Copy));
    assert(backend.max_inline_copy_bytes() == 8188u);

    const uint8_t source[] = {0x10u, 0x20u, 0x30u, 0x40u, 0x50u};
    mini_runtime::arch::WordBuffer words;
    auto error = backend.append_inline_copy(words,
                                             0x1234u,
                                             0x200000000ULL,
                                             source,
                                             sizeof(source));
    assert(mini_runtime::succeeded(error));
    const std::vector<uint32_t> expected_words = {
        0x20012000u,
        0x00001234u,
        0x20022062u,
        0x00000002u,
        0x00000000u,
        0x20022060u,
        0x00000005u,
        0x00000001u,
        0x2001206cu,
        0x00000041u,
        0x6002206du,
        0x40302010u,
        0x00000050u,
    };
    assert(words == expected_words);

    std::vector<uint8_t> maximum_source(8188u, 0xa5u);
    mini_runtime::arch::WordBuffer maximum_words;
    error = backend.append_inline_copy(maximum_words,
                                       0x1234u,
                                       0x200000000ULL,
                                       maximum_source.data(),
                                       maximum_source.size());
    assert(mini_runtime::succeeded(error));
    assert(maximum_words.size() == 2058u);
    assert(maximum_words[10] == 0x67ff206du);
    assert(maximum_words[11] == 0xa5a5a5a5u);
    assert(maximum_words[2057] == 0xa5a5a5a5u);

    std::vector<uint8_t> too_large(8189u, 0u);
    mini_runtime::arch::WordBuffer invalid_words;
    error = backend.append_inline_copy(invalid_words,
                                       0x1234u,
                                       0x200000000ULL,
                                       too_large.data(),
                                       too_large.size());
    assert(error == mini_runtime::RuntimeError::InvalidArgument);
    assert(invalid_words.empty());
    return 0;
}

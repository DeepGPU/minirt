#include "src/arch/ampere_backend.h"

#include <cassert>
#include <cstdint>
#include <vector>

int main() {
    mini_runtime::arch::WordBuffer words;
    auto error = mini_runtime::arch::ampere::append_semaphore_release(
        words, 0x1234567887654321ULL, 0xDEADBEEFu, true);
    assert(mini_runtime::succeeded(error));
    assert(words.size() == 6);
    assert(words[0] == 0x20050017u);
    assert(words[1] == 0x87654321u);
    assert(words[2] == 0x12345678u);
    assert(words[3] == 0xDEADBEEFu);
    assert(words[4] == 0u);
    assert(words[5] == 0x02000001u);

    mini_runtime::arch::WordBuffer no_timestamp;
    error = mini_runtime::arch::ampere::append_semaphore_release(
        no_timestamp, 0x1234567887654321ULL, 0xDEADBEEFu, false);
    assert(mini_runtime::succeeded(error));
    assert(no_timestamp.size() == 6);
    assert(no_timestamp[5] == 0x00000001u);

    mini_runtime::arch::WordBuffer invalid;
    error = mini_runtime::arch::ampere::append_semaphore_release(
        invalid, 0, 0xDEADBEEFu, true);
    assert(error == mini_runtime::RuntimeError::InvalidArgument);
    assert(invalid.empty());

    const uint32_t inline_source[] = {
        0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u,
    };
    mini_runtime::arch::WordBuffer inline_words;
    error = mini_runtime::arch::ampere::append_inline_copy(
        inline_words,
        0xABCDEF01u,
        0x1234567887654000ULL,
        inline_source,
        sizeof(inline_source));
    assert(mini_runtime::succeeded(error));
    assert(inline_words.size() == 15);
    assert(inline_words[0] == 0x20012000u);
    assert(inline_words[1] == 0xABCDEF01u);
    assert(inline_words[2] == 0x20022062u);
    assert(inline_words[3] == 0x12345678u);
    assert(inline_words[4] == 0x87654000u);
    assert(inline_words[5] == 0x20022060u);
    assert(inline_words[6] == sizeof(inline_source));
    assert(inline_words[7] == 1u);
    assert(inline_words[8] == 0x2001206cu);
    assert(inline_words[9] == 0x41u);
    assert(inline_words[10] == 0x6004206du);
    assert(inline_words[11] == inline_source[0]);
    assert(inline_words[14] == inline_source[3]);

    mini_runtime::arch::WordBuffer copy_words;
    error = mini_runtime::arch::ampere::append_copy_engine_copy(
        copy_words,
        0x10203040u,
        0x1111222233334000ULL,
        0x5555666677778000ULL,
        0x20000u,
        false);
    assert(mini_runtime::succeeded(error));
    assert(copy_words.size() == 11);
    assert(copy_words[0] == 0x20018000u);
    assert(copy_words[1] == 0x10203040u);
    assert(copy_words[2] == 0x20048100u);
    assert(copy_words[3] == 0x11112222u);
    assert(copy_words[4] == 0x33334000u);
    assert(copy_words[5] == 0x55556666u);
    assert(copy_words[6] == 0x77778000u);
    assert(copy_words[7] == 0x20018106u);
    assert(copy_words[8] == 0x20000u);
    assert(copy_words[9] == 0x200180c0u);
    assert(copy_words[10] == 0x182u);

    error = mini_runtime::arch::ampere::append_copy_engine_semaphore_release(
        copy_words, 0x1234567887654000ULL, 0xA5A55A5Au);
    assert(mini_runtime::succeeded(error));
    assert(copy_words.size() == 17);
    assert(copy_words[11] == 0x20038090u);
    assert(copy_words[12] == 0x12345678u);
    assert(copy_words[13] == 0x87654000u);
    assert(copy_words[14] == 0xA5A55A5Au);
    assert(copy_words[15] == 0x200180c0u);
    assert(copy_words[16] == 0xcu);
    return 0;
}

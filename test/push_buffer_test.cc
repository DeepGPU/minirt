#include "src/push_buffer.h"

#include "src/arch/ampere_backend.h"
#include "src/arch/blackwell_backend.h"

#include <cassert>
#include <cstdint>

int main() {
    const auto& ampere_backend = mini_runtime::arch::ampere::get_backend();
    const auto& blackwell_backend = mini_runtime::arch::blackwell::get_backend();
    mini_runtime::PushBuffer push(ampere_backend);
    assert(push.uses_backend(ampere_backend));
    assert(!push.uses_backend(blackwell_backend));
    auto error = push.semaphore_release(0x1234567887654321ULL,
                                        0xDEADBEEFu,
                                        mini_runtime::SemaphoreTimestamp::Enable);
    assert(mini_runtime::succeeded(error));
    assert(push.word_count() == 6);

    const uint32_t* words = push.data();
    assert(words[0] == 0x20050017u);
    assert(words[1] == 0x87654321u);
    assert(words[2] == 0x12345678u);
    assert(words[3] == 0xDEADBEEFu);
    assert(words[4] == 0u);
    assert(words[5] == 0x02000001u);

    push.clear();
    assert(push.word_count() == 0);

    const uint8_t bytes[] = {0x10u, 0x20u, 0x30u, 0x40u, 0x50u};
    error = push.inline_copy(0x1234u, 0x200000000ULL, bytes, sizeof(bytes));
    assert(mini_runtime::succeeded(error));
    assert(push.word_count() == 13);
    assert(push.data()[11] == 0x40302010u);
    assert(push.data()[12] == 0x00000050u);

    push.clear();
    error = push.copy_engine_copy(0x5678u,
                                  0x200000000ULL,
                                  0x300000000ULL,
                                  4096,
                                  false);
    assert(mini_runtime::succeeded(error));
    error = push.copy_engine_semaphore_release(0x400000000ULL, 7u);
    assert(mini_runtime::succeeded(error));
    assert(push.word_count() == 17);

    mini_runtime::PushBuffer blackwell_push(blackwell_backend);
    assert(blackwell_push.uses_backend(blackwell_backend));
    assert(!blackwell_push.uses_backend(ampere_backend));
    error = blackwell_push.semaphore_release(
        0x1234567887654321ULL,
        0xDEADBEEFu,
        mini_runtime::SemaphoreTimestamp::Enable);
    assert(mini_runtime::succeeded(error));
    assert(blackwell_push.word_count() == 6);

    blackwell_push.clear();
    error = blackwell_push.inline_copy(0x1234u,
                                       0x200000000ULL,
                                       bytes,
                                       sizeof(bytes));
    assert(mini_runtime::succeeded(error));
    assert(blackwell_push.word_count() == 13);
    assert(blackwell_push.data()[11] == 0x40302010u);
    assert(blackwell_push.data()[12] == 0x00000050u);

    blackwell_push.clear();
    error = blackwell_push.copy_engine_copy(0x5678u,
                                             0x200000000ULL,
                                             0x300000000ULL,
                                             4096u,
                                             false);
    assert(mini_runtime::succeeded(error));
    error = blackwell_push.copy_engine_semaphore_release(0x400000000ULL, 7u);
    assert(mini_runtime::succeeded(error));
    assert(blackwell_push.word_count() == 17);

    const uint32_t* blackwell_words = blackwell_push.data();
    assert(blackwell_words[0] == 0x20018000u);
    assert(blackwell_words[1] == 0x00005678u);
    assert(blackwell_words[2] == 0x20048100u);
    assert(blackwell_words[3] == 0x00000002u);
    assert(blackwell_words[4] == 0x00000000u);
    assert(blackwell_words[5] == 0x00000003u);
    assert(blackwell_words[6] == 0x00000000u);
    assert(blackwell_words[7] == 0x20018106u);
    assert(blackwell_words[8] == 0x00001000u);
    assert(blackwell_words[9] == 0x200180c0u);
    assert(blackwell_words[10] == 0x04000182u);
    assert(blackwell_words[11] == 0x20038090u);
    assert(blackwell_words[12] == 0x00000004u);
    assert(blackwell_words[13] == 0x00000000u);
    assert(blackwell_words[14] == 0x00000007u);
    assert(blackwell_words[15] == 0x200180c0u);
    assert(blackwell_words[16] == 0x0400000cu);
    return 0;
}

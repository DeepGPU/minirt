#include "src/arch/ampere_backend.h"
#include "src/arch/backend.h"
#include "src/arch/blackwell_backend.h"

#include <class/clc56f.h>
#include <class/clc7c0.h>
#include <class/clc761.h>
#include <class/clca6f.h>
#include <class/clcdc0.h>
#include <class/clcec0.h>

#include <cassert>
#include <cstdint>
#include <vector>

int main() {
    namespace arch = mini_runtime::arch;

    const arch::Backend* backend = nullptr;
    std::vector<uint32_t> classes = {
        AMPERE_CHANNEL_GPFIFO_A,
        AMPERE_COMPUTE_B,
        BLACKWELL_CHANNEL_GPFIFO_B,
        BLACKWELL_USERMODE_A,
        BLACKWELL_COMPUTE_B,
    };
    auto error = arch::select_backend_for_classes(classes, &backend);
    assert(mini_runtime::succeeded(error));
    assert(backend == &arch::blackwell::get_backend());
    assert(backend->architecture() == arch::GpuArchitecture::Blackwell);
    assert(backend->supports(arch::BackendCapability::Semaphore));
    assert(backend->supports(arch::BackendCapability::Compute));
    assert(backend->supports(arch::BackendCapability::Copy));
    assert(backend->max_inline_copy_bytes() == 8188u);
    assert(backend->uses_software_gp_get());

    uint32_t software_gp_get = 0u;
    for (uint32_t submission = 0; submission < 8192u; ++submission) {
        software_gp_get = submission % 4096u;
        assert(backend->read_gp_get(nullptr, &software_gp_get) == software_gp_get);
    }

    mini_runtime::arch::WordBuffer semaphore_words;
    error = backend->append_semaphore_release(semaphore_words,
                                              0x1234567887654321ULL,
                                              0xDEADBEEFu,
                                              true);
    assert(mini_runtime::succeeded(error));
    assert(semaphore_words.size() == 6);
    assert(semaphore_words[0] == 0x20050017u);
    assert(semaphore_words[1] == 0x87654321u);
    assert(semaphore_words[2] == 0x12345678u);
    assert(semaphore_words[3] == 0xDEADBEEFu);
    assert(semaphore_words[4] == 0u);
    assert(semaphore_words[5] == 0x02000001u);

    mini_runtime::arch::WordBuffer copy_words;
    error = backend->append_copy_engine_copy(copy_words,
                                             0x5678u,
                                             0x200000100ULL,
                                             0x300000200ULL,
                                             4096u,
                                             false);
    assert(mini_runtime::succeeded(error));
    const std::vector<uint32_t> expected_copy_words = {
        0x20018000u,
        0x00005678u,
        0x20048100u,
        0x00000002u,
        0x00000100u,
        0x00000003u,
        0x00000200u,
        0x20018106u,
        0x00001000u,
        0x200180c0u,
        0x04000182u,
    };
    assert(copy_words == expected_copy_words);

    mini_runtime::arch::WordBuffer flushed_copy_words;
    error = backend->append_copy_engine_copy(flushed_copy_words,
                                             0x5678u,
                                             0x200000100ULL,
                                             0x300000200ULL,
                                             4096u,
                                             true);
    assert(mini_runtime::succeeded(error));
    assert(flushed_copy_words.size() == 11);
    assert(flushed_copy_words[10] == 0x04000186u);

    mini_runtime::arch::WordBuffer copy_semaphore_words;
    error = backend->append_copy_engine_semaphore_release(
        copy_semaphore_words,
        0x400000321ULL,
        7u);
    assert(mini_runtime::succeeded(error));
    const std::vector<uint32_t> expected_copy_semaphore_words = {
        0x20038090u,
        0x00000004u,
        0x00000321u,
        0x00000007u,
        0x200180c0u,
        0x0400000cu,
    };
    assert(copy_semaphore_words == expected_copy_semaphore_words);

    classes = {BLACKWELL_COMPUTE_A};
    backend = nullptr;
    error = arch::select_backend_for_classes(classes, &backend);
    assert(mini_runtime::succeeded(error));
    assert(backend == &arch::blackwell::get_backend());

    classes = {AMPERE_CHANNEL_GPFIFO_A, AMPERE_COMPUTE_B};
    backend = nullptr;
    error = arch::select_backend_for_classes(classes, &backend);
    assert(mini_runtime::succeeded(error));
    assert(backend == &arch::ampere::get_backend());
    assert(backend->architecture() == arch::GpuArchitecture::Ampere);
    assert(backend->supports(arch::BackendCapability::Semaphore));
    assert(backend->supports(arch::BackendCapability::Compute));
    assert(backend->supports(arch::BackendCapability::Copy));
    assert(backend->max_inline_copy_bytes() == 8188u);
    assert(!backend->uses_software_gp_get());

    classes = {AMPERE_CHANNEL_GPFIFO_A};
    backend = nullptr;
    error = arch::select_backend_for_classes(classes, &backend);
    assert(error == mini_runtime::RuntimeError::NotSupported);
    assert(backend == nullptr);

    error = arch::select_backend_for_classes(classes, nullptr);
    assert(error == mini_runtime::RuntimeError::InvalidArgument);
    return 0;
}

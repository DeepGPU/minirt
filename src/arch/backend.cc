#include "src/arch/backend.h"

#include "src/arch/ampere_backend.h"
#include "src/arch/blackwell_backend.h"

#include <class/clc6c0.h>
#include <class/clc7c0.h>
#include <class/clcdc0.h>
#include <class/clcec0.h>

#include <algorithm>

namespace mini_runtime {
namespace arch {
namespace {

bool contains_class(const std::vector<uint32_t>& classes, uint32_t object_class) {
    return std::find(classes.begin(), classes.end(), object_class) != classes.end();
}

}

RuntimeError select_backend_for_classes(const std::vector<uint32_t>& classes,
                                        const Backend** backend) {
    if (backend == nullptr) {
        return RuntimeError::InvalidArgument;
    }
    *backend = nullptr;

    if (contains_class(classes, BLACKWELL_COMPUTE_B) ||
        contains_class(classes, BLACKWELL_COMPUTE_A)) {
        *backend = &blackwell::get_backend();
        return RuntimeError::Ok;
    }
    if (contains_class(classes, AMPERE_COMPUTE_B) ||
        contains_class(classes, AMPERE_COMPUTE_A)) {
        *backend = &ampere::get_backend();
        return RuntimeError::Ok;
    }
    return RuntimeError::NotSupported;
}

RuntimeError detect_backend(RmClient& client, const Backend** backend) {
    if (backend == nullptr) {
        return RuntimeError::InvalidArgument;
    }
    *backend = nullptr;

    std::vector<uint32_t> classes;
    RuntimeError error = client.get_supported_classes(&classes);
    if (!succeeded(error)) {
        return error;
    }
    return select_backend_for_classes(classes, backend);
}

}
}

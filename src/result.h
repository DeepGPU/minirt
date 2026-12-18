#pragma once

namespace mini_runtime {

enum class RuntimeError {
    Ok = 0,
    InvalidArgument,
    OsError,
    RmError,
    NoGpu,
    Timeout,
    NotInitialized,
    NotReady,
    NotSupported,
    InvalidImage,
    NotFound,
};

constexpr bool succeeded(RuntimeError error) {
    return error == RuntimeError::Ok;
}

const char* to_string(RuntimeError error);

}

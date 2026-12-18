#include "src/result.h"

namespace mini_runtime {

const char* to_string(RuntimeError error) {
    switch (error) {
        case RuntimeError::Ok:
            return "ok";
        case RuntimeError::InvalidArgument:
            return "invalid argument";
        case RuntimeError::OsError:
            return "os error";
        case RuntimeError::RmError:
            return "rm error";
        case RuntimeError::NoGpu:
            return "no gpu";
        case RuntimeError::Timeout:
            return "timeout";
        case RuntimeError::NotInitialized:
            return "not initialized";
        case RuntimeError::NotReady:
            return "not ready";
        case RuntimeError::NotSupported:
            return "not supported";
        case RuntimeError::InvalidImage:
            return "invalid kernel image";
        case RuntimeError::NotFound:
            return "not found";
    }
    return "unknown";
}

}

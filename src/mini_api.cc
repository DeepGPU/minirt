#include "include/mini_runtime/mini_api.h"

#include "src/result.h"
#include "src/runtime_manager.h"

#include <exception>

namespace {

using mini_runtime::CopyKind;
using mini_runtime::MiniRuntimeManager;
using mini_runtime::RuntimeError;
using mini_runtime::succeeded;

MiniError translate_error(RuntimeError error) {
    switch (error) {
        case RuntimeError::Ok:
            return MINI_SUCCESS;
        case RuntimeError::InvalidArgument:
            return MINI_ERROR_INVALID_VALUE;
        case RuntimeError::NoGpu:
            return MINI_ERROR_NO_DEVICE;
        case RuntimeError::NotInitialized:
            return MINI_ERROR_INITIALIZATION;
        case RuntimeError::NotReady:
            return MINI_ERROR_NOT_READY;
        case RuntimeError::NotSupported:
            return MINI_ERROR_NOT_SUPPORTED;
        case RuntimeError::InvalidImage:
            return MINI_ERROR_INVALID_IMAGE;
        case RuntimeError::NotFound:
            return MINI_ERROR_NOT_FOUND;
        case RuntimeError::OsError:
        case RuntimeError::RmError:
        case RuntimeError::Timeout:
            return MINI_ERROR_UNKNOWN;
    }
    return MINI_ERROR_UNKNOWN;
}

bool translate_copy_kind(MiniMemcpyKind kind, CopyKind* translated) {
    switch (kind) {
        case MINI_MEMCPY_HOST_TO_HOST:
            *translated = CopyKind::HostToHost;
            return true;
        case MINI_MEMCPY_HOST_TO_DEVICE:
            *translated = CopyKind::HostToDevice;
            return true;
        case MINI_MEMCPY_DEVICE_TO_HOST:
            *translated = CopyKind::DeviceToHost;
            return true;
        case MINI_MEMCPY_DEVICE_TO_DEVICE:
            *translated = CopyKind::DeviceToDevice;
            return true;
        case MINI_MEMCPY_DEFAULT:
            *translated = CopyKind::Default;
            return true;
    }
    return false;
}

template <typename Operation>
MiniError invoke(Operation operation) noexcept {
    try {
        return translate_error(operation());
    } catch (const std::bad_alloc&) {
        return MINI_ERROR_MEMORY_ALLOCATION;
    } catch (const std::exception&) {
        return MINI_ERROR_UNKNOWN;
    } catch (...) {
        return MINI_ERROR_UNKNOWN;
    }
}

}

extern "C" MiniError MiniInit(void) {
    return invoke([] { return MiniRuntimeManager::instance().initialize(); });
}

extern "C" MiniError MiniShutdown(void) {
    return invoke([] { return MiniRuntimeManager::instance().shutdown(); });
}

extern "C" MiniError MiniGetDeviceCount(int* count) {
    return invoke([count] { return MiniRuntimeManager::instance().get_device_count(count); });
}

extern "C" MiniError MiniGetDevice(int* device) {
    return invoke([device] { return MiniRuntimeManager::instance().get_device(device); });
}

extern "C" MiniError MiniSetDevice(int device) {
    return invoke([device] { return MiniRuntimeManager::instance().set_device(device); });
}

extern "C" MiniError MiniGetDeviceName(char* name, int length, int device) {
    if (name == nullptr || length <= 0 || device != 0) {
        return MINI_ERROR_INVALID_VALUE;
    }
    return invoke([name, length] {
        return MiniRuntimeManager::instance().get_device_name(name, length);
    });
}

extern "C" MiniError MiniMalloc(void** device_ptr, size_t size) {
    if (device_ptr == nullptr || size == 0) {
        return MINI_ERROR_INVALID_VALUE;
    }

    try {
        const RuntimeError error = MiniRuntimeManager::instance().alloc(device_ptr, size);
        return error == RuntimeError::RmError ? MINI_ERROR_MEMORY_ALLOCATION
                                              : translate_error(error);
    } catch (const std::bad_alloc&) {
        return MINI_ERROR_MEMORY_ALLOCATION;
    } catch (...) {
        return MINI_ERROR_UNKNOWN;
    }
}

extern "C" MiniError MiniMallocHost(void** host_ptr, size_t size) {
    if (host_ptr == nullptr || size == 0) {
        return MINI_ERROR_INVALID_VALUE;
    }
    return invoke([host_ptr, size] {
        return MiniRuntimeManager::instance().alloc_host(host_ptr, size);
    });
}

extern "C" MiniError MiniFreeHost(void* host_ptr) {
    return invoke([host_ptr] { return MiniRuntimeManager::instance().free_host(host_ptr); });
}

extern "C" MiniError MiniFree(void* device_ptr) {
    return invoke([device_ptr] { return MiniRuntimeManager::instance().free(device_ptr); });
}

extern "C" MiniError MiniMemcpy(void* dst,
                                const void* src,
                                size_t size,
                                MiniMemcpyKind kind) {
    CopyKind translated = CopyKind::Default;
    if (!translate_copy_kind(kind, &translated)) {
        return MINI_ERROR_INVALID_VALUE;
    }
    return invoke([dst, src, size, translated] {
        return MiniRuntimeManager::instance().copy(dst, src, size, translated);
    });
}

extern "C" MiniError MiniMemset(void* device_ptr, int value, size_t size) {
    return invoke([device_ptr, value, size] {
        return MiniRuntimeManager::instance().memset(device_ptr, value, size);
    });
}

extern "C" MiniError MiniDeviceSynchronize(void) {
    return invoke([] { return MiniRuntimeManager::instance().synchronize(); });
}

extern "C" MiniError MiniEventCreate(MiniEvent* event) {
    if (event == nullptr) {
        return MINI_ERROR_INVALID_VALUE;
    }
    *event = nullptr;

    try {
        void* handle = nullptr;
        const RuntimeError error = MiniRuntimeManager::instance().create_event(&handle);
        if (succeeded(error)) {
            *event = static_cast<MiniEvent>(handle);
        }
        return translate_error(error);
    } catch (const std::bad_alloc&) {
        return MINI_ERROR_MEMORY_ALLOCATION;
    } catch (...) {
        return MINI_ERROR_UNKNOWN;
    }
}

extern "C" MiniError MiniEventDestroy(MiniEvent event) {
    return invoke([event] {
        return MiniRuntimeManager::instance().destroy_event(event);
    });
}

extern "C" MiniError MiniEventRecord(MiniEvent event) {
    return invoke([event] {
        return MiniRuntimeManager::instance().record_event(event);
    });
}

extern "C" MiniError MiniEventQuery(MiniEvent event) {
    return invoke([event] {
        return MiniRuntimeManager::instance().query_event(event);
    });
}

extern "C" MiniError MiniEventSynchronize(MiniEvent event) {
    return invoke([event] {
        return MiniRuntimeManager::instance().synchronize_event(event);
    });
}

extern "C" MiniError MiniModuleLoadData(MiniModule* module, const void* image, size_t size) {
    if (module == nullptr) {
        return MINI_ERROR_INVALID_VALUE;
    }
    *module = nullptr;
    return invoke([module, image, size] {
        void* handle = nullptr;
        const RuntimeError error = MiniRuntimeManager::instance().load_module(image, size, &handle);
        *module = static_cast<MiniModule>(handle);
        return error;
    });
}

extern "C" MiniError MiniModuleUnload(MiniModule module) {
    return invoke([module] { return MiniRuntimeManager::instance().unload_module(module); });
}

extern "C" MiniError MiniModuleGetFunction(MiniFunction* function,
                                           MiniModule module,
                                           const char* name) {
    if (function == nullptr) {
        return MINI_ERROR_INVALID_VALUE;
    }
    *function = nullptr;
    return invoke([function, module, name] {
        void* handle = nullptr;
        const RuntimeError error =
            MiniRuntimeManager::instance().get_function(module, name, &handle);
        *function = static_cast<MiniFunction>(handle);
        return error;
    });
}

extern "C" MiniError MiniModuleGetGlobal(void** device_ptr,
                                         size_t* size,
                                         MiniModule module,
                                         const char* name) {
    return invoke([device_ptr, size, module, name] {
        uint64_t bytes = 0;
        const RuntimeError error =
            MiniRuntimeManager::instance().get_global(module, name, device_ptr, &bytes);
        if (succeeded(error) && size != nullptr) {
            *size = bytes;
        }
        return error;
    });
}

extern "C" MiniError MiniLaunchKernel(MiniFunction function,
                                      MiniDim3 grid,
                                      MiniDim3 block,
                                      void** args) {
    const mini_runtime::LaunchGeometry geometry{grid.x, grid.y, grid.z,
                                                block.x, block.y, block.z};
    return invoke([function, &geometry, args] {
        return MiniRuntimeManager::instance().launch_kernel(function, geometry, args);
    });
}

extern "C" const char* MiniGetErrorName(MiniError error) {
    switch (error) {
        case MINI_SUCCESS:
            return "MINI_SUCCESS";
        case MINI_ERROR_INVALID_VALUE:
            return "MINI_ERROR_INVALID_VALUE";
        case MINI_ERROR_MEMORY_ALLOCATION:
            return "MINI_ERROR_MEMORY_ALLOCATION";
        case MINI_ERROR_INITIALIZATION:
            return "MINI_ERROR_INITIALIZATION";
        case MINI_ERROR_NO_DEVICE:
            return "MINI_ERROR_NO_DEVICE";
        case MINI_ERROR_NOT_SUPPORTED:
            return "MINI_ERROR_NOT_SUPPORTED";
        case MINI_ERROR_NOT_READY:
            return "MINI_ERROR_NOT_READY";
        case MINI_ERROR_INVALID_IMAGE:
            return "MINI_ERROR_INVALID_IMAGE";
        case MINI_ERROR_NOT_FOUND:
            return "MINI_ERROR_NOT_FOUND";
        case MINI_ERROR_UNKNOWN:
            return "MINI_ERROR_UNKNOWN";
    }
    return "MINI_ERROR_UNKNOWN";
}

extern "C" const char* MiniGetErrorString(MiniError error) {
    switch (error) {
        case MINI_SUCCESS:
            return "success";
        case MINI_ERROR_INVALID_VALUE:
            return "invalid argument";
        case MINI_ERROR_MEMORY_ALLOCATION:
            return "memory allocation failed";
        case MINI_ERROR_INITIALIZATION:
            return "runtime initialization failed";
        case MINI_ERROR_NO_DEVICE:
            return "no supported device found";
        case MINI_ERROR_NOT_SUPPORTED:
            return "operation is not supported";
        case MINI_ERROR_NOT_READY:
            return "operation is not ready";
        case MINI_ERROR_INVALID_IMAGE:
            return "invalid kernel image";
        case MINI_ERROR_NOT_FOUND:
            return "named symbol not found";
        case MINI_ERROR_UNKNOWN:
            return "unknown runtime error";
    }
    return "unknown runtime error";
}

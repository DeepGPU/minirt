#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum MiniError {
    MINI_SUCCESS = 0,
    MINI_ERROR_INVALID_VALUE = 1,
    MINI_ERROR_MEMORY_ALLOCATION = 2,
    MINI_ERROR_INITIALIZATION = 3,
    MINI_ERROR_NO_DEVICE = 4,
    MINI_ERROR_NOT_SUPPORTED = 5,
    MINI_ERROR_NOT_READY = 6,
    MINI_ERROR_INVALID_IMAGE = 7,
    MINI_ERROR_NOT_FOUND = 8,
    MINI_ERROR_UNKNOWN = 999,
} MiniError;

typedef struct MiniEvent_st* MiniEvent;
typedef struct MiniModule_st* MiniModule;
typedef struct MiniFunction_st* MiniFunction;

typedef struct MiniDim3 {
    unsigned int x, y, z;
} MiniDim3;

typedef enum MiniMemcpyKind {
    MINI_MEMCPY_HOST_TO_HOST = 0,
    MINI_MEMCPY_HOST_TO_DEVICE = 1,
    MINI_MEMCPY_DEVICE_TO_HOST = 2,
    MINI_MEMCPY_DEVICE_TO_DEVICE = 3,
    MINI_MEMCPY_DEFAULT = 4,
} MiniMemcpyKind;

MiniError MiniInit(void);
MiniError MiniShutdown(void);

MiniError MiniGetDeviceCount(int* count);
MiniError MiniGetDevice(int* device);
MiniError MiniSetDevice(int device);
MiniError MiniGetDeviceName(char* name, int length, int device);

MiniError MiniMalloc(void** device_ptr, size_t size);
MiniError MiniMallocHost(void** host_ptr, size_t size);
MiniError MiniFreeHost(void* host_ptr);
MiniError MiniFree(void* device_ptr);
MiniError MiniMemcpy(void* dst, const void* src, size_t size, MiniMemcpyKind kind);
MiniError MiniMemset(void* device_ptr, int value, size_t size);
MiniError MiniDeviceSynchronize(void);

MiniError MiniEventCreate(MiniEvent* event);
MiniError MiniEventDestroy(MiniEvent event);
MiniError MiniEventRecord(MiniEvent event);
MiniError MiniEventQuery(MiniEvent event);
MiniError MiniEventSynchronize(MiniEvent event);

MiniError MiniModuleLoadData(MiniModule* module, const void* image, size_t size);
MiniError MiniModuleUnload(MiniModule module);
MiniError MiniModuleGetFunction(MiniFunction* function, MiniModule module, const char* name);
MiniError MiniModuleGetGlobal(void** device_ptr, size_t* size, MiniModule module, const char* name);
MiniError MiniLaunchKernel(MiniFunction function, MiniDim3 grid, MiniDim3 block, void** args);

const char* MiniGetErrorName(MiniError error);
const char* MiniGetErrorString(MiniError error);

#ifdef __cplusplus
}
#endif

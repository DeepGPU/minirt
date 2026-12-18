# CUDA Runtime Hook

This directory is an independently buildable compatibility layer that translates
selected CUDA Runtime symbols into the public `MiniXxx` API.

```text
CUDA application
    -> cudaXxx symbol
    -> libmini_cuda_hook.so
    -> MiniXxx C API
    -> MiniRuntimeManager
    -> MemoryManager / RmClient
```

## Standalone CMake build

```bash
cmake -S cuda_hook -B cuda_hook/build
cmake --build cuda_hook/build -j
cmake --build cuda_hook/build --target probe
```

The standalone build consumes mini_runtime sources from the parent directory.

## Bazel build

The default build uses the minimal ABI header:

```bash
bazel build //cuda_hook:libmini_cuda_hook.so //cuda_hook:cuda_hook_probe
LD_PRELOAD="$PWD/bazel-bin/cuda_hook/libmini_cuda_hook.so" \
    "$PWD/bazel-bin/cuda_hook/cuda_hook_probe"
```

The Bazel target stays independent of a machine-specific CUDA Toolkit.

## Coverage

Synchronous allocation, free, copy, memset, device selection, synchronization, reset,
error, and basic Event APIs are forwarded. Event create, destroy, record, query, and
synchronize are supported on the null/default stream. Event elapsed time is exported
but returns `cudaErrorNotSupported`. Legacy and per-thread-default-stream names are
exported for synchronous copy, memset, and Event record. Async allocation, copy, and
memset symbols are exported but return `cudaErrorNotSupported`.

Streams, Event timing/cross-stream waits, device properties, modules, and kernel launch
are not implemented.

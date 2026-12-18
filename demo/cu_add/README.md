# Driver-API add operator on mini_runtime

The same unmodified binary is run twice — once on the stock `libcuda`,
once on mini_runtime — and the results are compared.

```text
cu_add_demo (ELF, DT_NEEDED libcuda.so.1)
      |
      +-- no LD_PRELOAD ------> libcuda.so.595.99.02 --> nvidia.ko   (reference)
      |
      +-- LD_PRELOAD=libmini_cu_hook.so    (cuXXX -> MiniXXX translation only)
                 |
                 +-- mini_api / MiniRuntimeManager       (src/)
                       +-- cubin_loader   (.text / .nv.info / .nv.constantN / relocations)
                       +-- launch_image   (constant banks + QMD 5.0)
                       +-- RmClient / MemoryManager / Channel / PushBuffer --> nvidia.ko
```

## Files

| File | Role |
| --- | --- |
| `../kernels/add_scalar.cu` | the operator: `out = a + b + g_add_scalar_bias` |
| `cu_add_demo.cc` | Driver-API-only host program |
| `cu_abi.h` | minimal `cuda.h` subset so the demo builds without a CUDA Toolkit |
| `cu_driver_hook.cc` | the `cuXXX` entry points, each translated onto a `MiniXXX` call |
| `../../src/cubin_loader.{h,cc}` | runtime cubin reader, the work `cuModuleLoadData` does |
| `../../test/cubin_loader_test.cc` | checks the reader against the offline generator's output |
| `testdata/add_scalar_sm120.cubin` | prebuilt sm_120 cubin, SHA-256 `4af83b6a…1de178` |

## How the program is written

```c
cuInit(0);
cuDeviceGet(&device, 0);
cuCtxCreate(&context, 0, device);
cuModuleLoadData(&module, cubin_bytes);           // a real cubin, read at run time
cuModuleGetFunction(&function, module, "add_scalar");
cuModuleGetGlobal(&bias_ptr, &bias_size, module, "g_add_scalar_bias");
cuMemcpyHtoD(bias_ptr, &bias, sizeof(bias));      // set the device global
cuMemAlloc(&output, sizeof(int));
void* params[] = {&a, &b, &output};
cuLaunchKernel(function, 1,1,1, 1,1,1, 0, NULL, params, NULL);
cuCtxSynchronize();
cuMemcpyDtoH(&result, output, sizeof(result));
```

## How it runs

```bash
bazel build //demo:cu_add_demo //demo:libmini_cu_hook.so

# A: stock libcuda
./bazel-bin/demo/cu_add_demo demo/cu_add/testdata/add_scalar_sm120.cubin 3 4 5

# B: mini_runtime
LD_PRELOAD="$PWD/bazel-bin/demo/libmini_cu_hook.so" \
    ./bazel-bin/demo/cu_add_demo demo/cu_add/testdata/add_scalar_sm120.cubin 3 4 5

# add MINI_CU_HOOK_VERBOSE=1 to trace the hook's stage boundaries
```

## What the hook implements

The hook holds no GPU state of its own; `MiniRuntimeManager` does the work.
`cuInit` and `cuCtxCreate` still split along the boundary the paper
reconstructs, because the runtime opens the device (`MiniGetDeviceCount`)
separately from creating the context (`MiniInit`):

- `cuInit` opens `/dev/nvidiactl` and `/dev/nvidia0`, creates the RM client,
  device and subdevice, selects the architecture backend from the RM class
  list, and queries SM version and topology. No VA space, channel or memory.
- `cuCtxCreate` creates the VA space, allocates and maps GPFIFO, pushbuffer,
  USERD, error notifier, software GPGet, completion and staging memory,
  then creates TSG, channel and engine objects, takes the work submit token,
  maps the doorbell page and schedules the channel. Shader local memory is
  allocated by the first kernel launch.

The remaining entry points:

| Entry point | `MiniXXX` call | What the runtime does |
| --- | --- | --- |
| `cuModuleLoadData` | `MiniModuleLoadData` | parses the cubin, allocates code/constant/global/QMD buffers, uploads code and `.nv.global.init` |
| `cuModuleGetFunction` | `MiniModuleGetFunction` | looks the kernel up by name |
| `cuModuleGetGlobal` | `MiniModuleGetGlobal` | returns the GPU VA of a `.nv.global.init` symbol |
| `cuMemAlloc` / `cuMemFree` | `MiniMalloc` / `MiniFree` | `MemoryManager`; the device pointer is the GPU VA |
| `cuMemcpyHtoD` | `MiniMemcpy` | compute inline DMA, copy engine |
| `cuMemcpyDtoH` | `MiniMemcpy` | copy engine |
| `cuLaunchKernel` | `MiniLaunchKernel` | marshals parameters into the cbank layout the cubin reports, builds a QMD 5.0, uploads constants and QMD, emits `SEND_PCAS_A`/`SEND_SIGNALING_PCAS2_B`, waits on the QMD release semaphore |
| `cuCtxSynchronize` | `MiniDeviceSynchronize` | every submission already waits |

## Verified on 2026-10-17

RTX 5060 (Blackwell, sm_120), `nvidia.ko` 595.84, `libcuda` 595.99.02.

Both paths agree on every input tried:

| a, b, bias | libcuda | mini_runtime |
| --- | --- | --- |
| 3, 4, 5 | 12 | 12 |
| -7, 2, 5 | 0 | 0 |
| 0, 0, 0 | 0 | 0 |
| 19, -4, -8 | 7 | 7 |
| 123456, 654321, 17 | 777794 | 777794 |
| 100, -200, 300 | 200 | 200 |
| 2147483637, 4, 5 | 2147483646 | 2147483646 |
| -2147483638, -4, -5 | -2147483647 | -2147483647 |

## Regenerating the cubin

```bash
T=/tmp/mini-runtime-blackwell-add/cuda-12.8.1
python3 -I demo/kernels/compile_cubin.py \
    --nvrtc "$T/lib/libnvrtc.so.12.8.93" \
    --source demo/kernels/add_scalar.cu \
    --arch sm_120 --output demo/cu_add/testdata/add_scalar_sm120.cubin
```

NVRTC 12.8.93 reproduces the checked-in cubin byte for byte, so the chain from
`.cu` source through cubin, runtime load, QMD and GPU result is reproducible.

## Limits

This is a single-kernel path, not a general CUDA loader.

- Blackwell sm_120 only; on other architectures `cuLaunchKernel` returns
  `CUDA_ERROR_NOT_SUPPORTED`.
- One kernel per module: `cuModuleLoadData` takes the image's first kernel.
  A general loader would enumerate `.nv.info.*`.
- No streams, no dynamic shared memory, no `extra`-style parameter packing, no
  texture or surface state, no PTX JIT — a cubin is required.
- Every submission is synchronous, and there is one channel. A launch timeout
  surfaces as `CUDA_ERROR_UNKNOWN`, because the C API has no timeout code.
- Only the `R_CUDA_64` constant-bank
  relocation that places a global's address is handled.
- The QMD's shared-memory size, local-memory-per-thread and the driver
  constant-bank prefix are still the values fixed for this kernel, not values
  derived from the cubin.

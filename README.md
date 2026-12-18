# mini_runtime

mini_runtime 是一个面向 Linux 的轻量级 NVIDIA GPU 用户态运行时示例。它直接调用 `nvidia.ko` 公开的 ioctl 接口，通过 Mini API 提供显存分配、数据复制、事件记录和计算任务提交等功能。在 Blackwell SM 120 上，可以通过 Mini API 或 CUDA Driver API 转发层运行 `add_scalar` 加法算子。

## 快速开始

在仓库根目录执行以下命令。构建需要 Bazel 和支持 C++17 的编译器。加法示例使用仓库自带的 cubin 和 RM 头文件，运行需要能访问 `/dev/nvidiactl` 和对应 GPU 设备节点。

```bash
bazel build //demo:rm_add_demo
./bazel-bin/demo/rm_add_demo
```

这个示例在 Blackwell SM 120 上加载 `add_scalar` kernel，设置设备全局变量 `bias`，传入两个整数，再把 GPU 计算的结果复制回主机核对。默认输入在 RTX 5060（驱动 595.84）上的输出包含：

```text
[PASS] #1 a=3 b=4 bias=5 -> 12
[SUCCESS] 1 GPU kernel launches verified
```

可以改变输入，也可以在同一命令通道上连续提交 320 次，验证提交队列回绕后结果仍然正确：

```bash
./bazel-bin/demo/rm_add_demo --a -7 --b 2 --bias 5
./bazel-bin/demo/rm_add_demo --self-test --repeat 40
```

## API 与硬件范围

公共接口见 [mini_api.h](include/mini_runtime/mini_api.h)。Bazel 应用可依赖 `//:mini_runtime_api`，并包含 `mini_runtime/mini_api.h`。

| 功能 | 主要接口 |
| --- | --- |
| 初始化与设备查询 | `MiniInit`、`MiniGetDeviceCount`、`MiniGetDeviceName`、`MiniShutdown` |
| 显存与数据传输 | `MiniMalloc`、`MiniFree`、`MiniMemcpy`、`MiniMemset` |
| 事件与同步 | `MiniEventRecord`、`MiniEventQuery`、`MiniEventSynchronize`、`MiniDeviceSynchronize` |
| 模块与计算 | `MiniModuleLoadData`、`MiniModuleGetFunction`、`MiniModuleGetGlobal`、`MiniLaunchKernel` |

仓库包含 Ampere 和 Blackwell 后端。公共 API 的 kernel 启动路径当前支持 Blackwell SM 120，每个模块加载一个包含单个 kernel 的 cubin。`MiniLaunchKernel` 同步返回，调用方可通过返回的 `MiniError` 检查执行结果。

## 完整构建与测试

```bash
bazel build //...
bazel test //...
python3 demo/kernels/gen_add_scalar_header_test.py
```

Bazel 测试覆盖后端命令编码、push buffer、cubin 解析、启动数据和公共 API。Python 测试检查 kernel 头文件生成器。全量构建中的 `//demo:cu_add_demo` 需要链接系统 `libcuda`；上面的 `//demo:rm_add_demo` 可单独构建。

## 示例与文档

- [Mini API 加法示例](demo/README.md) 展示如何加载 cubin、运行 `add_scalar` 并验证结果。
- [CUDA Driver API 加法示例](demo/cu_add/README.md) 对比同一程序在系统 `libcuda` 和 mini_runtime 上的运行结果。
- [CUDA Runtime hook](cuda_hook/README.md) 将部分 CUDA Runtime 调用转发到 mini_runtime。
- [内存复制](app/memcpy_demo.cc) 和 [事件同步](app/event_demo.cc) 展示公共 C API 的用法。

# RM scalar-add demo

`//demo:rm_add_demo` 已在 **RTX 5060（Blackwell，sm_120）** 上跑通。
算子为 `out = a + b + g_add_scalar_bias`，默认结果 `3 + 4 + 5 = 12`。

当前 Blackwell 路径只调用 `MiniXxx` 公共 API（`include/mini_runtime/mini_api.h`），
kernel 在运行时从 cubin 加载：

```c
MiniModuleLoadData(&module, cubin, size);                 // src/cubin_loader.cc 解析 cubin
MiniModuleGetFunction(&function, module, "add_scalar");
MiniModuleGetGlobal(&bias, &bias_size, module, "g_add_scalar_bias");
MiniMemcpy(bias, &value, sizeof(value), MINI_MEMCPY_HOST_TO_DEVICE);
MiniLaunchKernel(function, grid, block, args);            // 同步：返回时 grid 已完成
```

框架内的分工：

| 组件 | 职责 |
| --- | --- |
| `src/cubin_loader.{h,cc}` | 读取 `.text`、`.nv.info`、`.nv.constantN`、`.nv.global.init` 和 `R_CUDA_64` 重定位 |
| `src/gpu_info.{h,cc}` | 查询 SM 版本和 LITTER 拓扑 |
| `src/launch_image.{h,cc}` | 纯 CPU：按架构生成 constant bank 和 QMD，计算 local memory 大小 |
| `src/arch/blackwell_launch.cc` | QMD 5.0（sm_120） |
| `src/runtime_manager.cc` | module 表、参数编组、上传、提交、等待 QMD 完成信号 |

每个 module 只含一个 kernel，只支持 Blackwell sm_120，
其他架构的 `MiniLaunchKernel` 返回 `MINI_ERROR_NOT_SUPPORTED`。

## 构建和运行

```bash
bazel build //demo:rm_add_demo
./bazel-bin/demo/rm_add_demo
./bazel-bin/demo/rm_add_demo --a -7 --b 2 --bias 5
./bazel-bin/demo/rm_add_demo --self-test --repeat 40
./bazel-bin/demo/rm_add_demo --cubin /path/to/add_scalar_sm120.cubin
```

不需要安装 CUDA Toolkit，也不链接 `libcuda`、`libcudart` 或 NVML。

成功输出示例：

```text
[INFO] device=mini_runtime blackwell (SASS 0xa4) bias=0x... output=0x...
[PASS] #1 a=3 b=4 bias=5 -> 12
[SUCCESS] 1 GPU kernel launches verified
```

`--self-test` 每轮执行 8 组输入；`--repeat 40` 在同一个 channel 上执行 320 次，
会越过 256 项 GPFIFO 的回绕点。每次都更新参数、输出哨兵、设备全局变量和 QMD
完成 payload。命令行拒绝会使源算子的任一步 signed int 加法溢出的输入。

## sm_120 内核

生成步骤使用 NVIDIA CUDA 12.8.1 redistributable 中的 NVRTC **12.8.93**。
工具归档来自 [NVIDIA 12.8.1 清单](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.1.json)，
下载时按清单 SHA-256 校验。归档摘要：

```text
992f5e4d95cb499f41e442245efa877dbd60c711451afe680a26700d61eb3843  cuda_nvrtc-linux-x86_64-12.8.93-archive.tar.xz
```

普通 Bazel 构建不会自动重编译 `.cu`。

```text
7df02a44dd9e17ed80ec302f767a8e5d7f94afbe008cbe4257928af222f781b8  kernels/add_scalar.cu
4af83b6a5fc3448fbf245787cb2d92076db62f8a7d1f4740083b35c4a01de178  add_scalar_sm120.cubin
```

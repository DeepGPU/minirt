load("@rules_cc//cc:defs.bzl", "cc_binary")

exports_files(["cu_add/testdata/add_scalar_sm120.cubin"])

cc_binary(
    name = "rm_add_demo",
    srcs = ["rm_add_demo.cc"],
    copts = ["-std=c++17", "-Wall"],
    data = ["cu_add/testdata/add_scalar_sm120.cubin"],
    deps = ["//:mini_runtime_api"],
)

cc_binary(
    name = "rm_add_ampere_demo",
    srcs = [
        "rm_add_ampere_demo.cc",
        "generated/add_scalar_sm86.inc",
        "include/clc7c0qmd.h",
    ],
    copts = [
        "-std=c++17",
        "-Wall",
    ],
    deps = ["//:nvidia_sdk_headers"],
)

cc_binary(
    name = "libmini_cu_hook.so",
    srcs = ["cu_add/cu_driver_hook.cc", "cu_add/cu_abi.h"],
    copts = ["-std=c++17", "-Wall"],
    linkshared = True,
    deps = ["//:mini_runtime_api"],
)

cc_binary(
    name = "cu_add_demo",
    srcs = ["cu_add/cu_add_demo.cc", "cu_add/cu_abi.h"],
    copts = ["-std=c++17", "-Wall"],
    data = ["cu_add/testdata/add_scalar_sm120.cubin"],
    linkopts = ["-lcuda"],
)

cc_binary(
    name = "cu_bench",
    srcs = ["cu_bench/cu_bench.cc", "cu_add/cu_abi.h"],
    copts = ["-std=c++17", "-Wall"],
    data = ["cu_add/testdata/add_scalar_sm120.cubin"],
    linkopts = ["-lcuda"],
)

cc_binary(
    name = "fb_info",
    srcs = ["cu_bench/fb_info.cc"],
    copts = ["-std=c++17", "-Wall"],
    deps = ["//:mini_runtime"],
)

cc_binary(
    name = "ioctl_count",
    srcs = ["cu_bench/ioctl_count.cc"],
    copts = ["-std=c++17", "-Wall"],
)

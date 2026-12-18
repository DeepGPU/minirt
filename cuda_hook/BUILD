load("@rules_cc//cc:defs.bzl", "cc_binary")

package(default_visibility = ["//visibility:public"])

COMMON_COPTS = [
    "-std=c++17",
    "-Wall",
]

cc_binary(
    name = "libmini_cuda_hook.so",
    srcs = [
        "cuda_runtime_hook.cc",
        "include/cuda_abi.h",
    ],
    includes = ["include"],
    deps = ["//:mini_runtime_api"],
    copts = COMMON_COPTS,
    linkopts = ["-Wl,--exclude-libs,ALL"],
    linkshared = True,
    linkstatic = True,
)

cc_binary(
    name = "cuda_hook_probe",
    srcs = [
        "cuda_hook_probe.cc",
        "include/cuda_abi.h",
    ],
    includes = ["include"],
    copts = COMMON_COPTS,
    linkopts = ["-ldl"],
)

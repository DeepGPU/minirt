load("@rules_cc//cc:defs.bzl", "cc_binary", "cc_library", "cc_test")

package(default_visibility = ["//visibility:public"])

COMMON_COPTS = [
    "-std=c++17",
    "-Wall",
]

cc_library(
    name = "nvidia_sdk_headers",
    hdrs = glob(["third_party/sdk_update/nvidia/inc/**/*.h"]),
    includes = [
        "third_party/sdk_update/nvidia/inc",
        "third_party/sdk_update/nvidia/inc/class",
        "third_party/sdk_update/nvidia/inc/ctrl",
    ],
)

cc_library(
    name = "mini_runtime",
    srcs = glob(
        ["src/*.cc"],
        exclude = [
            "src/mini_api.cc",
            "src/runtime_manager.cc",
        ],
    ) + glob(["src/arch/*.cc"], allow_empty = True),
    hdrs = glob(
        ["src/*.h"],
        exclude = ["src/runtime_manager.h"],
    ) + glob(["src/arch/*.h"], allow_empty = True),
    includes = ["include"],
    deps = [":nvidia_sdk_headers"],
    copts = COMMON_COPTS,
    linkopts = ["-ldl", "-lpthread"],
)

cc_library(
    name = "mini_runtime_api",
    srcs = [
        "src/mini_api.cc",
        "src/runtime_manager.cc",
    ],
    hdrs = [
        "include/mini_runtime/mini_api.h",
        "src/runtime_manager.h",
    ],
    includes = ["include"],
    deps = [":mini_runtime"],
    copts = COMMON_COPTS,
)

cc_binary(
    name = "semaphore_release_demo",
    srcs = ["app/semaphore_release_demo.cc"],
    deps = [":mini_runtime"],
    copts = COMMON_COPTS,
    linkopts = ["-ldl", "-lpthread"],
)

cc_binary(
    name = "memcpy_demo",
    srcs = ["app/memcpy_demo.cc"],
    deps = [":mini_runtime_api"],
    copts = COMMON_COPTS,
)

cc_binary(
    name = "memcpy_benchmark",
    srcs = ["app/memcpy_benchmark.cc"],
    deps = [":mini_runtime_api"],
    copts = COMMON_COPTS,
)

cc_binary(
    name = "event_demo",
    srcs = ["app/event_demo.cc"],
    deps = [":mini_runtime_api"],
    copts = COMMON_COPTS,
)

cc_test(
    name = "push_buffer_test",
    srcs = ["test/push_buffer_test.cc"],
    deps = [":mini_runtime"],
    copts = COMMON_COPTS,
)

cc_test(
    name = "ampere_backend_test",
    srcs = ["test/ampere_backend_test.cc"],
    deps = [":mini_runtime"],
    copts = COMMON_COPTS,
)

cc_test(
    name = "backend_test",
    srcs = ["test/backend_test.cc"],
    deps = [":mini_runtime"],
    copts = COMMON_COPTS,
)

cc_test(
    name = "blackwell_backend_test",
    srcs = ["test/blackwell_backend_test.cc"],
    deps = [":mini_runtime"],
    copts = COMMON_COPTS,
)

cc_test(
    name = "cubin_loader_test",
    srcs = ["test/cubin_loader_test.cc"],
    data = ["//demo:cu_add/testdata/add_scalar_sm120.cubin"],
    deps = [":mini_runtime"],
    copts = COMMON_COPTS,
)

cc_test(
    name = "launch_image_test",
    srcs = ["test/launch_image_test.cc"],
    data = ["//demo:cu_add/testdata/add_scalar_sm120.cubin"],
    deps = [":mini_runtime"],
    copts = COMMON_COPTS,
)

cc_test(
    name = "mini_api_test",
    srcs = ["test/mini_api_test.cc"],
    deps = [":mini_runtime_api"],
    copts = COMMON_COPTS,
)

cmake_minimum_required(VERSION 3.16)

project(mini_cuda_hook LANGUAGES CXX)

get_filename_component(MINI_RUNTIME_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

file(GLOB MINI_RUNTIME_SOURCES CONFIGURE_DEPENDS
    "${MINI_RUNTIME_ROOT}/src/*.cc"
    "${MINI_RUNTIME_ROOT}/src/arch/*.cc"
)

add_library(mini_cuda_hook SHARED
    cuda_runtime_hook.cc
    ${MINI_RUNTIME_SOURCES}
)

target_compile_features(mini_cuda_hook PRIVATE cxx_std_17)
target_compile_options(mini_cuda_hook PRIVATE -Wall -Wextra -Wpedantic)
target_include_directories(mini_cuda_hook PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/include"
    "${MINI_RUNTIME_ROOT}"
    "${MINI_RUNTIME_ROOT}/include"
    "${MINI_RUNTIME_ROOT}/third_party/sdk_update/nvidia/inc"
    "${MINI_RUNTIME_ROOT}/third_party/sdk_update/nvidia/inc/class"
    "${MINI_RUNTIME_ROOT}/third_party/sdk_update/nvidia/inc/ctrl"
)
target_link_libraries(mini_cuda_hook PRIVATE dl pthread)

set_target_properties(mini_cuda_hook PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
)

add_executable(cuda_hook_probe cuda_hook_probe.cc)
target_compile_features(cuda_hook_probe PRIVATE cxx_std_17)
target_compile_options(cuda_hook_probe PRIVATE -Wall -Wextra -Wpedantic)
target_include_directories(cuda_hook_probe PRIVATE "${CMAKE_CURRENT_LIST_DIR}/include")
target_link_libraries(cuda_hook_probe PRIVATE dl)

add_custom_target(probe
    COMMAND ${CMAKE_COMMAND} -E env
        "LD_PRELOAD=$<TARGET_FILE:mini_cuda_hook>"
        "$<TARGET_FILE:cuda_hook_probe>"
    DEPENDS mini_cuda_hook cuda_hook_probe
    USES_TERMINAL
)

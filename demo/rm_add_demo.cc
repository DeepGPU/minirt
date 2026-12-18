#include "mini_runtime/mini_api.h"

#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

namespace {

bool check(MiniError error, const char* operation) {
    if (error == MINI_SUCCESS) return true;
    std::fprintf(stderr, "[FAIL] %s: %s\n", operation, MiniGetErrorName(error));
    return false;
}

struct TestCase { int32_t a, b, bias; };
struct Options {
    const char* cubin = "demo/cu_add/testdata/add_scalar_sm120.cubin";
    TestCase inputs{3, 4, 5};
    uint32_t repeat = 1;
    bool self_test = false;
};

void usage(const char* program) {
    std::printf("Usage: %s [--cubin PATH] [--a INT] [--b INT] [--bias INT] [--repeat 1..10000] [--self-test]\n"
                "Runs out = a + b + device_global_bias from an sm_120 cubin.\n"
                "--self-test adds varied inputs and changes the global on the same channel.\n", program);
}

bool parse_options(int argc, char** argv, Options* options) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--self-test") == 0) { options->self_test = true; continue; }
        const char* option = argv[i];
        if (i + 1 >= argc) return false;
        const char* value = argv[++i];
        if (std::strcmp(option, "--cubin") == 0) { options->cubin = value; continue; }
        int32_t number = 0;
        const auto parsed = std::from_chars(value, value + std::strlen(value), number);
        if (parsed.ec != std::errc{} || *parsed.ptr != '\0') return false;
        if (std::strcmp(option, "--a") == 0) options->inputs.a = number;
        else if (std::strcmp(option, "--b") == 0) options->inputs.b = number;
        else if (std::strcmp(option, "--bias") == 0) options->inputs.bias = number;
        else if (std::strcmp(option, "--repeat") == 0 && number > 0 && number <= 10000)
            options->repeat = static_cast<uint32_t>(number);
        else return false;
    }
    const int64_t partial = int64_t(options->inputs.a) + options->inputs.b;
    const int64_t total = partial + options->inputs.bias;
    return partial >= INT32_MIN && partial <= INT32_MAX && total >= INT32_MIN && total <= INT32_MAX;
}

bool run_case(const TestCase& inputs, uint32_t iteration, MiniFunction function,
              void* bias, void* output) {
    const int32_t expected = inputs.a + inputs.b + inputs.bias;
    const int32_t sentinel = expected ^ 0x5a5a5a5a;
    int32_t a = inputs.a, b = inputs.b;
    void* args[] = {&a, &b, &output};
    if (!check(MiniMemcpy(bias, &inputs.bias, sizeof(inputs.bias), MINI_MEMCPY_HOST_TO_DEVICE), "write bias") ||
        !check(MiniMemcpy(output, &sentinel, sizeof(sentinel), MINI_MEMCPY_HOST_TO_DEVICE), "write sentinel") ||
        !check(MiniLaunchKernel(function, {1, 1, 1}, {1, 1, 1}, args), "launch kernel")) return false;
    int32_t actual = 0;
    if (!check(MiniMemcpy(&actual, output, sizeof(actual), MINI_MEMCPY_DEVICE_TO_HOST), "read output")) return false;
    if (actual != expected) {
        std::fprintf(stderr, "[FAIL] a=%d b=%d bias=%d output=%d expected=%d\n", inputs.a, inputs.b, inputs.bias, actual, expected);
        return false;
    }
    std::printf("[PASS] #%u a=%d b=%d bias=%d -> %d\n", iteration, inputs.a, inputs.b, inputs.bias, actual);
    return true;
}

int run(const Options& options) {
    std::ifstream file(options.cubin, std::ios::binary);
    const std::vector<char> cubin{std::istreambuf_iterator<char>(file), {}};
    if (cubin.empty()) {
        std::fprintf(stderr, "[FAIL] cannot read %s\n", options.cubin);
        return 1;
    }

    char name[128] = {};
    MiniModule module = nullptr;
    MiniFunction function = nullptr;
    void* bias = nullptr;
    size_t bias_size = 0;
    void* output = nullptr;
    if (!check(MiniInit(), "initialize runtime") ||
        !check(MiniGetDeviceName(name, sizeof(name), 0), "query device") ||
        !check(MiniModuleLoadData(&module, cubin.data(), cubin.size()), "load cubin") ||
        !check(MiniModuleGetFunction(&function, module, "add_scalar"), "find add_scalar") ||
        !check(MiniModuleGetGlobal(&bias, &bias_size, module, "g_add_scalar_bias"), "find g_add_scalar_bias") ||
        !check(MiniMalloc(&output, sizeof(int32_t)), "allocate output")) return 1;
    if (bias_size != sizeof(int32_t)) {
        std::fprintf(stderr, "[FAIL] unexpected global size %zu\n", bias_size);
        return 1;
    }
    std::printf("[INFO] device=%s bias=%p output=%p\n", name, bias, output);

    std::vector<TestCase> cases{options.inputs};
    if (options.self_test) {
        const TestCase extra[] = {{-7, 2, 5}, {0, 0, 0}, {19, -4, -8},
                                  {123456, 654321, 17}, {INT32_MAX - 10, 4, 5},
                                  {INT32_MIN + 10, -4, -5}, {3, 4, 99}};
        cases.insert(cases.end(), std::begin(extra), std::end(extra));
    }
    uint32_t iteration = 0;
    for (uint32_t repeat = 0; repeat < options.repeat; ++repeat)
        for (const auto& inputs : cases)
            if (!run_case(inputs, ++iteration, function, bias, output)) return 1;

    if (!check(MiniFree(output), "free output") ||
        !check(MiniModuleUnload(module), "unload module") ||
        !check(MiniShutdown(), "shut down runtime")) return 1;
    std::printf("[SUCCESS] %u GPU kernel launches verified\n", iteration);
    return 0;
}

}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc == 2 && std::strcmp(argv[1], "--help") == 0) { usage(argv[0]); return 0; }
    Options options;
    if (!parse_options(argc, argv, &options)) { usage(argv[0]); return 2; }
    return run(options);
}

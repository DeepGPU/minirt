__device__ volatile int g_add_scalar_bias = 5;

extern "C" __global__ void add_scalar(int a, int b, int* out) {
    if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 &&
        threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        *out = a + b + g_add_scalar_bias;
    }
}

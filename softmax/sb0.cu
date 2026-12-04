#include <cuda_runtime.h>
// cpu神人版，naive过头了
__global__ void softmax_kernel(const float *input, float *output, int N)
{
    float max_val = input[0]; // 题目保证 N >= 1
    for (int i = 1; i < N; ++i)
    {
        max_val = fmaxf(max_val, input[i]);
    }

    float sum = 0.0f;
    for (int i = 0; i < N; ++i)
    {
        sum += expf(input[i] - max_val);
    }
    for (int i = 0; i < N; ++i)
    {
        output[i] = expf(input[i] - max_val) / sum;
    }
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float *input, float *output, int N)
{
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    softmax_kernel<<<1, 1>>>(input, output, N);
    cudaDeviceSynchronize();
}

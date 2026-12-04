#include <cuda_runtime.h>
// block reduce版
__global__ void softmax_kernel(const float *input, float *output, int N)
{
    int tid = threadIdx.x;
    float sum = 0.0f;
    __shared__ float smem[256 * 2];
    float tmax = -INFINITY / 3;
    for (int idx = tid; idx < N; idx += blockDim.x)
    {
        float pmax = tmax;
        tmax = fmaxf(tmax, input[idx]);
        sum = sum * expf(pmax - tmax) + expf(input[idx] - tmax);
    }
    smem[tid] = tmax;
    smem[tid + blockDim.x] = sum;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1)
    {
        if (tid < offset)
        {
            float m1 = smem[tid];
            float m2 = smem[tid + offset];
            float m = fmaxf(m1, m2);

            smem[tid] = m;

            if (m != -INFINITY)
            {
                smem[tid + blockDim.x] =
                    smem[tid + blockDim.x] * expf(m1 - m) + smem[tid + offset + blockDim.x] * expf(m2 - m);
            }
        }
        __syncthreads();
    }
    tmax = smem[0];
    sum = smem[blockDim.x];
    for (int idx = tid; idx < N; idx += blockDim.x)
    {
        output[idx] = expf(input[idx] - tmax) / sum;
    }
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float *input, float *output, int N)
{
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    softmax_kernel<<<1, 256>>>(input, output, N);
    cudaDeviceSynchronize();
}

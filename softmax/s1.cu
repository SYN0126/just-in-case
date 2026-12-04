#include <cuda_runtime.h>
// 灵光一闪得warp reduce
__device__ __forceinline__ void warp_reduce(float &m, float &l)
{
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        float nm = __shfl_down_sync(0xffffffff, m, offset);
        float ns = __shfl_down_sync(0xffffffff, l, offset);
        float oldm = m;
        m = fmaxf(nm, m);
        if (m != -INFINITY)
        {
            l = l * expf(oldm - m) + ns * expf(nm - m);
        }
    }
}
__global__ void softmax_kernel(const float *input, float *output, int N)
{
    int tid = threadIdx.x;
    int lane = tid % 32, wid = tid / 32;
    __shared__ float smem[8 * 2];
    float tmax, sum;
    for (int base = 0; base < N; base += blockDim.x)
    {
        int idx = base + tid;
        if (idx % blockDim.x == 0 && idx != 0)
        {
            float oldm = tmax;
            tmax = max(tmax, input[idx]);
            sum = sum * expf(oldm - tmax) + expf(input[idx] - tmax);
        }
        else
        {
            tmax = idx < N ? input[idx] : -INFINITY;
            sum = idx < N ? 1.0f : 0.0f;
        }
        warp_reduce(tmax, sum);
        if (lane == 0)
        {
            smem[wid] = tmax;
            smem[8 + wid] = sum;
        }
        __syncthreads(); // 缺少
        if (wid == 0)
        {
            if (lane < 8)
            {
                tmax = smem[lane];
                sum = smem[8 + lane];
            }
            else
            {
                tmax = -INFINITY;
                sum = 0.0f;
            }
            warp_reduce(tmax, sum);
        }
        __syncthreads();
    }
    if (tid == 0)
    {
        smem[0] = tmax;
        smem[8] = sum;
    }
    __syncthreads(); // 缺少
    tmax = smem[0];
    sum = smem[8];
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

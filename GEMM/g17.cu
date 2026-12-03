#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

#define BM 128
#define BN 128
#define BK 32

#define WM 64
#define WN 64

#define MMA_M 16
#define MMA_N 8
#define MMA_K 8

#define WARP 32
__device__ __forceinline__ unsigned int pack2(half lo, half hi)
{
    return (unsigned int)__half_as_ushort(lo) | ((unsigned int)__half_as_ushort(hi) << 16);
}
__device__ __forceinline__ void mma(float *c, unsigned int *a, unsigned int b)
{
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5}, "
        "{%6}, "
        "{%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(b));
}
__device__ __forceinline__ void load_a4(
    unsigned int (&v)[4], const half *p)
{
    unsigned int addr =
        static_cast<unsigned int>(
            __cvta_generic_to_shared(p));

    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
        "{%0, %1, %2, %3}, [%4];"
        : "=r"(v[0]), "=r"(v[1]),
          "=r"(v[2]), "=r"(v[3])
        : "r"(addr)
        : "memory");
}
__device__ __forceinline__ void load_b4(
    unsigned int (&v)[4], const half *p)
{
    unsigned int addr =
        static_cast<unsigned int>(
            __cvta_generic_to_shared(p));

    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
        "{%0, %1, %2, %3}, [%4];"
        : "=r"(v[0]), "=r"(v[1]),
          "=r"(v[2]), "=r"(v[3])
        : "r"(addr)
        : "memory");
}
__device__ __forceinline__ int a_index(int r, int c)
{
    return r * BK +
           ((((c >> 3) ^ ((r >> 1) & 3)) << 3) | (c & 7));
}
__device__ __forceinline__ int b_index(int r, int c)
{
    return r * BN +
           ((((c >> 3) ^ (r & 7)) << 3) | (c & 7));
}
__global__ void gemm(
    const half *A, const half *B, half *C,
    int M, int N, int K,
    float alpha, float beta)
{
    int tid = threadIdx.x;
    int wid = tid / 32;
    int lane = tid % 32;

    int cRow = blockIdx.y * BM;
    int cCol = blockIdx.x * BN;

    int wy = wid / (BN / WN);
    int wx = wid % (BN / WN);

    int wr = wy * WM;
    int wc = wx * WN;

    int gid = lane / 4;
    int gtid = lane % 4;

    float acc[WM / MMA_M][WN / MMA_N][MMA_M * MMA_N / WARP] = {0};
    __shared__ __align__(32) half As[BM * BK];
    __shared__ __align__(32) half Bs[BK * BN];

    constexpr int THREADS = (BM / WM) * (BN / WN) * WARP;
    for (int k = 0; k < K; k += BK)
    {
        for (int idx = tid; idx < BM * BK / 8; idx += THREADS)
        {
            int row = idx / (BK / 8);
            int col = idx % (BK / 8) * 8;
            int xidx = a_index(row, col);

            if (cRow + row < M && k + col + 7 < K && K % 8 == 0)
            {
                // As[xidx] = A[(cRow + row) * K + k + col];
                int4 data = *reinterpret_cast<const int4 *>(
                    A + (cRow + row) * K + k + col);

                *reinterpret_cast<int4 *>(As + xidx) = data;
            }
            else
            {
                for (int i = 0; i < 8; i++)
                {
                    if (cRow + row < M && k + col + i < K)
                    {
                        As[xidx + i] =
                            A[(cRow + row) * K + k + col + i];
                    }
                    else
                    {
                        As[xidx + i] = __float2half(0.0f);
                    }
                }
            }
        }

        for (int idx = tid; idx < BK * BN / 8; idx += THREADS)
        {
            int row = idx / (BN / 8);
            int col = idx % (BN / 8) * 8;
            int xidx = b_index(row, col);

            if (k + row < K && cCol + col + 7 < N && N % 8 == 0)
            {
                // Bs[xidx] = B[(k + row) * N + cCol + col];
                int4 data = *reinterpret_cast<const int4 *>(
                    B + (k + row) * N + cCol + col);

                *reinterpret_cast<int4 *>(Bs + xidx) = data;
            }
            else
            {
                for (int i = 0; i < 8; i++)
                {
                    if (k + row < K && cCol + col + i < N)
                    {
                        Bs[xidx + i] =
                            B[(k + row) * N + cCol + col + i];
                    }
                    else
                    {
                        Bs[xidx + i] = __float2half(0.0f);
                    }
                }
            }
        }

        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; kk += MMA_K)
        {
            unsigned int av0[4], av1[4];
            unsigned int bv0[4], bv1[4];

            // Load A
            load_a4(av0, As + a_index(wr + lane, kk));
            load_a4(av1, As + a_index(wr + lane + 32, kk));

            // Load B
            load_b4(bv0, Bs + b_index(kk + (lane & 7), wc + (lane >> 3) * 8));
            load_b4(bv1, Bs + b_index(kk + (lane & 7), wc + (lane >> 3) * 8 + 32));

            // Compute
#pragma unroll
            for (int i = 0; i < WM / MMA_M; i++)
            {
#pragma unroll
                for (int j = 0; j < WN / MMA_N; j++)
                {
                    mma(acc[i][j],
                        (i > 1 ? av1 : av0) + 2 * (i % 2),
                        (j > 3 ? bv1 : bv0)[j & 3]);
                }
            }
        }

        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < WM / MMA_M; i++)
    {
#pragma unroll
        for (int j = 0; j < WN / MMA_N; j++)
        {
#pragma unroll
            for (int e = 0; e < MMA_M * MMA_N / WARP; e++)
            {
                int row = gid + (e / 2) * 8;
                int col = 2 * gtid + e % 2;

                int cr = cRow + wr + i * MMA_M + row;
                int cc = cCol + wc + j * MMA_N + col;

                if (cr < M && cc < N)
                {
                    float temp = alpha * acc[i][j][e];

                    if (beta != 0.0f)
                    {
                        temp += beta * __half2float(C[cr * N + cc]);
                    }

                    C[cr * N + cc] = __float2half(temp);
                }
            }
        }
    }
}

extern "C" void solve(
    const half *A, const half *B, half *C,
    int M, int N, int K,
    float alpha, float beta)
{
    dim3 bpg((N + BN - 1) / BN, (M + BM - 1) / BM), tpb((BM / WM) * (BN / WN) * WARP);
    gemm<<<bpg, tpb>>>(A, B, C, M, N, K, alpha, beta);
    cudaDeviceSynchronize();
}
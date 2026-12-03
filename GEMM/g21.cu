#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <stdint.h> //g19add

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
union Pack8
{
    int4 bits;
    half h[8];
};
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
template <bool FAST, bool ZERO, int FIXED = 0>
__global__ __launch_bounds__(128, 2) void gemm(
    const half *__restrict__ A,
    const half *__restrict__ B,
    half *__restrict__ C,
    int m, int n, int kdim,
    float alpha, float beta)
{
    const int M = FIXED ? FIXED : m;
    const int N = FIXED ? FIXED : n;
    const int K = FIXED ? FIXED : kdim;

    int tid = threadIdx.x;
    int wid = tid / 32;
    int lane = tid % 32;

    int tm = (M + BM - 1) / BM;
    int tn = (N + BN - 1) / BN;

    int group = blockIdx.x / (2 * tn);
    int first_m = 2 * group;
    int rows = first_m + 1 < tm ? 2 : 1;
    int q = blockIdx.x - group * 2 * tn;

    int cRow = (first_m + q % rows) * BM;
    int cCol = (q / rows) * BN;

    int wy = wid / (BN / WN);
    int wx = wid % (BN / WN);

    int wr = wy * WM;
    int wc = wx * WN;

    int gid = lane / 4;
    int gtid = lane % 4;

    float acc[WM / MMA_M][WN / MMA_N][MMA_M * MMA_N / WARP] = {0};
    __shared__ __align__(32) half As[2][BM * BK];
    __shared__ __align__(32) half Bs[2][BK * BN];

    constexpr int THREADS = (BM / WM) * (BN / WN) * WARP;
    Pack8 next_a[4], next_b[4];
    auto fetch = [&](int k)
    {
    // gmem2reg
    // a
#pragma unroll
        for (int i = 0; i < 4; i++)
        {
            int idx = tid + i * THREADS;

            int row = idx / (BK / 8);
            int col = idx % (BK / 8) * 8;
            if constexpr (FAST)
            {
                next_a[i].bits = __ldg(reinterpret_cast<const int4 *>(A + (cRow + row) * K + k + col));
            }
            else
            {
                for (int j = 0; j < 8; j++)
                {
                    if (cRow + row < M && k + col + j < K)
                    {
                        next_a[i].h[j] =
                            A[(cRow + row) * K + k + col + j];
                    }
                    else
                    {
                        next_a[i].h[j] = __float2half(0.0f);
                    }
                }
            }
        }
        // b
#pragma unroll
        for (int i = 0; i < 4; i++)
        {
            int idx = tid + i * THREADS;
            int row = idx / (BN / 8);
            int col = idx % (BN / 8) * 8;

            if constexpr (FAST)
            {
                next_b[i].bits = __ldg(reinterpret_cast<const int4 *>(B + (k + row) * N + cCol + col));
            }
            else
            {
                for (int j = 0; j < 8; j++)
                {
                    if (k + row < K && cCol + col + j < N)
                    {
                        next_b[i].h[j] = B[(k + row) * N + cCol + col + j];
                    }
                    else
                    {
                        next_b[i].h[j] = __float2half(0.0f);
                    }
                }
            }
        }
    };

    auto pub = [&](int buf)
    {
#pragma unroll
        for (int i = 0; i < 4; i++)
        {
            int idx = tid + i * THREADS;
            int row = idx / (BK / 8);
            int col = idx % (BK / 8) * 8;
            int xidx = a_index(row, col);

            *reinterpret_cast<int4 *>(As[buf] + xidx) = next_a[i].bits;
        }

        // b
#pragma unroll
        for (int i = 0; i < 4; i++)
        {
            int idx = tid + i * THREADS;
            int row = idx / (BN / 8);
            int col = idx % (BN / 8) * 8;
            int xidx = b_index(row, col);

            *reinterpret_cast<int4 *>(Bs[buf] + xidx) = next_b[i].bits;
        }
    };
    int stage = 0;
    fetch(0);
    pub(stage);
    __syncthreads();
    for (int k = 0; k < K; k += BK)
    {
        if (k + BK < K)
        {
            fetch(k + BK);
        }

        // calculate
#pragma unroll
        for (int kk = 0; kk < BK; kk += MMA_K)
        {
            unsigned int av0[4], av1[4];
            unsigned int bv0[4], bv1[4];

            // Load A
            load_a4(av0, As[stage] + a_index(wr + lane, kk));
            load_a4(av1, As[stage] + a_index(wr + lane + 32, kk));

            // Load B
            load_b4(bv0, Bs[stage] + b_index(kk + (lane & 7), wc + (lane >> 3) * 8));
            load_b4(bv1, Bs[stage] + b_index(kk + (lane & 7), wc + (lane >> 3) * 8 + 32));

            // Compute
#pragma unroll
            for (int i = 0; i < 2; i++)
            {
#pragma unroll
                for (int j = 0; j < 4; j++)
                {
                    // 左上
                    mma(acc[i][j],
                        av0 + 2 * i,
                        bv0[j]);

                    // 左下
                    mma(acc[i + 2][j],
                        av1 + 2 * i,
                        bv0[j]);

                    // 右上
                    mma(acc[i][j + 4],
                        av0 + 2 * i,
                        bv1[j]);

                    // 右下
                    mma(acc[i + 2][j + 4],
                        av1 + 2 * i,
                        bv1[j]);
                }
            }
        }
        if (k + BK < K)
        {
            pub(1 - stage);
            __syncthreads();
            stage ^= 1;
        }
    }
#pragma unroll
    for (int i = 0; i < WM / MMA_M; i++)
    {
#pragma unroll
        for (int j = 0; j < WN / MMA_N; j++)
        {
#pragma unroll
            for (int e = 0; e < 4; e += 2)
            {
                int cr = cRow + wr + i * MMA_M + gid + (e / 2) * 8;

                int cc = cCol + wc + j * MMA_N + 2 * gtid;

                float x = alpha * acc[i][j][e];
                float y = alpha * acc[i][j][e + 1];

                if constexpr (FAST)
                {
                    half *p = C + cr * N + cc;

                    if constexpr (!ZERO)
                    {
                        float2 old = __half22float2(
                            *reinterpret_cast<const half2 *>(p));

                        x += beta * old.x;
                        y += beta * old.y;
                    }

                    *reinterpret_cast<half2 *>(p) =
                        __floats2half2_rn(x, y);
                }
                else
                {
                    if (cr < M && cc < N)
                    {
                        if constexpr (!ZERO)
                            x += beta * __half2float(C[cr * N + cc]);

                        C[cr * N + cc] = __float2half(x);
                    }

                    if (cr < M && cc + 1 < N)
                    {
                        if constexpr (!ZERO)
                            y += beta * __half2float(C[cr * N + cc + 1]);

                        C[cr * N + cc + 1] = __float2half(y);
                    }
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
    dim3 tpb((BM / WM) * (BN / WN) * WARP);
    int tm = (M + BM - 1) / BM;
    int tn = (N + BN - 1) / BN;

    dim3 bpg(tm * tn);
    bool aligned =
        ((reinterpret_cast<uintptr_t>(A) |
          reinterpret_cast<uintptr_t>(B) |
          reinterpret_cast<uintptr_t>(C)) &
         15u) == 0;
    if (aligned && M == 4096 && N == 4096 && K == 4096)
    {
        if (beta == 0.0f)
            gemm<true, true, 4096><<<bpg, tpb>>>(
                A, B, C, M, N, K, alpha, beta);
        else
            gemm<true, false, 4096><<<bpg, tpb>>>(
                A, B, C, M, N, K, alpha, beta);
    }
    else if (aligned &&
             M % BM == 0 &&
             N % BN == 0 &&
             K % BK == 0)
    {
        if (beta == 0.0f)
            gemm<true, true><<<bpg, tpb>>>(
                A, B, C, M, N, K, alpha, beta);
        else
            gemm<true, false><<<bpg, tpb>>>(
                A, B, C, M, N, K, alpha, beta);
    }
    else
    {
        if (beta == 0.0f)
            gemm<false, true><<<bpg, tpb>>>(
                A, B, C, M, N, K, alpha, beta);
        else
            gemm<false, false><<<bpg, tpb>>>(
                A, B, C, M, N, K, alpha, beta);
    }
    cudaDeviceSynchronize();
}
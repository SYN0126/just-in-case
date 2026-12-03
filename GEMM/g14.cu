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
#define MMA_N 16
#define MMA_K 16

#define WARP 32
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
    wmma::fragment<wmma::matrix_a, MMA_M, MMA_N, MMA_K, half, wmma::row_major> af[WM / MMA_M];
    wmma::fragment<wmma::matrix_b, MMA_M, MMA_N, MMA_K, half, wmma::row_major> bf[WN / MMA_N];
    wmma::fragment<wmma::accumulator, MMA_M, MMA_N, MMA_K, float> cf[WM / MMA_M][WN / MMA_N];
    for (int i = 0; i < WM / MMA_M; i++)
    {
        for (int j = 0; j < WN / MMA_N; j++)
        {
            wmma::fill_fragment(cf[i][j], 0.0f);
        }
    }
    // int swr = (wid / 2) / (WN / MMA_N), swc = (wid / 2) % (WN / MMA_N);
    // for (int k = 0; k < K; k += BK)
    // {
    //     wmma::load_matrix_sync(af, A + (cRow + wr + swr) * K + k, K);
    //     wmma::load_matrix_sync(bf, B + (k)*N + cCol + wc + swc, N);
    // }
    __shared__ __align__(32) half As[BM * BK];
    __shared__ __align__(32) half Bs[BK * BN];

    constexpr int THREADS = (BM / WM) * (BN / WN) * WARP;
    for (int k = 0; k < K; k += BK)
    {
        for (int idx = tid; idx < BM * BK; idx += THREADS)
        {
            int row = idx / BK;
            int col = idx % BK;

            if (cRow + row < M && k + col < K)
            {
                As[idx] = A[(cRow + row) * K + k + col];
            }
            else
            {
                As[idx] = __float2half(0.0f);
            }
        }

        for (int idx = tid; idx < BK * BN; idx += THREADS)
        {
            int row = idx / BN;
            int col = idx % BN;

            if (k + row < K && cCol + col < N)
            {
                Bs[idx] = B[(k + row) * N + cCol + col];
            }
            else
            {
                Bs[idx] = __float2half(0.0f);
            }
        }

        __syncthreads();

        for (int kk = 0; kk < BK; kk += MMA_K)
        {

            for (int i = 0; i < WM / MMA_M; i++)
            {
                wmma::load_matrix_sync(af[i], As + BK * (wr + i * MMA_M) + kk, BK);
            }

            for (int j = 0; j < WN / MMA_N; j++)
            {
                wmma::load_matrix_sync(bf[j], Bs + BN * (kk) + wc + j * MMA_N, BN);
            }
            for (int i = 0; i < WM / MMA_M; i++)
            {
                for (int j = 0; j < WN / MMA_N; j++)
                {
                    wmma::mma_sync(cf[i][j], af[i], bf[j], cf[i][j]);
                }
            }
        }

        __syncthreads();
    }
    __shared__ __align__(32) float Cs[(BM / WM) * (BN / WN) * MMA_M * MMA_N];

    float *Cs_warp = Cs + wid * MMA_M * MMA_N;

    for (int i = 0; i < WM / MMA_M; i++)
    {
        for (int j = 0; j < WN / MMA_N; j++)
        {

            wmma::store_matrix_sync(
                Cs_warp, cf[i][j], MMA_N,
                wmma::mem_row_major);

            __syncwarp();

            for (int idx = lane; idx < MMA_M * MMA_N; idx += WARP)
            {
                int row = idx / MMA_N;
                int col = idx % MMA_N;

                int cr = cRow + wr + i * MMA_M + row;
                int cc = cCol + wc + j * MMA_N + col;

                if (cr < M && cc < N)
                {
                    float temp = alpha * Cs_warp[idx];

                    if (beta != 0.0f)
                    {
                        temp += beta * __half2float(C[cr * N + cc]);
                    }

                    C[cr * N + cc] = __float2half(temp);
                }
            }

            __syncwarp();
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
#include <mma.h>
using namespace nvcuda;
#define WARP 32
#define WM 16
#define WN 16
#define WK 16
__global__ void gemm(
    const half *A, const half *B, half *C,
    int M, int N, int K,
    float alpha, float beta)
{
    int cRow = blockIdx.y * WM, cCol = blockIdx.x * WN;
    wmma::fragment<wmma::matrix_a, WM, WN, WK, half, wmma::row_major> af;
    wmma::fragment<wmma::matrix_b, WM, WN, WK, half, wmma::row_major> bf;
    wmma::fragment<wmma::accumulator, WM, WN, WK, float> cf;
    wmma::fill_fragment(cf, 0.0f);
    for (int k = 0; k < K; k += WK)
    {
        wmma::load_matrix_sync(af, A + cRow * K + k, K);
        wmma::load_matrix_sync(bf, B + k * N + cCol, N);
        wmma::mma_sync(cf, af, bf, cf);
    }
    __shared__ __align__(32) float Cs[WM * WN];
    wmma::store_matrix_sync(Cs, cf, WN, wmma::mem_row_major);
    __syncwarp();

    for (int idx = threadIdx.x; idx < WM * WN; idx += WARP)
    {
        // 计算 C 中的全局行列坐标
        int cr = cRow + idx / WN, cc = cCol + idx % WN;

        // 计算 alpha * Cs[idx]
        float temp = Cs[idx] * alpha;

        // 如果 beta != 0，累加旧 C
        if (beta != 0.0f)
        {
            if (beta != 0.0f)
            {
                temp += beta * __half2float(C[cr * N + cc]);
            }
        }

        // 转换为 half 并写回
        C[cr * N + cc] = __float2half(temp);
    }
}

extern "C" void solve(
    const half *A, const half *B, half *C,
    int M, int N, int K,
    float alpha, float beta)
{
    dim3 bpg((N + WN - 1) / WN, (M + WM - 1) / WM), tpb(WARP * 1);
    gemm<<<bpg, tpb>>>(A, B, C, M, N, K, alpha, beta);
    cudaDeviceSynchronize();
}
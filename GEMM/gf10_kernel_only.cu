#include <cuda_runtime.h>
#define BM 128
#define BN 128
#define BK 8
#define WM 32 // 不是64
#define WN 64
#define WTM 16
#define WTN 32
#define TM 4
#define TN 4
#define PAD 4

__global__ void k1(const float *Q, const float *K, int M, int N, int d)
{
    // index setup
    int
        tid = threadIdx.x,
        cRow = blockIdx.y * BM,
        cCol = blockIdx.x * BN,
        wid = tid / 32,
        lane = tid % 32,
        wr = WM * (wid / 2),
        wc = WN * (wid % 2),
        wtx = lane % 8 * 4,
        wty = lane / 8 * 4;

    // reg setup
    __shared__ float __align__(16) As[(BM + PAD) * BK], Bs[BK * BN];
    float pdc[WM / WTM][WN / WTN][TM][TN] = {0.0f};

    // kloop
    for (int k = 0; k < d; k += BK)
    {
        // load as
        for (int idx = tid; idx < BM * BK / 4; idx += blockDim.x)
        {
            int row = idx / (BK / 4),
                col = idx % (BK / 4) * 4;

            if (cRow + row < M && k + col + 3 < d && d % 4 == 0 && BK % 4 == 0)
            {
                float4 v = *reinterpret_cast<const float4 *>(&A[d * (cRow + row) + col + k]);
                As[(col + 0) * (BM + PAD) + row] = v.x;
                As[(col + 1) * (BM + PAD) + row] = v.y;
                As[(col + 2) * (BM + PAD) + row] = v.z;
                As[(col + 3) * (BM + PAD) + row] = v.w;
            }
            else
            {
#pragma unroll
                for (int i = 0; i < 4; i++)
                {
                    if (cRow + row < M && k + col + i < d)
                    {
                        As[row + (BM + PAD) * (col + i)] = A[d * (cRow + row) + k + col + i];
                    }
                    else
                    {
                        As[row + (BM + PAD) * (col + i)] = 0.0f;
                    }
                }
            }
        }

        // load bs
        for (int idx = tid; idx < BK * BN / 4; idx += blockDim.x)
        {
            int row = idx / (BN / 4),
                col = idx % (BN / 4) * 4;
            if (k + row < d && cCol + col + 3 < N && BN % 4 == 0 && N % 4 == 0)
            {
                *reinterpret_cast<float4 *>(&Bs[row * BN + col]) = *reinterpret_cast<const float4 *>(&B[N * (k + row) + cCol + col]);
            }
            else
            {
#pragma unroll
                for (int i = 0; i < 4; i++)
                {
                    if (k + row < d && cCol + col + i < N)
                    {
                        Bs[row * BN + col + i] = B[N * (k + row) + cCol + col + i];
                    }
                    else
                    {
                        Bs[row * BN + col + i] = 0.0f;
                    }
                }
            }
        }
        __syncthreads();
        // calc pdc
        alignas(16) float regM[WM / WTM][TM];
        alignas(16) float regN[WN / WTN][TN];
        for (int kk = 0; kk < BK; kk++)
        {
            for (int i = 0; i < WM / WTM; ++i)
            {
                *reinterpret_cast<float4 *>(regM[i]) = *reinterpret_cast<float4 *>(&As[kk * (BM + PAD) + wr + wty + i * WTM]);
            }
            for (int j = 0; j < WN / WTN; ++j)
            {
                *reinterpret_cast<float4 *>(regN[j]) = *reinterpret_cast<float4 *>(&Bs[(kk)*BN + wc + wtx + j * WTN]);
            }
            for (int i = 0; i < WM / WTM; i++)
            {
                for (int j = 0; j < WN / WTN; j++)
                {
                    for (int ii = 0; ii < 4; ii++)
                    {
                        for (int jj = 0; jj < 4; jj++)
                        {
                            pdc[i][j][ii][jj] += regM[i][ii] * regN[j][jj];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < WM / WTM; i++)
    {
        for (int j = 0; j < WN / WTN; j++)
        {
            for (int ii = 0; ii < TM; ii++)
            {
                for (int jj = 0; jj < TN; jj++)
                {
                    int r = cRow + wr + wty + i * WTM + ii,
                        c = cCol + wc + wtx + j * WTN + jj;
                    if (r < M && c < N)
                    {
                        int idx = r * N + c;
                        C[idx] = pdc[i][j][ii][jj];
                    }
                }
            }
        }
    }
}
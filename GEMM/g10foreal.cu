#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define BM 128
#define BN 128
#define BK 8
#define TM 4
#define TN 4
#define WM 32
#define WN 64
#define WARP_SIZE 32
#define WTM 16
#define WTN 32
static_assert(BM % TM == 0, "BM must be divisible by TM");
static_assert(BN % TN == 0, "BN must be divisible by TN");
constexpr int NUM_THREADS = (BM / TM) * (BN / TN);
static_assert(NUM_THREADS <= 1024, "Too many threads per block");
constexpr int SMEM_BYTES = (BM * BK + BK * BN) * sizeof(float);

static_assert(SMEM_BYTES <= 48 * 1024, "Shared memory exceeds 48 KiB");
// ###############################start#########################################################################
__global__ void gemm(const half* A, const half* B, half* C, int M, int N, int K, float alpha, float beta) {
    int tid = threadIdx.x;
    // 每个矩阵分块的左上角坐标
    int cRow = blockIdx.y * BM, cCol = blockIdx.x * BN, aRow = cRow, aCol = 0, bRow = 0, bCol = cCol;
    int wid = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE, wy = wid / (BN / WN), wx = wid % (BN / WN),
        wty = lane / (WTN / TN), wtx = lane % (WTN / TN);
    // 节省寄存器，后续ab的col和row可以去掉
    // 开辟共享内存
    __shared__ __align__(16) float As[BM * BK], Bs[BK * BN];
    int cr = tid / (BN / TN) * TM, cc = tid % (BN / TN) * TN;

    float pdc[2][2][TM][TN] = {0};
    // 开始K循环
    for (int k = 0; k < K; k += BK) {
        // As的读取
        if (BK % 4 == 0 && K % 2 == 0) {
            for (int idx = tid; idx < BM * BK / 4; idx += blockDim.x) {
                int row = idx / (BK / 4), col = idx % (BK / 4) * 4;
                if (cRow + row < M && k + col + 3 < K) {
                    const half2* ptr = reinterpret_cast<const half2*>(&A[(cRow + row) * K + k + col]);
                    half2 h0 = ptr[0], h1 = ptr[1];
                    As[(col + 0) * BM + row] = h0.x;
                    As[(col + 1) * BM + row] = h0.y;
                    As[(col + 2) * BM + row] = h1.x;
                    As[(col + 3) * BM + row] = h1.y;
                } else {
                    for (int i = 0; i < 4; i++) {
                        if (cRow + row < M && k + col + i < K) {
                            As[(col + i) * BM + row] = A[(cRow + row) * K + k + col + i];
                        } else {
                            As[(col + i) * BM + row] = 0.0f;
                        }
                    }
                }
            }
        } else {
            for (int idx = tid; idx < BM * BK; idx += blockDim.x) {
                int row = idx / BK;
                int col = idx % BK;

                if (cRow + row < M && k + col < K) {
                    As[col * BM + row] = A[(cRow + row) * K + k + col];
                } else {
                    As[col * BM + row] = 0.0f;
                }
            }
        }

        // bs的读取
        if (BN % 4 == 0) {
            for (int idx = tid; idx < BK * (BN / 4); idx += blockDim.x) {
                int row = idx / (BN / 4);
                int col = idx % (BN / 4) * 4;

                if (k + row < K && cCol + col + 3 < N && N % 2 == 0) {
                    // GMEM -> 寄存器
                    const half2* ptr = reinterpret_cast<const half2*>(&B[(k + row) * N + cCol + col]);

                    half2 h0 = ptr[0];
                    half2 h1 = ptr[1];

                    // 寄存器 -> SMEM，保持 Swizzle
                    for (int i = 0; i < 4; ++i) {
                        int bsid = (row * 8 + (col + i) % 8) * (BN / 8) + (col + i) / 8;

                        float value;

                        if (i == 0)
                            value = __half2float(h0.x);
                        else if (i == 1)
                            value = __half2float(h0.y);
                        else if (i == 2)
                            value = __half2float(h1.x);
                        else
                            value = __half2float(h1.y);

                        Bs[bsid] = value;
                    }

                } else {
                    // 边界或未对齐情况，标量回退
                    for (int i = 0; i < 4; ++i) {
                        int bsid = (row * 8 + (col + i) % 8) * (BN / 8) + (col + i) / 8;

                        if (k + row < K && cCol + col + i < N) {
                            Bs[bsid] = B[(k + row) * N + cCol + col + i];
                        } else {
                            Bs[bsid] = 0.0f;
                        }
                    }
                }
            }
        } else {
            // BN 不是 4 的倍数：保留你原来的标量搬运循环
            for (int idx = tid; idx < BK * BN; idx += blockDim.x) {
                int row = idx / BN;
                int col = idx % BN;

                int bsid = (row * 8 + col % 8) * (BN / 8) + col / 8;

                if (k + row < K && cCol + col < N)
                    Bs[bsid] = B[(k + row) * N + cCol + col];
                else
                    Bs[bsid] = 0.0f;
            }
        }
        __syncthreads();

        float reM[2][TM], reN[2][TN];
        // as的读取

        for (int z = 0; z < BK; z++) {
            // as的读取
            for (int ys = 0; ys < 2; ++ys) {
                if (TM % 4 == 0 && BM % 4 == 0) {
                    int asid = (z * BM + wy * WM + wty * TM + ys * WTM);
                    float4* fp = reinterpret_cast<float4*>(&As[asid]);
                    float4 v = fp[0];
                    for (int i = 0; i < TM; i += 4) {
                        reM[ys][i + 0] = v.x;
                        reM[ys][i + 1] = v.y;
                        reM[ys][i + 2] = v.z;
                        reM[ys][i + 3] = v.w;
                    }
                } else {
                    for (int i = 0; i < TM; i++) {
                        int asid = (z * BM + wy * WM + wty * TM + ys * WTM + i);
                        reM[ys][i] = As[asid];
                    }
                }
            }

            // bs的读取
            for (int xs = 0; xs < 2; xs++) {
                for (int i = 0; i < TN; i++) {
                    int tempx = wx * WN + wtx * TN + xs * WTN, obsid = (i * BN + tempx),
                        bsid = (BM / 8) * (tempx % 8 + z * 8 + i) + tempx / 8;
                    reN[xs][i] = Bs[bsid];
                }
            }

            // 计算pdc的值
            for (int ys = 0; ys < 2; ys++) {
                for (int xs = 0; xs < 2; xs++) {
                    for (int j = 0; j < TM; j++) {
                        for (int i = 0; i < TN; i++) {
                            pdc[ys][xs][j][i] += reM[ys][j] * reN[xs][i];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    // 汇总回C
    for (int ys = 0; ys < 2; ys++) {
        for (int xs = 0; xs < 2; xs++) {
            for (int j = 0; j < TM; j++) {
                for (int i = 0; i < TN; i += 2) {
                    int row = cRow + wy * WM + wty * TM + ys * WTM + j, col = cCol + wx * WN + wtx * TN + xs * WTN + i;
                    if (row < M && col < N) {
                        int idx = row * N + col;
                        if (i + 1 < TN && col + 1 < N && N % 2 == 0) {
                            float temp0 = alpha * pdc[ys][xs][j][i], temp1 = alpha * pdc[ys][xs][j][i + 1];
                            half2* ptr = reinterpret_cast<half2*>(&C[idx]);
                            if (beta != 0.0f) {
                                float2 old = __half22float2(ptr[0]);
                                temp0 += beta * old.x;
                                temp1 += beta * old.y;
                            }
                            ptr[0] = __floats2half2_rn(temp0, temp1);
                        } else {
                            float temp0 = alpha * pdc[ys][xs][j][i];
                            if (beta != 0.0f) temp0 += beta * __half2float(C[idx]);
                            C[idx] = __float2half_rn(temp0);
                            if (i + 1 < TN && col + 1 < N) {
                                float temp1 = alpha * pdc[ys][xs][j][i + 1];
                                if (beta != 0.0f) temp1 += beta * __half2float(C[idx + 1]);
                                C[idx + 1] = __float2half_rn(temp1);
                            }
                        }
                    }
                }
            }
        }
    }
}
extern "C" void solve(const half* A, const half* B, half* C, int M, int N, int K, float alpha, float beta) {
    dim3 blocksPerGrid((N + BN - 1) / (BN), (M + BM - 1) / (BM)), threadsPerBlock(BM * BN / (TM * TN * 4));
    gemm<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, M, N, K, alpha, beta);
    cudaDeviceSynchronize();
}
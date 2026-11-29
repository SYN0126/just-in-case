#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cuda/barrier>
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
constexpr int NUM_THREADS = (BM / WM) * (BN / WN) * WARP_SIZE;
static_assert(NUM_THREADS <= 1024, "Too many threads per block");
constexpr int SMEM_BYTES = 2 * (BM * BK + BK * BN) * sizeof(half);
static_assert(SMEM_BYTES <= 48 * 1024, "Shared memory exceeds 48 KiB");
// ###############################start#########################################################################
__global__ void gemm(const half* A, const half* B, half* C, int M, int N, int K, float alpha, float beta) {
    int tid = threadIdx.x;
    // 每个矩阵分块的左上角坐标
    int cRow = blockIdx.y * BM, cCol = blockIdx.x * BN, aRow = cRow, aCol = 0, bRow = 0, bCol = cCol;
    int wid = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE, wy = wid / (BN / WN), wx = wid % (BN / WN),
        wty = lane / (WTN / TN), wtx = lane % (WTN / TN);
    // 开辟共享内存
    __shared__ __align__(16) half As[2 * BM * BK], Bs[2 * BK * BN];
    __shared__ cuda::barrier<cuda::thread_scope_block> fb;
    __shared__ cuda::barrier<cuda::thread_scope_block> bb;

    auto fbp = &fb;
    auto bbp = &bb;

    if (tid == 0) {
        init(&fb, NUM_THREADS);
        init(&bb, NUM_THREADS);
    }

    __syncthreads();
    int cr = tid / (BN / TN) * TM, cc = tid % (BN / TN) * TN;

    float pdc[2][2][TM][TN] = {0};

    auto load = [&](int k, int s, cuda::barrier<cuda::thread_scope_block>& bar) {
        int ao = s * BM * BK;
        int bo = s * BK * BN;

        // As的读取
        if (BK % 4 == 0 && K % 4 == 0) {
            for (int idx = tid; idx < BM * BK / 4; idx += NUM_THREADS) {
                int row = idx / (BK / 4), col = idx % (BK / 4) * 4;
                if (cRow + row < M && k + col + 3 < K) {
                    // const half2* ptr = reinterpret_cast<const half2*>(&A[(cRow + row) * K + k + col]);
                    // half2 h0 = ptr[0], h1 = ptr[1];
                    // As[(col + 0) + BK * row + ao] = h0.x;
                    // As[(col + 1) + BK * row + ao] = h0.y;
                    // As[(col + 2) + BK * row + ao] = h1.x;
                    // As[(col + 3) + BK * row + ao] = h1.y;
                    cuda::memcpy_async(&As[col + BK * row + ao], &A[(cRow + row) * K + k + col],
                                       cuda::aligned_size_t<8>(4 * sizeof(half)), bar);
                } else {
                    for (int i = 0; i < 4; i++) {
                        if (cRow + row < M && k + col + i < K) {
                            As[(col + i) + BK * row + ao] = A[(cRow + row) * K + k + col + i];
                        } else {
                            As[(col + i) + BK * row + ao] = 0.0f;
                        }
                    }
                }
            }
        } else {
            for (int idx = tid; idx < BM * BK; idx += NUM_THREADS) {
                int row = idx / BK;
                int col = idx % BK;

                if (cRow + row < M && k + col < K) {
                    As[col + BK * row + ao] = A[(cRow + row) * K + k + col];
                } else {
                    As[col + BK * row + ao] = 0.0f;
                }
            }
        }

        // bs的读取
        if (BN % 4 == 0) {
            for (int idx = tid; idx < BK * (BN / 4); idx += NUM_THREADS) {
                int row = idx / (BN / 4);
                int col = idx % (BN / 4) * 4;

                if (k + row < K && cCol + col + 3 < N && N % 4 == 0) {
                    // GMEM -> 寄存器
                    // const half2* ptr = reinterpret_cast<const half2*>(&B[(k + row) * N + cCol + col]);

                    // half2 h0 = ptr[0];
                    // half2 h1 = ptr[1];

                    // // 寄存器 -> SMEM
                    // for (int i = 0; i < 4; ++i) {
                    //     int bsid = col + row * BN + i;

                    //     float value;

                    //     if (i == 0)
                    //         value = h0.x;
                    //     else if (i == 1)
                    //         value = h0.y;
                    //     else if (i == 2)
                    //         value = h1.x;
                    //     else
                    //         value = h1.y;

                    //     Bs[bo + bsid] = value;
                    // }
                    cuda::memcpy_async(&Bs[bo + row * BN + col], &B[(k + row) * N + cCol + col],
                                       cuda::aligned_size_t<8>(4 * sizeof(half)), bar);

                } else {
                    // 边界或未对齐情况，标量回退
                    for (int i = 0; i < 4; ++i) {
                        int bsid = col + row * BN + i;

                        if (k + row < K && cCol + col + i < N) {
                            Bs[bo + bsid] = B[(k + row) * N + cCol + col + i];
                        } else {
                            Bs[bo + bsid] = 0.0f;
                        }
                    }
                }
            }
        } else {
            // BN 不是 4 的倍数：保留你原来的标量搬运循环
            for (int idx = tid; idx < BK * BN; idx += NUM_THREADS) {
                int row = idx / BN;
                int col = idx % BN;

                int bsid = +col + row * BN;

                if (k + row < K && cCol + col < N)
                    Bs[bsid + bo] = B[(k + row) * N + cCol + col];
                else
                    Bs[bsid + bo] = 0.0f;
            }
        }
    };
    auto calc = [&](int s) {
        float reM[2][TM], reN[2][TN];
        // as的读取

        int ai = s * BM * BK, bi = s * BK * BN;

        for (int z = 0; z < BK; z++) {
            // as的读取

            for (int ys = 0; ys < 2; ys++) {
                for (int i = 0; i < TM; i++) {
                    int asid = ai + z + (wy * WM + wty * TM + ys * WTM + i) * BK;
                    reM[ys][i] = __half2float(As[asid]);
                }
            }
            // bs的读取
            for (int xs = 0; xs < 2; xs++) {
                for (int i = 0; i < TN; i++) {
                    int bsid = bi + z * BN + (wx * WN + wtx * TN + xs * WTN + i);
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
    };
    // 开始K循环
    int s = 0;
    if (K > 0) {
        load(0, s, *fbp);
    }
    for (int k = 0; k + BK < K; k += BK) {
        load(k + BK, 1 - s, *bbp);

        fbp->arrive_and_wait();
        calc(s);
        s = 1 - s;
        swap(fbp, bbp);
        __syncthreads();
    }
    if (K > 0) {
        fbp->arrive_and_wait();
        calc(s);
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
    dim3 blocksPerGrid((N + BN - 1) / (BN), (M + BM - 1) / (BM)), threadsPerBlock(NUM_THREADS);
    gemm<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, M, N, K, alpha, beta);
    cudaDeviceSynchronize();
}
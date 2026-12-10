// f3基础上进行了向量化访存优化
#include <cuda_runtime.h>

#include <cstdint>  //vectorized load
#define BR 16
#define BC 32
#define DM 128
#define THREADS (BR * 32)
#define TS ((BC + 31) / 32)
#define TO ((DM + 31) / 32)
const bool vec4 =
    d % 4 == 0 &&
    ((reinterpret_cast<std::uintptr_t>(Q) | reinterpret_cast<std::uintptr_t>(K) | reinterpret_cast<std::uintptr_t>(V)) &
     15u) == 0;
__global__ void k1(const float* Q, const float* K, const float* V, float* output, int M, int N, int d) {
    int tid = threadIdx.x;
    int wid = tid / 32;
    int lane = tid % 32;

    int qbase = blockIdx.x * BR;
    int qrow = qbase + wid;

    __shared__ __align__(16) float Qs[BR][DM];
    __shared__ float Ks[DM][BC + 1];
    __shared__ __align__(16) float Vs[BC][DM];

    float m = -INFINITY;
    float l = 0.0f;
    float acc[TO] = {0.0f};

    float scale = rsqrtf((float)d);

    if (vec4) {
        // q tile load
        for (int idx = tid; idx < BR * d; idx += blockDim.x) {
            int row = idx / d, col = idx % d;
            if (qbase + row < M) {
                Qs[row][col] = Q[(qbase + row) * d + col];
            } else {
                Qs[row][col] = 0.0f;
            }
        }

        __syncthreads();

        for (int kv = 0; kv < N; kv += BC) {
            // load K

            for (int idx = tid; idx < d * BC; idx += blockDim.x) {
                int row = idx / d, col = idx % d;
                if (kv + row < N) {
                    Ks[col][row] = K[(row + kv) * d + col];
                } else {
                    Ks[col][row] = 0.0f;
                }
            }

            // load V
            for (int idx = tid; idx < d * BC; idx += blockDim.x) {
                int row = idx / d, col = idx % d;
                if (kv + row < N) {
                    Vs[row][col] = V[(row + kv) * d + col];
                } else {
                    Vs[row][col] = 0.0f;
                }
            }

            __syncthreads();

            // calc QK^T
            float sreg[TS];

#pragma unroll
            for (int i = 0; i < TS; i++) sreg[i] = -INFINITY;

            for (int c = lane; c < BC; c += 32) {
                if (kv + c < N) {
                    float ms = 0.0f;

                    for (int i = 0; i < d; i++) {
                        ms += Qs[wid][i] * Ks[i][c];
                    }

                    sreg[c / 32] = ms * scale;
                }
            }
            float maxinsreg = -INFINITY;
#pragma unroll
            for (int i = 0; i < TS; i++) {
                maxinsreg = fmaxf(maxinsreg, sreg[i]);
            }
            // Warp Max Reduce
            for (int offset = 16; offset > 0; offset /= 2) {
                float nval = __shfl_down_sync(0xffffffff, maxinsreg, offset);
                if (lane < offset) {
                    maxinsreg = fmaxf(nval, maxinsreg);
                }
            }
            maxinsreg = __shfl_sync(0xffffffff, maxinsreg, 0);

            // update m, alpha
            float oldm = m;
            m = fmaxf(oldm, maxinsreg);
            float alpha = __expf(oldm - m);
            // calc P
            float psum = 0.0f;
#pragma unroll
            for (int i = 0; i < TS; i++) {
                sreg[i] = __expf(sreg[i] - m);
                psum += sreg[i];
            }
            // Warp Sum Reduce
            for (int offset = 16; offset > 0; offset /= 2) {
                float ns = __shfl_down_sync(0xffffffff, psum, offset);
                if (lane < offset) {
                    psum += ns;
                }
            }
            // update l
            l = alpha * l + __shfl_sync(0xffffffff, psum, 0);

            // rescale acc
#pragma unroll
            for (int i = 0; i < TO; i++) {
                acc[i] *= alpha;
            }
            // calc PV & accumulate
            // float pvs[(d + 31) / 32] = {0.0f};
            for (int j = 0; j < BC; j++) {
                float pj = __shfl_sync(0xffffffff, sreg[j / 32], j % 32);
                for (int c = lane; c < d; c += 32) {
                    acc[c / 32] += pj * Vs[j][c];
                }
            }
            __syncthreads();
        }

        // output = acc / l
        for (int i = 0; i < TO; i++) {
            if (qrow < M && lane + i * 32 < d) {
                output[(qrow)*d + lane + i * 32] = acc[i] / l;
            }
        }
    } else {
        // q tile load
        for (int idx = tid; idx < BR * d; idx += blockDim.x) {
            int row = idx / d, col = idx % d;
            if (qbase + row < M) {
                Qs[row][col] = Q[(qbase + row) * d + col];
            } else {
                Qs[row][col] = 0.0f;
            }
        }

        __syncthreads();

        for (int kv = 0; kv < N; kv += BC) {
            // load K

            for (int idx = tid; idx < d * BC; idx += blockDim.x) {
                int row = idx / d, col = idx % d;
                if (kv + row < N) {
                    Ks[col][row] = K[(row + kv) * d + col];
                } else {
                    Ks[col][row] = 0.0f;
                }
            }

            // load V
            for (int idx = tid; idx < d * BC; idx += blockDim.x) {
                int row = idx / d, col = idx % d;
                if (kv + row < N) {
                    Vs[row][col] = V[(row + kv) * d + col];
                } else {
                    Vs[row][col] = 0.0f;
                }
            }

            __syncthreads();

            // calc QK^T
            float sreg[TS];

#pragma unroll
            for (int i = 0; i < TS; i++) sreg[i] = -INFINITY;

            for (int c = lane; c < BC; c += 32) {
                if (kv + c < N) {
                    float ms = 0.0f;

                    for (int i = 0; i < d; i++) {
                        ms += Qs[wid][i] * Ks[i][c];
                    }

                    sreg[c / 32] = ms * scale;
                }
            }
            float maxinsreg = -INFINITY;
#pragma unroll
            for (int i = 0; i < TS; i++) {
                maxinsreg = fmaxf(maxinsreg, sreg[i]);
            }
            // Warp Max Reduce
            for (int offset = 16; offset > 0; offset /= 2) {
                float nval = __shfl_down_sync(0xffffffff, maxinsreg, offset);
                if (lane < offset) {
                    maxinsreg = fmaxf(nval, maxinsreg);
                }
            }
            maxinsreg = __shfl_sync(0xffffffff, maxinsreg, 0);

            // update m, alpha
            float oldm = m;
            m = fmaxf(oldm, maxinsreg);
            float alpha = __expf(oldm - m);
            // calc P
            float psum = 0.0f;
#pragma unroll
            for (int i = 0; i < TS; i++) {
                sreg[i] = __expf(sreg[i] - m);
                psum += sreg[i];
            }
            // Warp Sum Reduce
            for (int offset = 16; offset > 0; offset /= 2) {
                float ns = __shfl_down_sync(0xffffffff, psum, offset);
                if (lane < offset) {
                    psum += ns;
                }
            }
            // update l
            l = alpha * l + __shfl_sync(0xffffffff, psum, 0);

            // rescale acc
#pragma unroll
            for (int i = 0; i < TO; i++) {
                acc[i] *= alpha;
            }
            // calc PV & accumulate
            // float pvs[(d + 31) / 32] = {0.0f};
            for (int j = 0; j < BC; j++) {
                float pj = __shfl_sync(0xffffffff, sreg[j / 32], j % 32);
                for (int c = lane; c < d; c += 32) {
                    acc[c / 32] += pj * Vs[j][c];
                }
            }
            __syncthreads();
        }

        // output = acc / l
        for (int i = 0; i < TO; i++) {
            if (qrow < M && lane + i * 32 < d) {
                output[(qrow)*d + lane + i * 32] = acc[i] / l;
            }
        }
    }
}

// Q, K, V, output are device pointers
extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int M, int N, int d) {
    dim3 tpb(THREADS), bpg((M + BR - 1) / BR);
    k1<<<bpg, tpb>>>(Q, K, V, output, M, N, d);
    cudaDeviceSynchronize();
}

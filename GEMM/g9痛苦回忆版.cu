#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define BM 128
#define BN 128
#define BK 8
#define TM 8
#define TN 8
__global__ void gemm(const half* A, const half* B, half* C, int M, int N, int K, float alpha, float beta) {
        int tid = threadIdx.x;
         // 每个矩阵分块的左上角坐标
    int cRow = blockIdx.y * BM,
        cCol = blockIdx.x * BN,
        aRow = cRow,
        aCol = 0,
        bRow = 0,
        bCol = cCol;
             // 节省寄存器，后续ab的col和row可以去掉
     // 开辟共享内存
    __shared__ __align(16) __ float As[BM * BK], Bs[BK * BN];

        int astr = blockDim.x / BK;                     // 保证BK办完，在BM维度多次搬运，是一次的高度
         // int astrcnts=BM*BK/blockDim.x;//BM维度需要搬运的次数
    int ar = tid / (BK / 4), ac = tid % (BK / 4) * 4;  // 当前是stripe读取，还可以一次读多行，哪个更好？

        int br = tid / BN, bc = tid % BM;
        int bstr = blockDim.x / BN;

        float pdc[TM][TN] = {0};
         // 开始K循环
    for (k = 0; k < K; k += BK) {  // As的读取

                 // if(BK>=4&&BK%4==0&&aRow+ <M &&k+3<K&&K%4==0){  //向量化读取
         //     half2* ptr=reinterpret_cast<half2*>(&A[aRow*K+k]);
         // }
        if (BK >= 4 && BK % 4 == 0 && K % 4 == 0 && blockDim.x * 4 >= BK * BM) {  // 向量化访存
                        astr = blockDim.x / (BK / 2);
                        for (int h = 0; h < BM; h += astr) {
                                if (k + 3 + ac < K && h + ar + aRow < M) {
                                        half2* ptr = reinterpret_cast<half2*>(&A[(aRow + ar + h) * K + k + ac]);
                                        As[(ac + 0) * BM + ar + h] = ptr[0].x;
                                        As[(ac + 1) * BM + ar + h] = ptr[0].y;
                                        As[(ac + 2) * BM + ar + h] = ptr[1].x;
                                        As[(ac + 3) * BM + ar + h] = ptr[1].y;
                                   
                }
                           
            }
                   
        }
        else {  // 普通读取
                        ar = tid / BK;
            ac = tid % BK;
                        for (int h = 0; h < BM; h += astr) {
                                if (aRow + ar + h < M && k + ac < K) {
                                        As[(ar + h) * BK + ac] = A[(aRow + ar + h) * K + k + ac];
                                   
                }
                else {
                                         As[(ar + h) * BK + ac] = 0.0f;
                                   
                }
                           
            }

                   
        }

                 // bs的读取
        for (int h = 0; h < BK; h += bstr) {
                        int bsid = (bc % TN + (bc + h) * TN) * BN + bc / TN;
                        if (br + k + h < K && bCol + bc < N) {
                                Bs[bsid] = B[(bCol + bc) + (br + k + h) * N];
                           
            }
            else {
                                Bs[bsid] = 0.0f;
                           
            }
                   
        }
                __syncthreads();

                 // 开始计算TM*TN的向量积
        int cr = tid / (BN / TN) * TN, cc = tid % (BN / TN) * TM;
                float reM[TM], reN[TN];
                 // as的读取
        ar = tid / BK;
                for (int j = 0; j < BK; j++) {
                        if (TM % 4 == 0) {  // 向量化读取
                            float4* fp = renterpret_cast<**float4***>(&As[BM * j + cr]);
                            for (int i = 0; i < TM; i += 4) {
                                    float4 v = fp[i / 4];
                                    reM[i + 0] = v.x;
                                    reM[i + 1] = v.y;
                                    reM[i + 2] = v.z;
                                    reM[i + 3] = v.w;
                               
                }
                           
            }
            else {  // 普通读取
                                for (int i = 0; i < TM; i++) {
                                        reM[i] = As[j * BM + cr + i]
               
                }
                       
            }

                    for (int i = 0; < TM; ++i) {
                            reN[i + 0] = Bs[J * BN + cc];
                       
            }
                    for (int i = 0; i < TN; i++) {
                            for (int j = 0; j < TN; j++) {
                                    pdc[i][j] += reM[i] * reN[j];
                               
                }
                       
            }

                   
        }
                for (int i = 0; i < TM; ++i) {
                        for (int j = 0; j < TN; ++j) {
                                float temp = pdc[i][j] * __half2float(alpha);
                                if (beta != 0) {
                                        temp += __half2float(beta) * C[(cRow + cr + i) + cCol + cc + j];
                                   
                }
                                C[(cRow + cr + i) + cCol + cc + j] = temp;

                           
            }
                   
        }

           
    }
}
extern "C" void solve(const half* A, const half* B, half* C, int M, int N, int K, float alpha, float beta) {
        dim3 blocksPerGrid((N + BN - 1) / BN, (M + BM - 1) / BM), threadsPerBlock(BM * BN / (TM * TN));
        gemm<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, M, N, K, alpha, beta);
        cudaDeviceSynchronize();
}
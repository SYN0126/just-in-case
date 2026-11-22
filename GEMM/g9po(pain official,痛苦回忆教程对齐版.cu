#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define BM 128
#define BN 128
#define BK 8
#define TM 8
#define TN 8
static_assert(BM % TM == 0, "BM must be divisible by TM");
static_assert(BN % TN == 0, "BN must be divisible by TN");
constexpr int NUM_THREADS = (BM / TM) * (BN / TN);

static_assert(NUM_THREADS <= 1024,
              "Too many threads per block");
constexpr int SMEM_BYTES = (BM * BK + BK * BN) * sizeof(float);

static_assert(SMEM_BYTES <= 48 * 1024,
              "Shared memory exceeds 48 KiB");

__global__ void gemm(const half* A, const half* B, half* C, int M, int N, int K, float alpha, float beta) {
    int tid=threadIdx.x;
    // 每个矩阵分块的左上角坐标
    int cRow=blockIdx.y*BM,
        cCol=blockIdx.x*BN,
        aRow=cRow,
        aCol=0,
        bRow=0,
        bCol=cCol;
        // 节省寄存器，后续ab的col和row可以去掉
    // 开辟共享内存
    __shared__ __align__(16) float As[BM*BK],Bs[BK*BN];
    int cr=tid/(BN/TN)*TM, cc=tid%(BN/TN)*TN;

    float pdc[TM][TN]={0};
    // 开始K循环
    for(int k=0;k<K;k+=BK){ // As的读取

        
        if(BK%4==0&&K%2==0){
            for(int idx=tid;idx<BM*BK/4 ;idx+=blockDim.x){
                int row=idx/(BK/4),col=idx%(BK/4)*4;
                if(cRow+row<M&&k+col+3<K){
                    const half2* ptr=reinterpret_cast<const half2*>(&A[(cRow+row)*K+k+col]);
                    half2 h0=ptr[0],h1=ptr[1];
                    As[(col+0)*BM+row]=h0.x;
                    As[(col+1)*BM+row]=h0.y;
                    As[(col+2)*BM+row]=h1.x;
                    As[(col+3)*BM+row]=h1.y;
                }else{
                    for(int i=0;i<4;i++){
                        if(cRow+row<M&&k+col+i<K){
                            As[(col+i)*BM+row]=A[(cRow+row)*K+k+col+i];
                        }else{
                            As[(col+i)*BM+row]=0.0f;
                        }
                    }
                }
            }
        }else {
    for (int idx = tid; idx < BM * BK; idx += blockDim.x) {
        int row = idx / BK;
        int col = idx % BK;

        if (cRow + row < M && k + col < K) {
            As[col * BM + row] =
                A[(cRow + row) * K + k + col];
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

        if (k + row < K &&
            cCol + col + 3 < N &&
            N % 2 == 0) {

            // GMEM -> 寄存器
            const half2* ptr = reinterpret_cast<const half2*>(
                &B[(k + row) * N + cCol + col]
            );

            half2 h0 = ptr[0];
            half2 h1 = ptr[1];

            // 寄存器 -> SMEM，保持 Swizzle
            for (int i = 0; i < 4; ++i) {
                int bsid = (row * TN + (col + i) % TN)
                         * (BN / TN)
                         + (col + i) / TN;

                float value;

                if      (i == 0) value = __half2float(h0.x);
                else if (i == 1) value = __half2float(h0.y);
                else if (i == 2) value = __half2float(h1.x);
                else             value = __half2float(h1.y);

                Bs[bsid] = value;
            }

        } else {
            // 边界或未对齐情况，标量回退
            for (int i = 0; i < 4; ++i) {
                int bsid = (row * TN + (col + i) % TN)
                         * (BN / TN)
                         + (col + i) / TN;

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

        int bsid = (row * TN + col % TN) * (BN / TN)
                 + col / TN;

        if (k + row < K && cCol + col < N)
            Bs[bsid] = B[(k + row) * N + cCol + col];
        else
            Bs[bsid] = 0.0f;
    }
}
        __syncthreads();
        
        // 开始计算TM*TN的向量积

        float reM[TM],reN[TN];
        // as的读取
        for(int j=0;j<BK;j++){
            if(TM%4==0&&BM%4==0){//向量化读取
            float4* fp=reinterpret_cast<float4*>(&As[BM*j+cr]);
            for(int i=0;i<TM;i+=4){
                float4 v=fp[i/4];
                reM[i+0]=v.x;
                reM[i+1]=v.y;
                reM[i+2]=v.z;
                reM[i+3]=v.w;
            }
            }else{//普通读取
                for(int i=0;i<TM;i++){
                    reM[i]=As[j*BM+cr+i];
                }
        }

        for(int i=0;i<TN;++i){
            reN[i+0]=Bs[(cc%TN+j*TN+i)*BN/TN+cc/TN];
        }
        for(int i=0;i<TM;i++){
            for(int j=0;j<TN;j++){
                pdc[i][j]+=reM[i]*reN[j];
            }
        }


        }
        __syncthreads();
    }
    for (int i = 0; i < TM; ++i) {
    for (int j = 0; j < TN; j += 2) {

        int row = cRow + cr + i;
        int col = cCol + cc + j;

        if (row >= M || col >= N)
            continue;

        int idx = row * N + col;

        // 两个连续 half，且地址满足 half2 对齐要求
        if (j + 1 < TN &&
            col + 1 < N &&
            N % 2 == 0 &&
            col % 2 == 0) {

            float temp0 = alpha * pdc[i][j];
            float temp1 = alpha * pdc[i][j + 1];

            half2* ptr = reinterpret_cast<half2*>(&C[idx]);

            // 只有 beta != 0 时才需要加载旧 C
            if (beta != 0.0f) {
                float2 old = __half22float2(ptr[0]);

                temp0 += beta * old.x;
                temp1 += beta * old.y;
            }

            ptr[0] = __floats2half2_rn(temp0, temp1);

        } else {
            // 不满足 half2 条件时回退为标量写入
            float temp0 = alpha * pdc[i][j];

            if (beta != 0.0f)
                temp0 += beta * __half2float(C[idx]);

            C[idx] = __float2half_rn(temp0);

            if (j + 1 < TN && col + 1 < N) {
                float temp1 = alpha * pdc[i][j + 1];

                if (beta != 0.0f)
                    temp1 += beta * __half2float(C[idx + 1]);

                C[idx + 1] = __float2half_rn(temp1);
            }
        }
    }
}


    
}
extern "C" void solve(const half* A, const half* B, half* C, int M, int N, int K, float alpha, float beta) {
    dim3 blocksPerGrid((N + BN - 1) / BN, (M + BM - 1) / BM), threadsPerBlock(BM * BN / (TM * TN));
    gemm<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, M, N, K, alpha, beta);
    cudaDeviceSynchronize();
}
#include <hip/hip_runtime.h>
#include <hip/hip_runtime_api.h>
#include <cstdio>
#include <cmath>

// 简单的矩阵乘法内核 - 全局内存版本
__global__ void matrixMulKernelHIP(const float* A, const float* B, float* C,
                                  int M, int N, int K) {
    int row = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    int col = hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x;
    
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// 优化版本 - 使用共享内存（分块）
__global__ void matrixMulKernelHIPShared(const float* A, const float* B, float* C,
                                        int M, int N, int K) {
    const int BLOCK_SIZE = 16;
    
    __shared__ float As[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float Bs[BLOCK_SIZE][BLOCK_SIZE];
    
    int bx = hipBlockIdx_x;
    int by = hipBlockIdx_y;
    int tx = hipThreadIdx_x;
    int ty = hipThreadIdx_y;
    
    int row = by * BLOCK_SIZE + ty;
    int col = bx * BLOCK_SIZE + tx;
    
    float Cvalue = 0.0f;
    
    for (int tile = 0; tile < (K + BLOCK_SIZE - 1) / BLOCK_SIZE; ++tile) {
        // 加载A的块到共享内存
        if (row < M && (tile * BLOCK_SIZE + tx) < K) {
            As[ty][tx] = A[row * K + tile * BLOCK_SIZE + tx];
        } else {
            As[ty][tx] = 0.0f;
        }
        
        // 加载B的块到共享内存
        if ((tile * BLOCK_SIZE + ty) < K && col < N) {
            Bs[ty][tx] = B[(tile * BLOCK_SIZE + ty) * N + col];
        } else {
            Bs[ty][tx] = 0.0f;
        }
        
        __syncthreads();
        
        // 计算部分和
        for (int k = 0; k < BLOCK_SIZE; ++k) {
            Cvalue += As[ty][k] * Bs[k][tx];
        }
        
        __syncthreads();
    }
    
    if (row < M && col < N) {
        C[row * N + col] = Cvalue;
    }
}

// HIP包装函数
extern "C" void matrixMulHIP(const float* h_A, const float* h_B, float* h_C,
                            int M, int N, int K, bool use_shared_memory,
                            float* elapsed_time_ms) {
    float *d_A, *d_B, *d_C;
    size_t size_A = M * K * sizeof(float);
    size_t size_B = K * N * sizeof(float);
    size_t size_C = M * N * sizeof(float);
    
    // 分配设备内存
    hipMalloc(&d_A, size_A);
    hipMalloc(&d_B, size_B);
    hipMalloc(&d_C, size_C);
    
    // 复制数据到设备
    hipMemcpy(d_A, h_A, size_A, hipMemcpyHostToDevice);
    hipMemcpy(d_B, h_B, size_B, hipMemcpyHostToDevice);
    
    // 设置执行配置
    dim3 blockDim(16, 16);
    dim3 gridDim((N + blockDim.x - 1) / blockDim.x,
                 (M + blockDim.y - 1) / blockDim.y);
    
    // 创建HIP事件用于计时
    hipEvent_t start, stop;
    hipEventCreate(&start);
    hipEventCreate(&stop);
    
    // 记录开始时间
    hipEventRecord(start, 0);
    
    // 启动内核
    if (use_shared_memory) {
        hipLaunchKernelGGL(matrixMulKernelHIPShared,
                          gridDim, blockDim,
                          0, 0,
                          d_A, d_B, d_C, M, N, K);
    } else {
        hipLaunchKernelGGL(matrixMulKernelHIP,
                          gridDim, blockDim,
                          0, 0,
                          d_A, d_B, d_C, M, N, K);
    }
    
    // 记录结束时间
    hipEventRecord(stop, 0);
    hipEventSynchronize(stop);
    
    // 计算耗时
    hipEventElapsedTime(elapsed_time_ms, start, stop);
    
    // 复制结果回主机
    hipMemcpy(h_C, d_C, size_C, hipMemcpyDeviceToHost);
    
    // 清理
    hipEventDestroy(start);
    hipEventDestroy(stop);
    hipFree(d_A);
    hipFree(d_B);
    hipFree(d_C);
}
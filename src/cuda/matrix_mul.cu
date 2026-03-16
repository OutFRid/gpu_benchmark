#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>

// 简单的矩阵乘法内核 - 全局内存版本
__global__ void matrixMulKernelCUDA(const float* A, const float* B, float* C, 
                                   int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// 优化版本 - 使用共享内存（分块）
__global__ void matrixMulKernelCUDAShared(const float* A, const float* B, float* C,
                                         int M, int N, int K) {
    const int BLOCK_SIZE = 16;
    
    __shared__ float As[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float Bs[BLOCK_SIZE][BLOCK_SIZE];
    
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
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

// CUDA包装函数
extern "C" void matrixMulCUDA(const float* h_A, const float* h_B, float* h_C,
                             int M, int N, int K, bool use_shared_memory,
                             float* elapsed_time_ms) {
    float *d_A, *d_B, *d_C;
    size_t size_A = M * K * sizeof(float);
    size_t size_B = K * N * sizeof(float);
    size_t size_C = M * N * sizeof(float);
    
    // 分配设备内存
    cudaMalloc(&d_A, size_A);
    cudaMalloc(&d_B, size_B);
    cudaMalloc(&d_C, size_C);
    
    // 复制数据到设备
    cudaMemcpy(d_A, h_A, size_A, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size_B, cudaMemcpyHostToDevice);
    
    // 设置执行配置
    dim3 blockDim(16, 16);
    dim3 gridDim((N + blockDim.x - 1) / blockDim.x, 
                 (M + blockDim.y - 1) / blockDim.y);
    
    // 创建CUDA事件用于计时
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    // 记录开始时间
    cudaEventRecord(start, 0);
    
    // 启动内核
    if (use_shared_memory) {
        matrixMulKernelCUDAShared<<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K);
    } else {
        matrixMulKernelCUDA<<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K);
    }
    
    // 记录结束时间
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    
    // 计算耗时
    cudaEventElapsedTime(elapsed_time_ms, start, stop);
    
    // 复制结果回主机
    cudaMemcpy(h_C, d_C, size_C, cudaMemcpyDeviceToHost);
    
    // 清理
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}
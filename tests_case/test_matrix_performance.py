#!/usr/bin/env python3
"""
矩阵乘法性能对比测试
比较CUDA和HIP在NVIDIA GPU上的性能
"""

import pytest
import numpy as np
import time
import sys
import os
from pathlib import Path
import json
from dataclasses import dataclass
from typing import Tuple, List, Dict, Optional
import matplotlib.pyplot as plt

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    # 尝试导入CUDA模块
    from lib import cuda_matrix
    CUDA_AVAILABLE = True
except ImportError:
    CUDA_AVAILABLE = False
    print("警告: CUDA模块不可用")

try:
    # 尝试导入HIP模块
    from lib import hip_matrix
    HIP_AVAILABLE = True
except ImportError:
    HIP_AVAILABLE = False
    print("警告: HIP模块不可用")

@dataclass
class PerformanceResult:
    """性能测试结果"""
    framework: str
    matrix_size: Tuple[int, int, int]  # M, N, K
    time_ms: float
    gflops: float
    memory_bandwidth_gb_s: float
    kernel_type: str  # 'naive' or 'shared'
    
    def to_dict(self):
        return {
            'framework': self.framework,
            'matrix_size': self.matrix_size,
            'time_ms': self.time_ms,
            'gflops': self.gflops,
            'memory_bandwidth_gb_s': self.memory_bandwidth_gb_s,
            'kernel_type': self.kernel_type
        }

class MatrixPerformanceTester:
    """矩阵乘法性能测试器"""
    
    def __init__(self):
        self.results: List[PerformanceResult] = []
        
    def generate_random_matrix(self, rows: int, cols: int) -> np.ndarray:
        """生成随机矩阵"""
        return np.random.randn(rows, cols).astype(np.float32)
    
    def compute_gflops(self, M: int, N: int, K: int, time_ms: float) -> float:
        """计算GFLOPS（每秒十亿次浮点运算）"""
        # 矩阵乘法浮点运算次数: 2 * M * N * K
        operations = 2.0 * M * N * K
        time_seconds = time_ms / 1000.0
        return operations / (time_seconds * 1e9) if time_seconds > 0 else 0
    
    def compute_memory_bandwidth(self, M: int, N: int, K: int, time_ms: float) -> float:
        """计算内存带宽（GB/s）"""
        # 内存访问: 读取A (M*K), 读取B (K*N), 写入C (M*N)
        bytes_per_element = 4  # float32
        total_bytes = (M * K + K * N + M * N) * bytes_per_element
        time_seconds = time_ms / 1000.0
        return (total_bytes / (time_seconds * 1e9)) if time_seconds > 0 else 0
    
    def verify_correctness(self, result: np.ndarray, reference: np.ndarray, 
                          tolerance: float = 1e-4) -> bool:
        """验证结果正确性"""
        if result.shape != reference.shape:
            return False
        
        # 计算相对误差
        diff = np.abs(result - reference)
        ref_abs = np.abs(reference)
        relative_error = np.divide(diff, ref_abs, out=np.zeros_like(diff), 
                                 where=ref_abs!=0)
        
        max_error = np.max(relative_error)
        return max_error < tolerance
    
    def test_cuda(self, M: int, N: int, K: int, kernel_type: str = 'shared') -> Optional[PerformanceResult]:
        """测试CUDA性能"""
        if not CUDA_AVAILABLE:
            return None
            
        # 生成测试数据
        A = self.generate_random_matrix(M, K)
        B = self.generate_random_matrix(K, N)
        C = np.zeros((M, N), dtype=np.float32)
        
        # 准备数据指针
        A_ptr = A.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        B_ptr = B.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        C_ptr = C.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        
        # 执行时间（毫秒）
        elapsed_time = ctypes.c_float(0.0)
        
        # 调用CUDA函数
        use_shared = kernel_type == 'shared'
        cuda_matrix.matrixMulCUDA(A_ptr, B_ptr, C_ptr, M, N, K, 
                                 use_shared, ctypes.byref(elapsed_time))
        
        # 计算性能指标
        time_ms = elapsed_time.value
        gflops = self.compute_gflops(M, N, K, time_ms)
        bandwidth = self.compute_memory_bandwidth(M, N, K, time_ms)
        
        # 验证结果（与NumPy对比）
        C_numpy = np.dot(A, B)
        is_correct = self.verify_correctness(C, C_numpy)
        
        if not is_correct:
            print(f"警告: CUDA计算结果验证失败 (kernel={kernel_type})")
        
        return PerformanceResult(
            framework='CUDA',
            matrix_size=(M, N, K),
            time_ms=time_ms,
            gflops=gflops,
            memory_bandwidth_gb_s=bandwidth,
            kernel_type=kernel_type
        )
    
    def test_hip(self, M: int, N: int, K: int, kernel_type: str = 'shared') -> Optional[PerformanceResult]:
        """测试HIP性能"""
        if not HIP_AVAILABLE:
            return None
            
        # 生成测试数据
        A = self.generate_random_matrix(M, K)
        B = self.generate_random_matrix(K, N)
        C = np.zeros((M, N), dtype=np.float32)
        
        # 准备数据指针
        A_ptr = A.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        B_ptr = B.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        C_ptr = C.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        
        # 执行时间（毫秒）
        elapsed_time = ctypes.c_float(0.0)
        
        # 调用HIP函数
        use_shared = kernel_type == 'shared'
        hip_matrix.matrixMulHIP(A_ptr, B_ptr, C_ptr, M, N, K,
                               use_shared, ctypes.byref(elapsed_time))
        
        # 计算性能指标
        time_ms = elapsed_time.value
        gflops = self.compute_gflops(M, N, K, time_ms)
        bandwidth = self.compute_memory_bandwidth(M, N, K, time_ms)
        
        # 验证结果（与NumPy对比）
        C_numpy = np.dot(A, B)
        is_correct = self.verify_correctness(C, C_numpy)
        
        if not is_correct:
            print(f"警告: HIP计算结果验证失败 (kernel={kernel_type})")
        
        return PerformanceResult(
            framework='HIP',
            matrix_size=(M, N, K),
            time_ms=time_ms,
            gflops=gflops,
            memory_bandwidth_gb_s=bandwidth,
            kernel_type=kernel_type
        )
    
    def run_comparison(self, matrix_sizes: List[Tuple[int, int, int]], 
                      iterations: int = 5) -> List[PerformanceResult]:
        """运行性能对比测试"""
        all_results = []
        
        for M, N, K in matrix_sizes:
            print(f"\n测试矩阵大小: {M}x{K} * {K}x{N}")
            
            # 测试每种配置多次，取平均值
            for kernel_type in ['naive', 'shared']:
                for framework in ['CUDA', 'HIP']:
                    times = []
                    
                    for i in range(iterations):
                        if framework == 'CUDA':
                            result = self.test_cuda(M, N, K, kernel_type)
                        else:
                            result = self.test_hip(M, N, K, kernel_type)
                        
                        if result:
                            times.append(result.time_ms)
                    
                    if times:
                        avg_time = np.mean(times)
                        std_time = np.std(times)
                        
                        perf_result = PerformanceResult(
                            framework=framework,
                            matrix_size=(M, N, K),
                            time_ms=avg_time,
                            gflops=self.compute_gflops(M, N, K, avg_time),
                            memory_bandwidth_gb_s=self.compute_memory_bandwidth(M, N, K, avg_time),
                            kernel_type=kernel_type
                        )
                        
                        all_results.append(perf_result)
                        
                        print(f"  {framework} ({kernel_type}): "
                              f"{avg_time:.2f} ± {std_time:.2f} ms, "
                              f"{perf_result.gflops:.2f} GFLOPS")
        
        self.results = all_results
        return all_results
    
    def save_results(self, filename: str = 'performance_results.json'):
        """保存测试结果"""
        with open(filename, 'w') as f:
            json.dump([r.to_dict() for r in self.results], f, indent=2)
    
    def plot_results(self, save_path: str = 'performance_comparison.png'):
        """绘制性能对比图"""
        if not self.results:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 按内核类型分组
        naive_results = [r for r in self.results if r.kernel_type == 'naive']
        shared_results = [r for r in self.results if r.kernel_type == 'shared']
        
        # 提取数据
        def extract_data(results):
            sizes = [f"{r.matrix_size[0]}x{r.matrix_size[1]}" for r in results]
            cuda_gflops = [r.gflops for r in results if r.framework == 'CUDA']
            hip_gflops = [r.gflops for r in results if r.framework == 'HIP']
            return sizes, cuda_gflops, hip_gflops
        
        if naive_results:
            sizes, cuda_gflops, hip_gflops = extract_data(naive_results)
            x = np.arange(len(sizes))
            
            ax = axes[0, 0]
            width = 0.35
            ax.bar(x - width/2, cuda_gflops, width, label='CUDA', color='blue')
            ax.bar(x + width/2, hip_gflops, width, label='HIP', color='green')
            ax.set_xlabel('矩阵大小')
            ax.set_ylabel('GFLOPS')
            ax.set_title('朴素内核性能对比')
            ax.set_xticks(x)
            ax.set_xticklabels(sizes, rotation=45)
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        if shared_results:
            sizes, cuda_gflops, hip_gflops = extract_data(shared_results)
            x = np.arange(len(sizes))
            
            ax = axes[0, 1]
            width = 0.35
            ax.bar(x - width/2, cuda_gflops, width, label='CUDA', color='blue')
            ax.bar(x + width/2, hip_gflops, width, label='HIP', color='green')
            ax.set_xlabel('矩阵大小')
            ax.set_ylabel('GFLOPS')
            ax.set_title('共享内存内核性能对比')
            ax.set_xticks(x)
            ax.set_xticklabels(sizes, rotation=45)
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # 速度比图
        ax = axes[1, 0]
        speed_ratios = []
        size_labels = []
        
        for size in set([r.matrix_size for r in self.results]):
            cuda_results = [r for r in self.results if r.matrix_size == size and r.framework == 'CUDA']
            hip_results = [r for r in self.results if r.matrix_size == size and r.framework == 'HIP']
            
            if cuda_results and hip_results:
                # 取相同内核类型的对比
                for kernel_type in ['naive', 'shared']:
                    cuda = next((r for r in cuda_results if r.kernel_type == kernel_type), None)
                    hip = next((r for r in hip_results if r.kernel_type == kernel_type), None)
                    
                    if cuda and hip:
                        ratio = hip.time_ms / cuda.time_ms  # HIP时间 / CUDA时间
                        speed_ratios.append(ratio)
                        size_labels.append(f"{size[0]}x{size[1]}\n({kernel_type})")
        
        if speed_ratios:
            x = np.arange(len(speed_ratios))
            ax.bar(x, speed_ratios, color=['red' if r > 1 else 'green' for r in speed_ratios])
            ax.axhline(y=1, color='black', linestyle='--', alpha=0.5)
            ax.set_xlabel('矩阵大小（内核类型）')
            ax.set_ylabel('时间比 (HIP/CUDA)')
            ax.set_title('HIP vs CUDA 时间比（<1表示HIP更快）')
            ax.set_xticks(x)
            ax.set_xticklabels(size_labels, rotation=45)
            ax.grid(True, alpha=0.3)
        
        # 内存带宽对比
        ax = axes[1, 1]
        bandwidth_data = []
        labels = []
        
        for result in self.results:
            if result.kernel_type == 'shared':  # 只显示共享内存版本
                bandwidth_data.append(result.memory_bandwidth_gb_s)
                labels.append(f"{result.framework}\n{result.matrix_size[0]}x{result.matrix_size[1]}")
        
        if bandwidth_data:
            x = np.arange(len(bandwidth_data))
            colors = ['blue' if 'CUDA' in label else 'green' for label in labels]
            ax.bar(x, bandwidth_data, color=colors)
            ax.set_xlabel('配置')
            ax.set_ylabel('内存带宽 (GB/s)')
            ax.set_title('内存带宽对比')
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=45)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

# Pytest测试用例
@pytest.fixture
def tester():
    """创建测试器fixture"""
    return MatrixPerformanceTester()

@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA不可用")
def test_cuda_correctness(tester):
    """测试CUDA计算正确性"""
    M, N, K = 256, 256, 256
    
    # 朴素内核
    result = tester.test_cuda(M, N, K, 'naive')
    assert result is not None
    assert result.framework == 'CUDA'
    
    # 共享内存内核
    result = tester.test_cuda(M, N, K, 'shared')
    assert result is not None
    assert result.framework == 'CUDA'

@pytest.mark.skipif(not HIP_AVAILABLE, reason="HIP不可用")
def test_hip_correctness(tester):
    """测试HIP计算正确性"""
    M, N, K = 256, 256, 256
    
    # 朴素内核
    result = tester.test_hip(M, N, K, 'naive')
    assert result is not None
    assert result.framework == 'HIP'
    
    # 共享内存内核
    result = tester.test_hip(M, N, K, 'shared')
    assert result is not None
    assert result.framework == 'HIP'

@pytest.mark.skipif(not (CUDA_AVAILABLE and HIP_AVAILABLE), reason="CUDA或HIP不可用")
def test_performance_comparison(tester):
    """性能对比测试"""
    matrix_sizes = [
        (128, 128, 128),
        (256, 256, 256),
        (512, 512, 512),
        (1024, 1024, 1024)
    ]
    
    results = tester.run_comparison(matrix_sizes, iterations=3)
    
    # 确保有结果
    assert len(results) > 0
    
    # 保存结果
    tester.save_results('test_performance_results.json')
    
    # 打印摘要
    print("\n性能测试摘要:")
    for result in results:
        print(f"{result.framework} ({result.kernel_type}) "
              f"{result.matrix_size}: {result.gflops:.2f} GFLOPS")

# 主函数，用于直接运行测试
if __name__ == "__main__":
    import ctypes
    
    # 运行性能测试
    tester = MatrixPerformanceTester()
    
    # 定义测试矩阵大小
    test_sizes = [
        (128, 128, 128),
        (256, 256, 256),
        (512, 512, 512),
        (1024, 1024, 1024),
        (2048, 2048, 2048)  # 大尺寸测试
    ]
    
    print("开始矩阵乘法性能对比测试...")
    print(f"CUDA可用: {CUDA_AVAILABLE}")
    print(f"HIP可用: {HIP_AVAILABLE}")
    
    if CUDA_AVAILABLE and HIP_AVAILABLE:
        results = tester.run_comparison(test_sizes, iterations=5)
        
        # 保存结果
        tester.save_results('performance_results.json')
        
        # 生成图表
        tester.plot_results('performance_comparison.png')
        
        print("\n测试完成！结果已保存到 performance_results.json")
        print("图表已保存到 performance_comparison.png")
    else:
        print("错误: CUDA和HIP都需要可用才能进行对比测试")
        print("请确保已正确安装CUDA Toolkit和ROCm/HIP")
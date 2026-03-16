#!/usr/bin/env python3
"""
运行完整的性能基准测试
"""

import sys
import os
from pathlib import Path
import json
import argparse
from datetime import datetime

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from tests.test_matrix_performance import MatrixPerformanceTester

def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='运行矩阵乘法性能基准测试')
    parser.add_argument('--sizes', type=str, default='256,512,1024,2048',
                       help='测试矩阵大小（逗号分隔的整数）')
    parser.add_argument('--iterations', type=int, default=10,
                       help='每个测试的迭代次数')
    parser.add_argument('--output', type=str, default='benchmark_results',
                       help='输出目录')
    parser.add_argument('--warmup', type=int, default=3,
                       help='预热迭代次数')
    parser.add_argument('--kernel-types', type=str, default='naive,shared',
                       help='测试的内核类型（逗号分隔）')
    
    return parser.parse_args()

def main():
    """主函数"""
    args = parse_arguments()
    
    # 创建输出目录
    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)
    
    # 生成时间戳
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # 解析矩阵大小
    sizes = [int(s.strip()) for s in args.sizes.split(',')]
    matrix_sizes = [(s, s, s) for s in sizes]
    
    # 解析内核类型
    kernel_types = [k.strip() for k in args.kernel_types.split(',')]
    
    print("=" * 60)
    print("矩阵乘法性能基准测试")
    print(f"时间: {timestamp}")
    print(f"矩阵大小: {sizes}")
    print(f"迭代次数: {args.iterations}")
    print(f"内核类型: {kernel_types}")
    print("=" * 60)
    
    # 创建测试器
    tester = MatrixPerformanceTester()
    
    # 预热运行
    print("\n预热运行...")
    for _ in range(args.warmup):
        tester.test_cuda(128, 128, 128, 'naive')
        tester.test_hip(128, 128, 128, 'naive')
    
    # 运行基准测试
    print("\n开始基准测试...")
    results = tester.run_comparison(matrix_sizes, args.iterations)
    
    # 保存结果
    results_file = output_dir / f"benchmark_results_{timestamp}.json"
    tester.save_results(str(results_file))
    
    # 生成图表
    chart_file = output_dir / f"performance_chart_{timestamp}.png"
    tester.plot_results(str(chart_file))
    
    # 生成摘要报告
    generate_summary_report(results, output_dir / f"summary_{timestamp}.md")
    
    print(f"\n基准测试完成！")
    print(f"结果文件: {results_file}")
    print(f"图表文件: {chart_file}")

def generate_summary_report(results, output_file):
    """生成摘要报告"""
    with open(output_file, 'w') as f:
        f.write("# 矩阵乘法性能基准测试报告\n\n")
        f.write("## 测试配置\n")
        f.write("- 测试时间: " + datetime.now().strftime('%Y-%m-%d %H:%M:%S') + "\n")
        f.write("- 硬件平台: NVIDIA GPU\n")
        f.write("- 软件栈: CUDA + HIP (ROCm)\n\n")
        
        f.write("## 性能摘要\n")
        f.write("| 框架 | 内核类型 | 矩阵大小 | 平均时间 (ms) | GFLOPS | 内存带宽 (GB/s) |\n")
        f.write("|------|----------|----------|---------------|--------|-----------------|\n")
        
        for result in results:
            f.write(f"| {result.framework} | {result.kernel_type} | "
                   f"{result.matrix_size[0]}x{result.matrix_size[1]} | "
                   f"{result.time_ms:.2f} | {result.gflops:.2f} | "
                   f"{result.memory_bandwidth_gb_s:.2f} |\n")
        
        f.write("\n## 关键发现\n")
        
        # 分析性能差异
        cuda_results = [r for r in results if r.framework == 'CUDA']
        hip_results = [r for r in results if r.framework == 'HIP']
        
        if cuda_results and hip_results:
            f.write("\n### HIP vs CUDA 性能对比\n")
            
            for kernel_type in ['naive', 'shared']:
                cuda_kernel = [r for r in cuda_results if r.kernel_type == kernel_type]
                hip_kernel = [r for r in hip_results if r.kernel_type == kernel_type]
                
                if cuda_kernel and hip_kernel:
                    # 计算平均性能比
                    ratios = []
                    for c, h in zip(sorted(cuda_kernel, key=lambda x: x.matrix_size),
                                   sorted(hip_kernel, key=lambda x: x.matrix_size)):
                        if c.matrix_size == h.matrix_size:
                            ratio = h.time_ms / c.time_ms
                            ratios.append(ratio)
                    
                    if ratios:
                        avg_ratio = sum(ratios) / len(ratios)
                        f.write(f"- **{kernel_type}内核**: HIP平均耗时是CUDA的{avg_ratio:.2f}倍\n")
                        
                        if avg_ratio < 1:
                            f.write(f"  - HIP比CUDA快{(1-avg_ratio)*100:.1f}%\n")
                        else:
                            f.write(f"  - CUDA比HIP快{(avg_ratio-1)*100:.1f}%\n")

if __name__ == "__main__":
    main()
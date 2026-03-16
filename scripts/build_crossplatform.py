#!/usr/bin/env python3
"""
跨平台构建脚本 - 支持Linux/WSL2/Windows
"""

import os
import sys
import platform
import subprocess
import argparse
from pathlib import Path

class CrossPlatformBuilder:
    """跨平台构建器"""
    
    def __init__(self):
        self.system = platform.system()
        self.is_wsl = False
        self.detect_environment()
        
    def detect_environment(self):
        """检测运行环境"""
        print(f"检测到系统: {self.system}")
        
        # 检测WSL
        if self.system == "Linux":
            try:
                with open("/proc/version", "r") as f:
                    if "microsoft" in f.read().lower():
                        self.is_wsl = True
                        print("✓ 运行在WSL2环境中")
            except:
                pass
    
    def build_in_wsl(self, build_type="Release"):
        """在WSL中构建"""
        print("在WSL中构建项目...")
        
        build_dir = Path("build_wsl")
        build_dir.mkdir(exist_ok=True)
        
        cmake_cmd = [
            "cmake", "..",
            f"-DCMAKE_BUILD_TYPE={build_type}",
            "-DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda",
            "-DHIP_PATH=/opt/rocm",
            "-DPYTHON_EXECUTABLE=/usr/bin/python3"
        ]
        
        # 运行CMake
        subprocess.run(cmake_cmd, cwd=build_dir, check=True)
        
        # 编译
        subprocess.run(["make", "-j$(nproc)"], cwd=build_dir, check=True)
        
        # 复制库文件
        lib_dir = Path("lib_wsl")
        lib_dir.mkdir(exist_ok=True)
        
        for so_file in build_dir.glob("*.so"):
            so_file.rename(lib_dir / so_file.name)
        
        print(f"构建完成！库文件在: {lib_dir.absolute()}")
    
    def build_in_windows(self, build_type="Release"):
        """在Windows中构建（使用Visual Studio）"""
        print("在Windows中构建项目...")
        
        # 检查Visual Studio
        vs_paths = [
            r"C:\Program Files\Microsoft Visual Studio\2022\Community",
            r"C:\Program Files\Microsoft Visual Studio\2019\Community",
            r"C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools"
        ]
        
        vs_path = None
        for path in vs_paths:
            if os.path.exists(path):
                vs_path = path
                break
        
        if not vs_path:
            print("错误: 未找到Visual Studio安装")
            print("请安装Visual Studio 2019或2022，并包含C++和CUDA组件")
            sys.exit(1)
        
        build_dir = Path("build_windows")
        build_dir.mkdir(exist_ok=True)
        
        # 使用CMake生成Visual Studio项目
        cmake_cmd = [
            "cmake", "..",
            f"-DCMAKE_BUILD_TYPE={build_type}",
            "-A", "x64",
            "-T", "host=x64",
            "-DCUDA_TOOLKIT_ROOT_DIR=" + os.environ.get("CUDA_PATH", "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.4"),
            "-DPYTHON_EXECUTABLE=" + sys.executable
        ]
        
        # 运行CMake
        subprocess.run(cmake_cmd, cwd=build_dir, shell=True, check=True)
        
        # 编译
        sln_file = list(build_dir.glob("*.sln"))[0]
        subprocess.run([
            "msbuild", sln_file,
            "/p:Configuration=Release",
            "/p:Platform=x64",
            "/m"
        ], cwd=build_dir, shell=True, check=True)
        
        print(f"构建完成！")
    
    def build_in_docker(self, build_type="Release"):
        """使用Docker构建"""
        print("使用Docker构建项目...")
        
        dockerfile = """
FROM nvidia/cuda:12.4.0-devel-ubuntu22.04

# 安装依赖
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    python3 \
    python3-pip \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

# 安装ROCm/HIP
RUN wget -q -O - https://repo.radeon.com/rocm/rocm.gpg.key | apt-key add - && \
    echo "deb [arch=amd64] https://repo.radeon.com/rocm/apt/debian/ jammy main" | tee /etc/apt/sources.list.d/rocm.list && \
    apt-get update && apt-get install -y hip-runtime-nvidia hip-dev

WORKDIR /app
COPY . .

# 构建项目
RUN mkdir build && cd build && \
    cmake .. -DCMAKE_BUILD_TYPE=Release && \
    make -j$(nproc)
"""
        
        # 写入Dockerfile
        with open("Dockerfile", "w") as f:
            f.write(dockerfile)
        
        # 构建Docker镜像
        subprocess.run([
            "docker", "build", "-t", "rocm-cuda-bench", "."
        ], check=True)
        
        print("Docker镜像构建完成！")
        print("运行: docker run --gpus all -it rocm-cuda-bench")
    
    def run(self):
        """主运行函数"""
        parser = argparse.ArgumentParser(description="跨平台构建脚本")
        parser.add_argument("--mode", choices=["wsl", "windows", "docker", "auto"],
                          default="auto", help="构建模式")
        parser.add_argument("--type", choices=["Debug", "Release", "RelWithDebInfo"],
                          default="Release", help="构建类型")
        
        args = parser.parse_args()
        
        mode = args.mode
        if mode == "auto":
            if self.is_wsl:
                mode = "wsl"
            elif self.system == "Windows":
                mode = "windows"
            elif self.system == "Linux" and not self.is_wsl:
                mode = "docker"
            else:
                print(f"不支持的系统: {self.system}")
                sys.exit(1)
        
        print(f"使用构建模式: {mode}")
        
        if mode == "wsl":
            self.build_in_wsl(args.type)
        elif mode == "windows":
            self.build_in_windows(args.type)
        elif mode == "docker":
            self.build_in_docker(args.type)

if __name__ == "__main__":
    builder = CrossPlatformBuilder()
    builder.run()
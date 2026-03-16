#!/bin/bash
# WSL2中安装CUDA Toolkit

set -e

echo "=== 在WSL2中安装CUDA Toolkit ==="

# 1. 检查Windows NVIDIA驱动版本
echo "1. 检查Windows NVIDIA驱动..."
echo "请确保已在Windows中安装NVIDIA驱动版本510+"
echo "可以从 https://developer.nvidia.com/cuda/wsl 下载"

# 2. 添加NVIDIA仓库
echo "2. 配置NVIDIA仓库..."
wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update

# 3. 安装CUDA Toolkit
echo "3. 安装CUDA Toolkit..."
sudo apt-get install -y cuda-toolkit-12-4  # 根据需求调整版本

# 4. 设置环境变量
echo "4. 配置环境变量..."
cat >> ~/.bashrc << 'EOF'
# CUDA Paths
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export CUDA_HOME=/usr/local/cuda
EOF

source ~/.bashrc

# 5. 验证安装
echo "5. 验证CUDA安装..."
nvcc --version
nvidia-smi

echo "=== CUDA Toolkit 安装完成 ==="
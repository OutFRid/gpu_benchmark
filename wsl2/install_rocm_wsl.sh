#!/bin/bash
# WSL2中安装ROCm/HIP（NVIDIA后端）

set -e

echo "=== 在WSL2中安装ROCm/HIP（NVIDIA后端） ==="

# 1. 添加AMD ROCm仓库
echo "1. 配置ROCm仓库..."
wget -q -O - https://repo.radeon.com/rocm/rocm.gpg.key | sudo apt-key add -
echo "deb [arch=amd64] https://repo.radeon.com/rocm/apt/debian/ jammy main" | sudo tee /etc/apt/sources.list.d/rocm.list

# 2. 安装依赖
echo "2. 安装依赖..."
sudo apt update
sudo apt install -y libnuma-dev build-essential

# 3. 安装HIP运行时（NVIDIA后端）
echo "3. 安装HIP for NVIDIA..."
# 注意：在WSL2中可能需要特定的包名
sudo apt install -y hip-runtime-nvidia hip-dev

# 4. 配置HIP使用NVIDIA后端
echo "4. 配置HIP使用NVIDIA后端..."
cat >> ~/.bashrc << 'EOF'
# HIP Configuration for NVIDIA
export HIP_PLATFORM=nvidia
export HIP_COMPILER=nvcc
export HIP_RUNTIME=cuda
export HIP_PATH=/opt/rocm/hip
export PATH=$HIP_PATH/bin:$PATH
EOF

source ~/.bashrc

# 5. 验证安装
echo "5. 验证HIP安装..."
hipconfig --full

echo "=== ROCm/HIP 安装完成 ==="
echo "重要：HIP已配置为使用NVIDIA CUDA后端"
#!/bin/bash
# 设置环境脚本

set -e

echo "设置矩阵乘法性能测试环境..."

# 检查系统要求
echo "检查系统要求..."

# 检查GPU
if command -v nvidia-smi &> /dev/null; then
    echo "✓ 检测到NVIDIA GPU"
    nvidia-smi --query-gpu=name,memory.total --format=csv
else
    echo "✗ 未检测到NVIDIA GPU"
    exit 1
fi

# 检查CUDA
if command -v nvcc &> /dev/null; then
    CUDA_VERSION=$(nvcc --version | grep "release" | awk '{print $6}')
    echo "✓ 检测到CUDA版本: $CUDA_VERSION"
else
    echo "✗ 未检测到CUDA Toolkit"
    echo "请从 https://developer.nvidia.com/cuda-downloads 安装CUDA"
    exit 1
fi

# 检查HIP
if command -v hipcc &> /dev/null; then
    HIP_VERSION=$(hipcc --version | grep "HIP version" | awk '{print $4}')
    echo "✓ 检测到HIP版本: $HIP_VERSION"
    
    # 设置HIP平台为NVIDIA
    export HIP_PLATFORM=nvidia
    echo "设置 HIP_PLATFORM=nvidia"
else
    echo "✗ 未检测到HIP"
    echo "安装ROCm/HIP..."
    
    # 根据系统安装ROCm
    if [[ -f /etc/os-release ]]; then
        source /etc/os-release
        if [[ "$ID" == "ubuntu" ]]; then
            # Ubuntu安装
            wget -q -O - https://repo.radeon.com/rocm/rocm.gpg.key | sudo apt-key add -
            echo "deb [arch=amd64] https://repo.radeon.com/rocm/apt/debian/ $VERSION_CODENAME main" | sudo tee /etc/apt/sources.list.d/rocm.list
            sudo apt update
            sudo apt install -y rocm-dev
        elif [[ "$ID" == "centos" || "$ID" == "rhel" ]]; then
            # CentOS/RHEL安装
            sudo yum install -y https://repo.radeon.com/rocm/yum/5.7/centos8/x86_64/rocm-5.7.0-5.el8.x86_64.rpm
        else
            echo "不支持的系统: $ID"
            echo "请手动安装ROCm: https://rocm.docs.amd.com"
            exit 1
        fi
    fi
fi

# 检查Python
if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version | awk '{print $2}')
    echo "✓ 检测到Python版本: $PYTHON_VERSION"
else
    echo "✗ 未检测到Python3"
    exit 1
fi

# 安装Python依赖
echo "安装Python依赖..."
python3 -m pip install --upgrade pip
python3 -m pip install numpy pytest matplotlib

# 创建虚拟环境（可选）
if [[ ! -d "venv" ]]; then
    echo "创建Python虚拟环境..."
    python3 -m venv venv
    source venv/bin/activate
    python3 -m pip install --upgrade pip
    python3 -m pip install numpy pytest matplotlib
fi

echo "环境设置完成！"
echo ""
echo "下一步："
echo "1. 运行构建脚本: ./scripts/build.sh"
echo "2. 运行测试: pytest tests/ -v"
echo "3. 运行基准测试: python benchmarks/run_benchmarks.py"
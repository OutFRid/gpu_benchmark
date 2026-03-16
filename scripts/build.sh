#!/bin/bash
# 构建脚本

set -e

echo "开始构建矩阵乘法性能测试项目..."

# 创建构建目录
BUILD_DIR="build"
if [[ ! -d "$BUILD_DIR" ]]; then
    mkdir -p "$BUILD_DIR"
fi

cd "$BUILD_DIR"

# 运行CMake
echo "运行CMake..."
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda \
    -DHIP_PATH=/opt/rocm \
    -DPYTHON_EXECUTABLE=$(which python3)

# 获取CPU核心数
NPROC=$(nproc)

# 编译
echo "编译项目..."
make -j$NPROC

# 复制库文件
echo "复制库文件..."
cd ..
if [[ ! -d "lib" ]]; then
    mkdir -p "lib"
fi

cp build/lib/*.so lib/ 2>/dev/null || true

echo "构建完成！"
echo ""
echo "库文件位置: $(pwd)/lib"
echo "测试可执行文件: $(pwd)/build/bin/"
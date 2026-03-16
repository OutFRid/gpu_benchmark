# 安装WSL2环境
param(
    [string]$Distro = "Ubuntu-22.04",
    [string]$Username = "gpuuser",
    [string]$Password = "Password123!"
)

Write-Host "=== ROCm vs CUDA 矩阵乘法性能测试 - WSL2环境安装 ===" -ForegroundColor Cyan

# 1. 启用WSL功能
Write-Host "`n1. 启用Windows子系统 for Linux..." -ForegroundColor Yellow
dism.exe /online /enable-feature /featurename:Microsoft-Windows-Subsystem-Linux /all /norestart
dism.exe /online /enable-feature /featurename:VirtualMachinePlatform /all /norestart

Write-Host "请重启计算机后继续安装" -ForegroundColor Red
Read-Host "按Enter继续（如果已重启）"

# 2. 设置WSL2为默认版本
Write-Host "`n2. 设置WSL2为默认版本..." -ForegroundColor Yellow
wsl --set-default-version 2

# 3. 安装Linux发行版
Write-Host "`n3. 安装 $Distro ..." -ForegroundColor Yellow
wsl --install -d $Distro

# 4. 等待安装完成
Start-Sleep -Seconds 10

# 5. 设置Linux用户
Write-Host "`n4. 设置Linux用户账户..." -ForegroundColor Yellow
$wslCommand = @"
#!/bin/bash
# 更新系统
sudo apt update && sudo apt upgrade -y
                                               
# 创建新用户（如果不存在）
if ! id "$Username" &>/dev/null; then
    sudo useradd -m -s /bin/bash "$Username"
    echo "$Username:$Password" | sudo chpasswd
    sudo usermod -aG sudo "$Username"
fi

# 安装基础工具
sudo apt install -y build-essential cmake python3 python3-pip git curl wget

echo "WSL2基础环境安装完成！"
"@

# 执行WSL命令
$wslCommand | wsl -d $Distro bash

Write-Host "`n=== WSL2基础环境安装完成 ===" -ForegroundColor Green
Write-Host "请继续安装NVIDIA驱动和CUDA工具包" -ForegroundColor Yellow
#!/bin/bash
# AutoDL 多卡测试脚本
# 使用方法: 租好机器后, git clone 你的 repo, cd projects/nccl-allreduce, bash run_autodl.sh

set -e

echo "=== 环境信息 ==="
nvidia-smi --query-gpu=name,memory.total,pci.bus_id --format=csv
echo ""
nvcc --version | grep release
echo ""

# 检测 GPU 数量和架构
NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
echo "检测到 $NUM_GPUS 个 GPU"

# 根据 GPU 型号选择架构
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
if echo "$GPU_NAME" | grep -q "A100"; then
    ARCH=sm_80
elif echo "$GPU_NAME" | grep -q "A800"; then
    ARCH=sm_80
elif echo "$GPU_NAME" | grep -q "V100"; then
    ARCH=sm_70
elif echo "$GPU_NAME" | grep -q "3090"; then
    ARCH=sm_86
elif echo "$GPU_NAME" | grep -q "4090"; then
    ARCH=sm_89
else
    ARCH=sm_80
    echo "未识别 GPU: $GPU_NAME, 默认使用 sm_80"
fi
echo "使用架构: $ARCH"
echo ""

# 安装 NCCL (如果没有)
if ! ldconfig -p | grep -q libnccl; then
    echo "安装 NCCL..."
    apt-get update -qq && apt-get install -y -qq libnccl-dev libnccl2
fi

# 编译
echo "=== 编译 ==="
make clean
make with-nccl ARCH=$ARCH
echo "编译完成"
echo ""

# ============ 测试 1: 正确性验证 ============
echo "=== 测试 1: Ring AllReduce 正确性验证 (单卡多线程) ==="
./ring_allreduce 4 4194304
echo ""

echo "=== 测试 2: Multi-GPU Ring AllReduce 正确性验证 ==="
./multi_gpu_ring 0 4194304 4
echo ""

echo "=== 测试 3: NCCL Benchmark 正确性验证 ==="
./nccl_benchmark 0 4194304 10
echo ""

# ============ 测试 4: 性能 Sweep ============
echo "=========================================="
echo "=== 测试 4: Bandwidth Sweep 对比 ==="
echo "=========================================="
echo ""

printf "%-12s %-12s %-12s %-14s %-14s %-8s\n" "Floats" "Custom(ms)" "NCCL(ms)" "Custom_BusBW" "NCCL_BusBW" "Ratio"
printf "%-12s %-12s %-12s %-14s %-14s %-8s\n" "------" "----------" "--------" "------------" "----------" "-----"

for size in 256 1024 4096 16384 65536 262144 1048576 4194304 16777216; do
    # Custom ring
    c_out=$(./multi_gpu_ring 0 $size 4 2>&1)
    c_ms=$(echo "$c_out" | grep "Time (max)" | awk '{print $3}')
    c_bw=$(echo "$c_out" | grep "BusBW" | awk '{print $2}')

    # NCCL
    n_out=$(./nccl_benchmark 0 $size 100 2>&1)
    n_ms=$(echo "$n_out" | grep "Latency" | awk '{print $2}')
    n_bw=$(echo "$n_out" | grep "BusBW" | awk '{print $2}')

    # Ratio
    if [ -n "$c_bw" ] && [ -n "$n_bw" ]; then
        ratio=$(echo "$c_bw $n_bw" | awk '{if($2>0) printf "%.1f%%", $1/$2*100; else print "N/A"}')
    else
        ratio="N/A"
    fi

    printf "%-12d %-12s %-12s %-14s %-14s %-8s\n" "$size" "${c_ms:-N/A}" "${n_ms:-N/A}" "${c_bw:-N/A}" "${n_bw:-N/A}" "$ratio"
done

echo ""

# ============ 测试 5: 不同 pipeline 深度对比 ============
echo "=========================================="
echo "=== 测试 5: Pipeline 深度对比 (4M floats) ==="
echo "=========================================="
echo ""

printf "%-12s %-12s %-12s\n" "Pipelines" "Time(ms)" "BusBW(GB/s)"
printf "%-12s %-12s %-12s\n" "---------" "--------" "-----------"

for pipes in 1 2 4 8 16; do
    out=$(./multi_gpu_ring 0 4194304 $pipes 2>&1)
    t_ms=$(echo "$out" | grep "Time (max)" | awk '{print $3}')
    bw=$(echo "$out" | grep "BusBW" | awk '{print $2}')
    printf "%-12d %-12s %-12s\n" "$pipes" "${t_ms:-N/A}" "${bw:-N/A}"
done

echo ""

# ============ 测试 6: nsys profiling (可选) ============
echo "=========================================="
echo "=== 测试 6: nsys Profiling (单次 4M floats) ==="
echo "=========================================="
echo ""

if command -v nsys &> /dev/null; then
    echo "运行 nsys profile..."
    nsys profile --stats=true --force-overwrite=true -o ring_profile ./multi_gpu_ring 0 4194304 4 2>&1 | tail -30
    echo ""
    echo "Profile 文件已保存: ring_profile.nsys-rep"
    echo "可以下载后用 Nsight Systems GUI 打开查看 timeline"
else
    echo "nsys 未安装, 跳过 profiling"
    echo "可手动安装: apt-get install nsight-systems-cli"
fi

echo ""
echo "=== 所有测试完成 ==="
echo "请将以上输出复制保存，用于填充 RESULTS.md"

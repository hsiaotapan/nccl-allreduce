# Ring AllReduce — 从零实现到对标 NCCL

手写 Ring AllReduce 的完整实现，覆盖单机 IPC 和多卡 P2P 两种场景，并与 NCCL 官方实现做性能对比。

## 项目结构

| 文件 | 说明 |
|------|------|
| `ring_allreduce.cu` | 单卡多进程版：fork + CUDA IPC + sense-reversing barrier |
| `multi_gpu_ring.cu` | 多卡版：pthread + cudaMemcpyPeer P2P 直传 |
| `nccl_benchmark.cu` | NCCL 官方 AllReduce 基准测试 |
| `Makefile` | 编译 + bench/sweep 自动化 |

## 算法原理

Ring AllReduce 分两阶段，总通信量为 `2 * (N-1)/N * DataSize`（带宽最优）：

### Phase 1: Scatter-Reduce (N-1 步)
- 数据切为 N 个 chunk
- 每步每个 rank 从前驱 (rank-1) 读取一个 chunk，与本地 reduce (sum)
- 结束时每个 rank 拥有一个 chunk 的全局 reduce 结果

### Phase 2: Allgather (N-1 步)
- 每步每个 rank 从前驱读取已完成的 chunk
- 结束时所有 rank 拥有完整的全局 reduce 结果

## 技术要点

- **进程间通信**: `cudaIpcGetMemHandle` / `cudaIpcOpenMemHandle` 实现跨进程 GPU 内存共享
- **Sense-reversing barrier**: 解决简单计数器 barrier 的 race condition
- **P2P 直传**: `cudaMemcpyPeer` 通过 NVLink/PCIe 直接 GPU-to-GPU
- **CUDA Events 精确计时**: NCCL benchmark 使用 cudaEvent 避免 CPU 时间测量误差
- **Bus Bandwidth 计算**: `BusBW = AlgBW * 2*(N-1)/N`，反映链路实际利用率

## 编译


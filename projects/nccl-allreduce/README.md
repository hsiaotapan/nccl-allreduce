# Ring AllReduce — 从零实现到对标 NCCL

手写 Ring AllReduce 的完整实现，覆盖单机 IPC 和多卡 P2P 两种场景，并与 NCCL 官方实现做性能对比。

## 项目动机

深入理解 GPU 集群中集合通信的核心算法和实现细节，为 AI 训练/推理基础设施开发打下实践基础。

## 项目结构

| 文件 | 说明 |
|------|------|
| `ring_allreduce.cu` | 单卡多进程版：fork + CUDA IPC + sense-reversing barrier + CUDA Event profiling |
| `multi_gpu_ring.cu` | 多卡版：pthread + cudaMemcpyPeer P2P + multi-stream pipeline |
| `nccl_benchmark.cu` | NCCL 官方 AllReduce 基准测试 |
| `Makefile` | 编译 + bench/sweep 自动化 |

## 算法原理

Ring AllReduce 分两阶段，总通信量为 `2 * (N-1)/N * DataSize`（带宽最优）：

### Phase 1: Scatter-Reduce (N-1 步)

# Ring AllReduce 实现

从零实现 Ring AllReduce，对标 NCCL 官方实现。

## 文件说明

| 文件 | 说明 |
|------|------|
| `ring_allreduce.cu` | 单机单卡多进程版本，CUDA IPC 通信 |
| `multi_gpu_ring.cu` | 多卡版本，cudaMemcpyPeer P2P 通信 |
| `nccl_benchmark.cu` | NCCL 官方 AllReduce benchmark 对比 |

## 算法

Ring AllReduce 分两阶段：

1. **Scatter-Reduce**: 每个 rank 持有数据被分为 N 个 chunk。经过 N-1 步，每个 rank 上有一个 chunk 包含所有 rank 该 chunk 的 sum。
2. **Allgather**: 经过 N-1 步，将已 reduce 好的 chunk 广播到所有 rank。

总通信量: `2 * (N-1)/N * DataSize`，与 rank 数无关（带宽最优）。

## 编译


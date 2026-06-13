#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <pthread.h>
#include <sys/time.h>
#include <math.h>

#define CHECK_CUDA(call)                                                         \
    do {                                                                          \
        cudaError_t err = call;                                                  \
        if (err != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error at %s:%d: %s\n",                         \
                    __FILE__, __LINE__, cudaGetErrorString(err));                 \
            exit(1);                                                              \
        }                                                                        \
    } while (0)

// ============ CUDA Kernels ============

__global__ void reduce_sum_kernel(float* dst, const float* src, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[idx] += src[idx];
    }
}

__global__ void reduce_sum_vec4_kernel(float4* dst, const float4* src, int count4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count4) {
        float4 a = dst[idx];
        float4 b = src[idx];
        a.x += b.x;
        a.y += b.y;
        a.z += b.z;
        a.w += b.w;
        dst[idx] = a;
    }
}

static void launch_reduce(float* dst, const float* src, int count, cudaStream_t stream) {
    if (count % 4 == 0 && ((uintptr_t)dst % 16 == 0) && ((uintptr_t)src % 16 == 0)) {
        int count4 = count / 4;
        dim3 block(256);
        dim3 grid((count4 + 255) / 256);
        reduce_sum_vec4_kernel<<<grid, block, 0, stream>>>(
            (float4*)dst, (const float4*)src, count4);
    } else {
        dim3 block(256);
        dim3 grid((count + 255) / 256);
        reduce_sum_kernel<<<grid, block, 0, stream>>>(dst, src, count);
    }
}

// ============ Shared Context ============

struct GlobalContext {
    float* d_bufs[8];
    int num_ranks;
    int count;
    int num_pipelines;  // number of sub-chunks for pipelining
    pthread_barrier_t barrier;
    double elapsed_ms[8];
};

struct ThreadArg {
    int rank;
    GlobalContext* ctx;
};

// ============ Ring AllReduce with Pipeline ============
//
// Scatter-reduce phase (step k, rank r):
//   chunk_idx = (r - 1 - k + N) % N
//   read prev_rank's chunk[chunk_idx], reduce into own chunk[chunk_idx]
//
// Allgather phase (step k, rank r):
//   chunk_idx = (r - k + N) % N
//   copy prev_rank's chunk[chunk_idx] into own chunk[chunk_idx]

void* ring_allreduce_thread(void* arg) {
    ThreadArg* targ = (ThreadArg*)arg;
    int rank = targ->rank;
    GlobalContext* ctx = targ->ctx;

    int num_ranks = ctx->num_ranks;
    int count = ctx->count;
    int chunk_size = count / num_ranks;
    int num_pipes = ctx->num_pipelines;
    int pipe_size = chunk_size / num_pipes;

    CHECK_CUDA(cudaSetDevice(rank));

    // Enable peer access
    for (int r = 0; r < num_ranks; r++) {
        if (r != rank) {
            int can_access;
            CHECK_CUDA(cudaDeviceCanAccessPeer(&can_access, rank, r));
            if (can_access) {
                cudaDeviceEnablePeerAccess(r, 0);
            }
        }
    }

    float* d_buf;
    CHECK_CUDA(cudaMalloc(&d_buf, count * sizeof(float)));

    float* h_buf = (float*)malloc(count * sizeof(float));
    for (int i = 0; i < count; i++) h_buf[i] = (float)(rank + 1);
    CHECK_CUDA(cudaMemcpy(d_buf, h_buf, count * sizeof(float), cudaMemcpyHostToDevice));

    // Publish buffer pointer
    ctx->d_bufs[rank] = d_buf;
    pthread_barrier_wait(&ctx->barrier);

    float* d_tmp;
    CHECK_CUDA(cudaMalloc(&d_tmp, chunk_size * sizeof(float)));

    // Create two streams for pipeline overlap
    cudaStream_t stream_cpy, stream_comp;
    CHECK_CUDA(cudaStreamCreate(&stream_cpy));
    CHECK_CUDA(cudaStreamCreate(&stream_comp));

    // Events for profiling
    cudaEvent_t ev_start, ev_end;
    CHECK_CUDA(cudaEventCreate(&ev_start));
    CHECK_CUDA(cudaEventCreate(&ev_end));

    int prev_rank = (rank - 1 + num_ranks) % num_ranks;

    // Warmup P2P path
    for (int w = 0; w < 5; w++) {
        CHECK_CUDA(cudaMemcpyPeerAsync(d_tmp, rank,
                    ctx->d_bufs[prev_rank], prev_rank,
                    chunk_size * sizeof(float), stream_cpy));
        CHECK_CUDA(cudaStreamSynchronize(stream_cpy));
    }
    pthread_barrier_wait(&ctx->barrier);

    // Reset data
    CHECK_CUDA(cudaMemcpy(d_buf, h_buf, count * sizeof(float), cudaMemcpyHostToDevice));
    pthread_barrier_wait(&ctx->barrier);

    CHECK_CUDA(cudaEventRecord(ev_start, stream_cpy));

    // ============ Phase 1: Scatter-Reduce with Pipeline ============
    for (int step = 0; step < num_ranks - 1; step++) {
        int chunk_idx = (rank - 1 - step + num_ranks) % num_ranks;
        int offset = chunk_idx * chunk_size;

        for (int p = 0; p < num_pipes; p++) {
            int pipe_offset = p * pipe_size;

            // Async copy sub-chunk from prev rank's same chunk
            CHECK_CUDA(cudaMemcpyPeerAsync(
                d_tmp + pipe_offset, rank,
                ctx->d_bufs[prev_rank] + offset + pipe_offset, prev_rank,
                pipe_size * sizeof(float), stream_cpy));

            // Synchronize copy before compute on this sub-chunk
            CHECK_CUDA(cudaStreamSynchronize(stream_cpy));

            // Reduce into local buffer at same chunk index
            launch_reduce(d_buf + offset + pipe_offset,
                         d_tmp + pipe_offset, pipe_size, stream_comp);
        }

        CHECK_CUDA(cudaStreamSynchronize(stream_comp));
        pthread_barrier_wait(&ctx->barrier);
    }

    // ============ Phase 2: Allgather with Pipeline ============
    for (int step = 0; step < num_ranks - 1; step++) {
        int chunk_idx = (rank - step + num_ranks) % num_ranks;
        int offset = chunk_idx * chunk_size;

        for (int p = 0; p < num_pipes; p++) {
            int pipe_offset = p * pipe_size;
            CHECK_CUDA(cudaMemcpyPeerAsync(
                d_buf + offset + pipe_offset, rank,
                ctx->d_bufs[prev_rank] + offset + pipe_offset, prev_rank,
                pipe_size * sizeof(float), stream_cpy));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream_cpy));
        pthread_barrier_wait(&ctx->barrier);
    }

    CHECK_CUDA(cudaEventRecord(ev_end, stream_cpy));
    CHECK_CUDA(cudaEventSynchronize(ev_end));

    float elapsed;
    CHECK_CUDA(cudaEventElapsedTime(&elapsed, ev_start, ev_end));
    ctx->elapsed_ms[rank] = elapsed;

    // Verify
    CHECK_CUDA(cudaMemcpy(h_buf, d_buf, count * sizeof(float), cudaMemcpyDeviceToHost));
    float expected = (float)(num_ranks * (num_ranks + 1)) / 2.0f;
    int errors = 0;
    for (int i = 0; i < count; i++) {
        if (fabsf(h_buf[i] - expected) > 1e-5f) errors++;
    }
    if (errors == 0)
        printf("GPU %d: PASSED [%.2f ms]\n", rank, elapsed);
    else
        printf("GPU %d: FAILED (%d/%d errors, got=%.2f expected=%.2f)\n",
               rank, errors, count, h_buf[0], expected);

    CHECK_CUDA(cudaEventDestroy(ev_start));
    CHECK_CUDA(cudaEventDestroy(ev_end));
    CHECK_CUDA(cudaStreamDestroy(stream_cpy));
    CHECK_CUDA(cudaStreamDestroy(stream_comp));
    CHECK_CUDA(cudaFree(d_tmp));
    CHECK_CUDA(cudaFree(d_buf));
    free(h_buf);
    return NULL;
}

int main(int argc, char** argv) {
    int num_gpus;
    CHECK_CUDA(cudaGetDeviceCount(&num_gpus));
    printf("Found %d GPUs\n", num_gpus);

    if (num_gpus < 2) {
        printf("Need at least 2 GPUs for multi-GPU ring allreduce\n");
        return 1;
    }

    int num_ranks = num_gpus;
    int count = 4 * 1024 * 1024; // 4M floats = 16MB
    int num_pipelines = 4;       // sub-chunks for pipeline overlap

    if (argc > 1) num_ranks = atoi(argv[1]);
    if (argc > 2) count = atoi(argv[2]);
    if (argc > 3) num_pipelines = atoi(argv[3]);
    if (num_ranks <= 0) num_ranks = num_gpus;
    if (num_ranks > num_gpus) num_ranks = num_gpus;
    if (num_ranks > 8) num_ranks = 8;
    count = (count / (num_ranks * num_pipelines)) * (num_ranks * num_pipelines);

    int chunk_size = count / num_ranks;
    int pipe_size = chunk_size / num_pipelines;

    printf("=== Multi-GPU Ring AllReduce (P2P + Pipeline) ===\n");
    printf("GPUs: %d, Elements: %d, Data: %.2f MB\n",
           num_ranks, count, count * sizeof(float) / (1024.0f * 1024.0f));
    printf("Chunk: %d floats (%.2f KB), Pipelines: %d, Pipe size: %d floats\n",
           chunk_size, chunk_size * sizeof(float) / 1024.0f, num_pipelines, pipe_size);
    printf("Theoretical comm: 2*(N-1)/N * %.2f MB = %.2f MB\n",
           count * sizeof(float) / (1024.0 * 1024.0),
           2.0 * (num_ranks - 1.0) / num_ranks * count * sizeof(float) / (1024.0 * 1024.0));

    // Print P2P topology
    printf("\nP2P Access Matrix:\n    ");
    for (int j = 0; j < num_ranks; j++) printf("GPU%d ", j);
    printf("\n");
    for (int i = 0; i < num_ranks; i++) {
        printf("GPU%d ", i);
        for (int j = 0; j < num_ranks; j++) {
            if (i == j) { printf("  -  "); continue; }
            int can;
            cudaDeviceCanAccessPeer(&can, i, j);
            printf("  %d  ", can);
        }
        printf("\n");
    }
    printf("\n");

    GlobalContext ctx;
    ctx.num_ranks = num_ranks;
    ctx.count = count;
    ctx.num_pipelines = num_pipelines;
    pthread_barrier_init(&ctx.barrier, NULL, num_ranks);

    pthread_t threads[8];
    ThreadArg targs[8];

    for (int r = 0; r < num_ranks; r++) {
        targs[r].rank = r;
        targs[r].ctx = &ctx;
        pthread_create(&threads[r], NULL, ring_allreduce_thread, &targs[r]);
    }
    for (int r = 0; r < num_ranks; r++) {
        pthread_join(threads[r], NULL);
    }

    // Performance stats
    double max_ms = 0;
    for (int r = 0; r < num_ranks; r++) {
        if (ctx.elapsed_ms[r] > max_ms) max_ms = ctx.elapsed_ms[r];
    }

    double data_size_gb = (double)count * sizeof(float) / (1024.0 * 1024.0 * 1024.0);
    double algbw = data_size_gb / (max_ms / 1000.0);
    double busbw = algbw * 2.0 * (num_ranks - 1) / num_ranks;

    printf("=== Performance Summary ===\n");
    printf("Time (max): %.2f ms\n", max_ms);
    printf("AlgBW: %.2f GB/s\n", algbw);
    printf("BusBW: %.2f GB/s\n", busbw);
    printf("Efficiency vs PCIe Gen4 x16 (32 GB/s): %.1f%%\n", busbw / 32.0 * 100.0);

    pthread_barrier_destroy(&ctx.barrier);
    return 0;
}

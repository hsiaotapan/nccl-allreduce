#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <pthread.h>
#include <sys/time.h>
#include <math.h>

#define CHECK_CUDA(call)                                                         \
    do {                                                                          \
        cudaError_t err = call;                                                  \
        if (err != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(err));                                     \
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

// ============ Shared Context (thread-based) ============

struct RankProfile {
    double total_ms;
    double scatter_reduce_ms;
    double allgather_ms;
    double memcpy_ms;
    double kernel_ms;
};

struct GlobalContext {
    float* d_bufs[8];       // device buffer per rank (all on same GPU)
    int num_ranks;
    int count;
    pthread_barrier_t barrier;
    RankProfile profiles[8];
};

struct ThreadArg {
    int rank;
    GlobalContext* ctx;
};

// ============ Ring AllReduce per-rank logic ============
//
// Ring AllReduce scatter-reduce phase:
//   At step k, rank r:
//     - reads chunk index (r - 1 - k + N) % N from rank (r - 1 + N) % N
//     - reduces it into its OWN chunk at the SAME index (r - 1 - k + N) % N
//   After N-1 steps, rank r's chunk index r contains the global sum for that chunk.
//
// Ring AllReduce allgather phase:
//   At step k, rank r:
//     - reads chunk index (r - k + N) % N from rank (r - 1 + N) % N
//     - copies it into its own buffer at the same index

void* run_rank(void* arg) {
    ThreadArg* targ = (ThreadArg*)arg;
    int rank = targ->rank;
    GlobalContext* ctx = targ->ctx;
    int num_ranks = ctx->num_ranks;
    int count = ctx->count;
    int chunk_size = count / num_ranks;

    CHECK_CUDA(cudaSetDevice(0)); // All ranks on same GPU

    // Each thread uses its own stream to avoid default-stream serialization
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    // Allocate device buffer
    float* d_buf;
    CHECK_CUDA(cudaMalloc(&d_buf, count * sizeof(float)));

    // Initialize: rank r has all values = r+1
    float* h_buf = (float*)malloc(count * sizeof(float));
    for (int i = 0; i < count; i++) {
        h_buf[i] = (float)(rank + 1);
    }
    CHECK_CUDA(cudaMemcpyAsync(d_buf, h_buf, count * sizeof(float), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    // Publish buffer pointer (shared address space — threads)
    ctx->d_bufs[rank] = d_buf;
    pthread_barrier_wait(&ctx->barrier);

    // Temp buffer for receiving chunk
    float* d_tmp;
    CHECK_CUDA(cudaMalloc(&d_tmp, chunk_size * sizeof(float)));

    // CUDA events for profiling
    cudaEvent_t ev_start, ev_scatter_done, ev_allgather_done;
    cudaEvent_t ev_cpy_start, ev_cpy_end, ev_kern_start, ev_kern_end;
    CHECK_CUDA(cudaEventCreate(&ev_start));
    CHECK_CUDA(cudaEventCreate(&ev_scatter_done));
    CHECK_CUDA(cudaEventCreate(&ev_allgather_done));
    CHECK_CUDA(cudaEventCreate(&ev_cpy_start));
    CHECK_CUDA(cudaEventCreate(&ev_cpy_end));
    CHECK_CUDA(cudaEventCreate(&ev_kern_start));
    CHECK_CUDA(cudaEventCreate(&ev_kern_end));

    float total_memcpy_ms = 0.0f;
    float total_kernel_ms = 0.0f;

    int prev_rank = (rank - 1 + num_ranks) % num_ranks;

    // Synchronize all ranks before timing
    pthread_barrier_wait(&ctx->barrier);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaEventRecord(ev_start, stream));

    // ============ Phase 1: Scatter-Reduce ============
    // At step k, rank r:
    //   chunk_idx = (r - 1 - k + N) % N
    //   read prev_rank's chunk[chunk_idx] into tmp
    //   reduce: my chunk[chunk_idx] += tmp
    for (int step = 0; step < num_ranks - 1; step++) {
        int chunk_idx = (rank - 1 - step + num_ranks) % num_ranks;
        int offset = chunk_idx * chunk_size;

        // Copy chunk from prev rank's buffer
        CHECK_CUDA(cudaEventRecord(ev_cpy_start, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_tmp, ctx->d_bufs[prev_rank] + offset,
                    chunk_size * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        CHECK_CUDA(cudaEventRecord(ev_cpy_end, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        float ms;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_cpy_start, ev_cpy_end));
        total_memcpy_ms += ms;

        // Reduce: my_buf[chunk_idx] += tmp
        CHECK_CUDA(cudaEventRecord(ev_kern_start, stream));
        launch_reduce(d_buf + offset, d_tmp, chunk_size, stream);
        CHECK_CUDA(cudaEventRecord(ev_kern_end, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_kern_start, ev_kern_end));
        total_kernel_ms += ms;

        // Barrier: all ranks must complete this step before next
        pthread_barrier_wait(&ctx->barrier);
    }

    CHECK_CUDA(cudaEventRecord(ev_scatter_done, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    // ============ Phase 2: Allgather ============
    // At step k, rank r:
    //   chunk_idx = (r - k + N) % N
    //   copy prev_rank's chunk[chunk_idx] into my chunk[chunk_idx]
    for (int step = 0; step < num_ranks - 1; step++) {
        int chunk_idx = (rank - step + num_ranks) % num_ranks;
        int offset = chunk_idx * chunk_size;

        CHECK_CUDA(cudaEventRecord(ev_cpy_start, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_buf + offset, ctx->d_bufs[prev_rank] + offset,
                    chunk_size * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        CHECK_CUDA(cudaEventRecord(ev_cpy_end, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        float ms;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_cpy_start, ev_cpy_end));
        total_memcpy_ms += ms;

        pthread_barrier_wait(&ctx->barrier);
    }

    CHECK_CUDA(cudaEventRecord(ev_allgather_done, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    // Compute phase timings
    float scatter_ms, allgather_ms, total_ms;
    CHECK_CUDA(cudaEventElapsedTime(&scatter_ms, ev_start, ev_scatter_done));
    CHECK_CUDA(cudaEventElapsedTime(&allgather_ms, ev_scatter_done, ev_allgather_done));
    CHECK_CUDA(cudaEventElapsedTime(&total_ms, ev_start, ev_allgather_done));

    ctx->profiles[rank].total_ms = total_ms;
    ctx->profiles[rank].scatter_reduce_ms = scatter_ms;
    ctx->profiles[rank].allgather_ms = allgather_ms;
    ctx->profiles[rank].memcpy_ms = total_memcpy_ms;
    ctx->profiles[rank].kernel_ms = total_kernel_ms;

    // Verify correctness
    CHECK_CUDA(cudaMemcpyAsync(h_buf, d_buf, count * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    float expected = (float)(num_ranks * (num_ranks + 1)) / 2.0f;
    int errors = 0;
    for (int i = 0; i < count; i++) {
        if (fabsf(h_buf[i] - expected) > 1e-5f) {
            if (errors < 5) {
                printf("Rank %d: MISMATCH at %d: got %f, expected %f\n",
                       rank, i, h_buf[i], expected);
            }
            errors++;
        }
    }
    if (errors == 0) {
        printf("Rank %d: PASSED [%.2f ms] (scatter=%.2f, gather=%.2f, memcpy=%.2f, kernel=%.2f)\n",
               rank, total_ms, scatter_ms, allgather_ms, total_memcpy_ms, total_kernel_ms);
    } else {
        printf("Rank %d: FAILED (%d/%d errors)\n", rank, errors, count);
    }

    // Cleanup
    CHECK_CUDA(cudaEventDestroy(ev_start));
    CHECK_CUDA(cudaEventDestroy(ev_scatter_done));
    CHECK_CUDA(cudaEventDestroy(ev_allgather_done));
    CHECK_CUDA(cudaEventDestroy(ev_cpy_start));
    CHECK_CUDA(cudaEventDestroy(ev_cpy_end));
    CHECK_CUDA(cudaEventDestroy(ev_kern_start));
    CHECK_CUDA(cudaEventDestroy(ev_kern_end));

    CHECK_CUDA(cudaStreamDestroy(stream));
    CHECK_CUDA(cudaFree(d_tmp));
    CHECK_CUDA(cudaFree(d_buf));
    free(h_buf);
    return NULL;
}

int main(int argc, char** argv) {
    int num_ranks = 4;
    int count = 1024 * 1024; // 1M floats = 4MB

    if (argc > 1) num_ranks = atoi(argv[1]);
    if (argc > 2) count = atoi(argv[2]);

    if (num_ranks > 8) {
        fprintf(stderr, "Max 8 ranks supported\n");
        return 1;
    }

    count = (count / num_ranks) * num_ranks;
    int chunk_size = count / num_ranks;

    printf("=== Ring AllReduce (single-GPU, multi-thread simulation) ===\n");
    printf("Ranks: %d, Elements: %d, Data size: %.2f MB\n",
           num_ranks, count, count * sizeof(float) / (1024.0f * 1024.0f));
    printf("Chunk size: %d floats (%.2f KB)\n",
           chunk_size, chunk_size * sizeof(float) / 1024.0f);
    printf("Theoretical comm volume: 2 * (N-1)/N * DataSize = %.2f MB\n",
           2.0 * (num_ranks - 1.0) / num_ranks * count * sizeof(float) / (1024.0 * 1024.0));
    printf("Steps: %d (scatter-reduce) + %d (allgather) = %d total\n\n",
           num_ranks - 1, num_ranks - 1, 2 * (num_ranks - 1));

    GlobalContext ctx;
    ctx.num_ranks = num_ranks;
    ctx.count = count;
    memset(ctx.profiles, 0, sizeof(ctx.profiles));
    pthread_barrier_init(&ctx.barrier, NULL, num_ranks);

    pthread_t threads[8];
    ThreadArg targs[8];

    for (int r = 0; r < num_ranks; r++) {
        targs[r].rank = r;
        targs[r].ctx = &ctx;
        pthread_create(&threads[r], NULL, run_rank, &targs[r]);
    }
    for (int r = 0; r < num_ranks; r++) {
        pthread_join(threads[r], NULL);
    }

    // Performance summary
    double max_ms = 0;
    for (int r = 0; r < num_ranks; r++) {
        if (ctx.profiles[r].total_ms > max_ms) max_ms = ctx.profiles[r].total_ms;
    }
    double data_size_gb = (double)count * sizeof(float) / (1024.0 * 1024.0 * 1024.0);
    double algbw = data_size_gb / (max_ms / 1000.0);
    double busbw = algbw * 2.0 * (num_ranks - 1) / num_ranks;

    printf("\n=== Performance Summary ===\n");
    printf("Total time (max rank): %.2f ms\n", max_ms);
    printf("AlgBW: %.3f GB/s\n", algbw);
    printf("BusBW: %.3f GB/s  (ideal = link_bw)\n", busbw);
    printf("Avg memcpy: %.2f ms, Avg kernel: %.2f ms\n",
           ctx.profiles[0].memcpy_ms, ctx.profiles[0].kernel_ms);

    // Bottleneck analysis
    double memcpy_pct = ctx.profiles[0].memcpy_ms / max_ms * 100.0;
    double kernel_pct = ctx.profiles[0].kernel_ms / max_ms * 100.0;
    double barrier_pct = 100.0 - memcpy_pct - kernel_pct;
    printf("\nTime breakdown (rank 0): memcpy=%.1f%%, kernel=%.1f%%, barrier/sync=%.1f%%\n",
           memcpy_pct, kernel_pct, barrier_pct);

    pthread_barrier_destroy(&ctx.barrier);
    return 0;
}

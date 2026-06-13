#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <sys/time.h>
#include <unistd.h>
#include <fcntl.h>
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

// Basic reduce: dst[i] += src[i]
__global__ void reduce_sum_kernel(float* dst, const float* src, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[idx] += src[idx];
    }
}

// Vectorized reduce using float4 for higher memory throughput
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

// Dispatch: use vectorized kernel when aligned
static void launch_reduce(float* dst, const float* src, int count, cudaStream_t stream = 0) {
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

// ============ IPC Shared State ============

struct SharedState {
    cudaIpcMemHandle_t handles[8]; // max 8 ranks
};

// Sense-reversing barrier — correct for multi-process shared memory
struct ProcessBarrier {
    volatile int count;
    volatile int sense;
};

static void process_barrier(ProcessBarrier* bar, int num_ranks) {
    int my_sense = bar->sense;
    int arrived = __sync_add_and_fetch((int*)&bar->count, 1);

    if (arrived == num_ranks) {
        bar->count = 0;
        __sync_synchronize();
        bar->sense = 1 - my_sense;
    } else {
        while (bar->sense == my_sense) {
            usleep(1);
        }
    }
}

// ============ Per-Rank Profiling Data ============
struct RankProfile {
    double total_ms;
    double scatter_reduce_ms;
    double allgather_ms;
    double memcpy_ms;   // cumulative memcpy time
    double kernel_ms;   // cumulative kernel time
};

// ============ Ring AllReduce Logic ============

void run_rank(int rank, int num_ranks, int count, SharedState* shared,
              ProcessBarrier* bar, RankProfile* profile) {
    CHECK_CUDA(cudaSetDevice(0)); // Single GPU, multi-process

    int chunk_size = count / num_ranks;

    // Allocate device buffer
    float* d_buf;
    CHECK_CUDA(cudaMalloc(&d_buf, count * sizeof(float)));

    // Initialize: rank r has all values = r+1
    float* h_buf = (float*)malloc(count * sizeof(float));
    for (int i = 0; i < count; i++) {
        h_buf[i] = (float)(rank + 1);
    }
    CHECK_CUDA(cudaMemcpy(d_buf, h_buf, count * sizeof(float), cudaMemcpyHostToDevice));

    // Export IPC handle
    cudaIpcMemHandle_t my_handle;
    CHECK_CUDA(cudaIpcGetMemHandle(&my_handle, d_buf));
    memcpy(&shared->handles[rank], &my_handle, sizeof(cudaIpcMemHandle_t));

    // Barrier: all handles published
    process_barrier(bar, num_ranks);

    // Open all peer handles
    float* peer_bufs[8];
    for (int r = 0; r < num_ranks; r++) {
        if (r == rank) {
            peer_bufs[r] = d_buf;
        } else {
            CHECK_CUDA(cudaIpcOpenMemHandle((void**)&peer_bufs[r],
                        shared->handles[r], cudaIpcMemLazyEnablePeerAccess));
        }
    }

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

    // Synchronize all ranks before timing
    process_barrier(bar, num_ranks);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(ev_start));

    // ============ Phase 1: Scatter-Reduce ============
    for (int step = 0; step < num_ranks - 1; step++) {
        int recv_chunk = (rank - step - 1 + num_ranks) % num_ranks;
        int send_chunk = (rank - step + num_ranks) % num_ranks;
        int prev_rank = (rank - 1 + num_ranks) % num_ranks;

        // Timed memcpy
        CHECK_CUDA(cudaEventRecord(ev_cpy_start));
        CHECK_CUDA(cudaMemcpy(d_tmp, peer_bufs[prev_rank] + send_chunk * chunk_size,
                    chunk_size * sizeof(float), cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaEventRecord(ev_cpy_end));
        CHECK_CUDA(cudaEventSynchronize(ev_cpy_end));
        float ms;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_cpy_start, ev_cpy_end));
        total_memcpy_ms += ms;

        // Timed reduce kernel
        CHECK_CUDA(cudaEventRecord(ev_kern_start));
        launch_reduce(d_buf + recv_chunk * chunk_size, d_tmp, chunk_size);
        CHECK_CUDA(cudaEventRecord(ev_kern_end));
        CHECK_CUDA(cudaEventSynchronize(ev_kern_end));
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_kern_start, ev_kern_end));
        total_kernel_ms += ms;

        // Barrier between steps so peers see updated data
        process_barrier(bar, num_ranks);
    }

    CHECK_CUDA(cudaEventRecord(ev_scatter_done));
    CHECK_CUDA(cudaEventSynchronize(ev_scatter_done));

    // ============ Phase 2: Allgather ============
    for (int step = 0; step < num_ranks - 1; step++) {
        int send_chunk = (rank - step + num_ranks) % num_ranks;
        int prev_rank = (rank - 1 + num_ranks) % num_ranks;
        int offset = send_chunk * chunk_size;

        CHECK_CUDA(cudaEventRecord(ev_cpy_start));
        CHECK_CUDA(cudaMemcpy(d_buf + offset, peer_bufs[prev_rank] + offset,
                    chunk_size * sizeof(float), cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaEventRecord(ev_cpy_end));
        CHECK_CUDA(cudaEventSynchronize(ev_cpy_end));
        float ms;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_cpy_start, ev_cpy_end));
        total_memcpy_ms += ms;

        process_barrier(bar, num_ranks);
    }

    CHECK_CUDA(cudaEventRecord(ev_allgather_done));
    CHECK_CUDA(cudaEventSynchronize(ev_allgather_done));

    // Compute phase timings
    float scatter_ms, allgather_ms, total_ms;
    CHECK_CUDA(cudaEventElapsedTime(&scatter_ms, ev_start, ev_scatter_done));
    CHECK_CUDA(cudaEventElapsedTime(&allgather_ms, ev_scatter_done, ev_allgather_done));
    CHECK_CUDA(cudaEventElapsedTime(&total_ms, ev_start, ev_allgather_done));

    profile->total_ms = total_ms;
    profile->scatter_reduce_ms = scatter_ms;
    profile->allgather_ms = allgather_ms;
    profile->memcpy_ms = total_memcpy_ms;
    profile->kernel_ms = total_kernel_ms;

    // Verify correctness
    CHECK_CUDA(cudaMemcpy(h_buf, d_buf, count * sizeof(float), cudaMemcpyDeviceToHost));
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

    for (int r = 0; r < num_ranks; r++) {
        if (r != rank) {
            CHECK_CUDA(cudaIpcCloseMemHandle(peer_bufs[r]));
        }
    }
    CHECK_CUDA(cudaFree(d_tmp));
    CHECK_CUDA(cudaFree(d_buf));
    free(h_buf);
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

    printf("=== Ring AllReduce (CUDA IPC, single-GPU multi-process) ===\n");
    printf("Ranks: %d, Elements: %d, Data size: %.2f MB\n",
           num_ranks, count, count * sizeof(float) / (1024.0f * 1024.0f));
    printf("Chunk size: %d floats (%.2f KB)\n",
           chunk_size, chunk_size * sizeof(float) / 1024.0f);
    printf("Theoretical comm volume: 2 * (N-1)/N * DataSize = %.2f MB\n",
           2.0 * (num_ranks - 1.0) / num_ranks * count * sizeof(float) / (1024.0 * 1024.0));
    printf("Steps: %d (scatter-reduce) + %d (allgather) = %d total\n\n",
           num_ranks - 1, num_ranks - 1, 2 * (num_ranks - 1));

    // Shared memory layout: SharedState + ProcessBarrier + RankProfile[num_ranks]
    size_t shm_size = sizeof(SharedState) + sizeof(ProcessBarrier) + num_ranks * sizeof(RankProfile);
    void* shm = mmap(NULL, shm_size, PROT_READ | PROT_WRITE,
                     MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    memset(shm, 0, shm_size);

    SharedState* shared = (SharedState*)shm;
    ProcessBarrier* bar = (ProcessBarrier*)((char*)shm + sizeof(SharedState));
    RankProfile* profiles = (RankProfile*)((char*)bar + sizeof(ProcessBarrier));

    bar->count = 0;
    bar->sense = 0;

    // Fork processes
    for (int r = 0; r < num_ranks; r++) {
        pid_t pid = fork();
        if (pid == 0) {
            run_rank(r, num_ranks, count, shared, bar, &profiles[r]);
            exit(0);
        }
    }

    for (int r = 0; r < num_ranks; r++) {
        wait(NULL);
    }

    // Performance summary
    double max_ms = 0;
    for (int r = 0; r < num_ranks; r++) {
        if (profiles[r].total_ms > max_ms) max_ms = profiles[r].total_ms;
    }
    double data_size_gb = (double)count * sizeof(float) / (1024.0 * 1024.0 * 1024.0);
    double algbw = data_size_gb / (max_ms / 1000.0);
    double busbw = algbw * 2.0 * (num_ranks - 1) / num_ranks;

    printf("\n=== Performance Summary ===\n");
    printf("Total time (max rank): %.2f ms\n", max_ms);
    printf("AlgBW: %.3f GB/s\n", algbw);
    printf("BusBW: %.3f GB/s  (ideal = link_bw)\n", busbw);
    printf("Avg memcpy: %.2f ms, Avg kernel: %.2f ms\n",
           profiles[0].memcpy_ms, profiles[0].kernel_ms);

    // Bottleneck analysis
    double memcpy_pct = profiles[0].memcpy_ms / max_ms * 100.0;
    double kernel_pct = profiles[0].kernel_ms / max_ms * 100.0;
    double barrier_pct = 100.0 - memcpy_pct - kernel_pct;
    printf("\nTime breakdown (rank 0): memcpy=%.1f%%, kernel=%.1f%%, barrier/sync=%.1f%%\n",
           memcpy_pct, kernel_pct, barrier_pct);

    munmap(shm, shm_size);
    return 0;
}

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

// Local reduce kernel: dst[i] += src[i]
__global__ void reduce_kernel(float* dst, const float* src, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[idx] += src[idx];
    }
}

// Fused copy + reduce kernel: dst[i] += src[i], also writes to out[i] = dst[i] + src[i]
__global__ void reduce_copy_kernel(float* dst, const float* src, float* out, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        float val = dst[idx] + src[idx];
        dst[idx] = val;
        out[idx] = val;
    }
}

struct SharedState {
    cudaIpcMemHandle_t handles[8]; // max 8 ranks
};

// Sense-reversing barrier — correct for multi-process use
struct ProcessBarrier {
    volatile int count;
    volatile int sense;
};

static void process_barrier(ProcessBarrier* bar, int num_ranks) {
    int my_sense = bar->sense; // read current sense
    int arrived = __sync_add_and_fetch((int*)&bar->count, 1);

    if (arrived == num_ranks) {
        // Last to arrive: reset count and flip sense
        bar->count = 0;
        __sync_synchronize(); // memory fence
        bar->sense = 1 - my_sense; // release others
    } else {
        // Spin until sense flips
        while ((volatile int)bar->sense == my_sense) {
            usleep(1);
        }
    }
}

void run_rank(int rank, int num_ranks, int count, SharedState* shared,
              ProcessBarrier* bar, double* timing_out) {
    CHECK_CUDA(cudaSetDevice(0)); // Single GPU, multi-process

    int chunk_size = count / num_ranks;

    // Allocate device buffer and initialize with rank-specific data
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

    dim3 block(256);
    dim3 grid((chunk_size + 255) / 256);

    // Synchronize before timing
    process_barrier(bar, num_ranks);

    struct timeval t0, t1;
    gettimeofday(&t0, NULL);

    // ============ Phase 1: Scatter-Reduce ============
    for (int step = 0; step < num_ranks - 1; step++) {
        int recv_chunk = (rank - step - 1 + num_ranks) % num_ranks;
        int send_chunk = (rank - step + num_ranks) % num_ranks;
        int prev_rank = (rank - 1 + num_ranks) % num_ranks;

        // Copy chunk from prev rank's buffer into tmp
        CHECK_CUDA(cudaMemcpy(d_tmp, peer_bufs[prev_rank] + send_chunk * chunk_size,
                    chunk_size * sizeof(float), cudaMemcpyDeviceToDevice));

        // Reduce: my_buf[recv_chunk] += tmp
        reduce_kernel<<<grid, block>>>(d_buf + recv_chunk * chunk_size, d_tmp, chunk_size);
        CHECK_CUDA(cudaDeviceSynchronize());

        // Barrier between steps so peers see updated data
        process_barrier(bar, num_ranks);
    }

    // ============ Phase 2: Allgather ============
    for (int step = 0; step < num_ranks - 1; step++) {
        int send_chunk = (rank - step + num_ranks) % num_ranks;
        int prev_rank = (rank - 1 + num_ranks) % num_ranks;
        int offset = send_chunk * chunk_size;

        // Copy completed chunk from prev rank
        CHECK_CUDA(cudaMemcpy(d_buf + offset, peer_bufs[prev_rank] + offset,
                    chunk_size * sizeof(float), cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaDeviceSynchronize());

        process_barrier(bar, num_ranks);
    }

    gettimeofday(&t1, NULL);
    double elapsed_ms = (t1.tv_sec - t0.tv_sec) * 1000.0 +
                        (t1.tv_usec - t0.tv_usec) / 1000.0;
    *timing_out = elapsed_ms;

    // Verify: expected value is sum(1..num_ranks) = num_ranks*(num_ranks+1)/2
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
        printf("Rank %d: PASSED (all %d elements = %.1f) [%.2f ms]\n",
               rank, count, expected, elapsed_ms);
    } else {
        printf("Rank %d: FAILED (%d/%d errors)\n", rank, errors, count);
    }

    // Cleanup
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

    // Ensure count is divisible by num_ranks
    count = (count / num_ranks) * num_ranks;

    printf("Ring AllReduce (IPC): %d ranks, %d floats (%.2f MB)\n",
           num_ranks, count, count * sizeof(float) / (1024.0f * 1024.0f));

    // Shared memory for IPC handles and barrier
    size_t shm_size = sizeof(SharedState) + sizeof(ProcessBarrier) + num_ranks * sizeof(double);
    void* shm = mmap(NULL, shm_size, PROT_READ | PROT_WRITE,
                     MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    memset(shm, 0, shm_size);

    SharedState* shared = (SharedState*)shm;
    ProcessBarrier* bar = (ProcessBarrier*)((char*)shm + sizeof(SharedState));
    double* timings = (double*)((char*)bar + sizeof(ProcessBarrier));

    bar->count = 0;
    bar->sense = 0;

    // Fork processes
    for (int r = 0; r < num_ranks; r++) {
        pid_t pid = fork();
        if (pid == 0) {
            run_rank(r, num_ranks, count, shared, bar, &timings[r]);
            exit(0);
        }
    }

    // Wait for all children
    for (int r = 0; r < num_ranks; r++) {
        wait(NULL);
    }

    // Print performance summary
    double max_ms = 0;
    for (int r = 0; r < num_ranks; r++) {
        if (timings[r] > max_ms) max_ms = timings[r];
    }
    double data_size_gb = (double)count * sizeof(float) / (1024.0 * 1024.0 * 1024.0);
    double algbw = data_size_gb / (max_ms / 1000.0);
    double busbw = algbw * 2.0 * (num_ranks - 1) / num_ranks;

    printf("\nPerformance: %.2f ms, AlgBW: %.3f GB/s, BusBW: %.3f GB/s\n",
           max_ms, algbw, busbw);

    munmap(shm, shm_size);
    printf("Done.\n");
    return 0;
}

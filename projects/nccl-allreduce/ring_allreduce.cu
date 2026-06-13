#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <fcntl.h>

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

struct SharedState {
    cudaIpcMemHandle_t handles[8]; // max 8 ranks
    int barriers[2];
    int phase;
};

static void barrier_wait(SharedState* state, int num_ranks) {
    int phase = __sync_fetch_and_add(&state->phase, 0);
    __sync_fetch_and_add(&state->barriers[phase % 2], 1);
    while (__sync_fetch_and_add(&state->barriers[phase % 2], 0) < num_ranks) {
        usleep(1);
    }
    // Last one resets for next barrier
    if (__sync_bool_compare_and_swap(&state->barriers[phase % 2], num_ranks, 0)) {
        __sync_fetch_and_add(&state->phase, 1);
    } else {
        // Wait for phase to advance
        while (__sync_fetch_and_add(&state->phase, 0) == phase) {
            usleep(1);
        }
    }
}

// Simple spin barrier using shared memory atomics
static void spin_barrier(volatile int* counter, int num_ranks, int rank) {
    __sync_fetch_and_add((int*)counter, 1);
    while (*(volatile int*)counter < num_ranks) {
        usleep(10);
    }
}

void run_rank(int rank, int num_ranks, int count, SharedState* shared, volatile int* bar1, volatile int* bar2, volatile int* bar3) {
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
    spin_barrier(bar1, num_ranks, rank);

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

    // ============ Phase 1: Scatter-Reduce ============
    for (int step = 0; step < num_ranks - 1; step++) {
        // In ring allreduce, rank r reduces chunk (r - step - 1 + N) % N
        int recv_chunk = (rank - step - 1 + num_ranks) % num_ranks;
        int send_chunk = (rank - step + num_ranks) % num_ranks;
        int prev_rank = (rank - 1 + num_ranks) % num_ranks;

        // Copy chunk from prev rank's buffer
        int src_offset = send_chunk * chunk_size;
        CHECK_CUDA(cudaMemcpy(d_tmp, peer_bufs[prev_rank] + src_offset,
                    chunk_size * sizeof(float), cudaMemcpyDeviceToDevice));

        // Reduce into my buffer at recv_chunk position
        int dst_offset = recv_chunk * chunk_size;

        // Wait for copy, then reduce
        CHECK_CUDA(cudaDeviceSynchronize());

        // Actually for ring: we accumulate into our recv_chunk
        // Step 0: copy prev's send_chunk into our recv_chunk
        // The logic: we read from prev_rank at offset send_chunk, reduce into our recv_chunk
        reduce_kernel<<<grid, block>>>(d_buf + recv_chunk * chunk_size, d_tmp, chunk_size);
        CHECK_CUDA(cudaDeviceSynchronize());

        // Barrier between steps
        spin_barrier(bar2, num_ranks, rank);
        if (rank == 0) *(volatile int*)bar2 = 0;
        spin_barrier(bar3, num_ranks, rank);
        if (rank == 0) *(volatile int*)bar3 = 0;
    }

    // Barrier after scatter-reduce
    spin_barrier(bar1, num_ranks, rank);
    if (rank == 0) *(volatile int*)bar1 = 0;

    // ============ Phase 2: Allgather ============
    for (int step = 0; step < num_ranks - 1; step++) {
        int send_chunk = (rank - step + num_ranks) % num_ranks;
        int prev_rank = (rank - 1 + num_ranks) % num_ranks;

        // Copy completed chunk from prev rank
        int offset = send_chunk * chunk_size;
        CHECK_CUDA(cudaMemcpy(d_buf + offset, peer_bufs[prev_rank] + offset,
                    chunk_size * sizeof(float), cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaDeviceSynchronize());

        spin_barrier(bar2, num_ranks, rank);
        if (rank == 0) *(volatile int*)bar2 = 0;
        spin_barrier(bar3, num_ranks, rank);
        if (rank == 0) *(volatile int*)bar3 = 0;
    }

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
        printf("Rank %d: PASSED (all %d elements = %.1f)\n", rank, count, expected);
    } else {
        printf("Rank %d: FAILED (%d errors)\n", rank, errors);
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

    // Ensure count is divisible by num_ranks
    count = (count / num_ranks) * num_ranks;

    printf("Ring AllReduce: %d ranks, %d floats (%.2f MB)\n",
           num_ranks, count, count * sizeof(float) / (1024.0f * 1024.0f));

    // Shared memory for IPC handles and barriers
    SharedState* shared = (SharedState*)mmap(NULL, sizeof(SharedState),
            PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    memset(shared, 0, sizeof(SharedState));

    volatile int* bar1 = (volatile int*)mmap(NULL, sizeof(int),
            PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    volatile int* bar2 = (volatile int*)mmap(NULL, sizeof(int),
            PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    volatile int* bar3 = (volatile int*)mmap(NULL, sizeof(int),
            PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    *(int*)bar1 = 0;
    *(int*)bar2 = 0;
    *(int*)bar3 = 0;

    // Fork processes
    for (int r = 0; r < num_ranks; r++) {
        pid_t pid = fork();
        if (pid == 0) {
            run_rank(r, num_ranks, count, shared, bar1, bar2, bar3);
            exit(0);
        }
    }

    // Wait for all children
    for (int r = 0; r < num_ranks; r++) {
        wait(NULL);
    }

    munmap(shared, sizeof(SharedState));
    munmap((void*)bar1, sizeof(int));
    munmap((void*)bar2, sizeof(int));
    munmap((void*)bar3, sizeof(int));

    printf("Done.\n");
    return 0;
}

#include <cuda_runtime.h>
#include <nccl.h>
#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <sys/time.h>

#define CHECK_CUDA(call)                                                         \
    do {                                                                          \
        cudaError_t err = call;                                                  \
        if (err != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(err));                                     \
            exit(1);                                                              \
        }                                                                        \
    } while (0)

__global__ void reduce_kernel(float* dst, const float* src, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[idx] += src[idx];
    }
}

struct RankArgs {
    int rank;
    int num_ranks;
    int count;
    float* results;
    double* elapsed_ms;
};

static pthread_barrier_t barrier;

void* ring_allreduce_thread(void* arg) {
    RankArgs* args = (RankArgs*)arg;
    int rank = args->rank;
    int num_ranks = args->num_ranks;
    int count = args->count;
    int chunk_size = count / num_ranks;

    CHECK_CUDA(cudaSetDevice(rank));

    // Enable peer access
    for (int r = 0; r < num_ranks; r++) {
        if (r != rank) {
            int can_access;
            CHECK_CUDA(cudaDeviceCanAccessPeer(&can_access, rank, r));
            if (can_access) {
                cudaDeviceEnablePeerAccess(r, 0); // ignore error if already enabled
            }
        }
    }

    float* d_buf;
    CHECK_CUDA(cudaMalloc(&d_buf, count * sizeof(float)));

    // Initialize: rank r has all values = r+1
    float* h_buf = (float*)malloc(count * sizeof(float));
    for (int i = 0; i < count; i++) h_buf[i] = (float)(rank + 1);
    CHECK_CUDA(cudaMemcpy(d_buf, h_buf, count * sizeof(float), cudaMemcpyHostToDevice));

    float* d_tmp;
    CHECK_CUDA(cudaMalloc(&d_tmp, chunk_size * sizeof(float)));

    // Store all device pointers in shared structure
    static float* all_bufs[8];
    all_bufs[rank] = d_buf;
    pthread_barrier_wait(&barrier);

    dim3 block(256);
    dim3 grid((chunk_size + 255) / 256);

    struct timeval t0, t1;
    pthread_barrier_wait(&barrier);
    gettimeofday(&t0, NULL);

    // Phase 1: Scatter-Reduce
    for (int step = 0; step < num_ranks - 1; step++) {
        int recv_chunk = (rank - step - 1 + num_ranks) % num_ranks;
        int send_chunk = (rank - step + num_ranks) % num_ranks;
        int prev_rank = (rank - 1 + num_ranks) % num_ranks;

        // P2P copy from prev rank
        CHECK_CUDA(cudaMemcpyPeer(d_tmp, rank,
                    all_bufs[prev_rank] + send_chunk * chunk_size, prev_rank,
                    chunk_size * sizeof(float)));

        reduce_kernel<<<grid, block>>>(d_buf + recv_chunk * chunk_size, d_tmp, chunk_size);
        CHECK_CUDA(cudaDeviceSynchronize());
        pthread_barrier_wait(&barrier);
    }

    // Phase 2: Allgather
    for (int step = 0; step < num_ranks - 1; step++) {
        int send_chunk = (rank - step + num_ranks) % num_ranks;
        int prev_rank = (rank - 1 + num_ranks) % num_ranks;
        int offset = send_chunk * chunk_size;

        CHECK_CUDA(cudaMemcpyPeer(d_buf + offset, rank,
                    all_bufs[prev_rank] + offset, prev_rank,
                    chunk_size * sizeof(float)));
        CHECK_CUDA(cudaDeviceSynchronize());
        pthread_barrier_wait(&barrier);
    }

    gettimeofday(&t1, NULL);
    *args->elapsed_ms = (t1.tv_sec - t0.tv_sec) * 1000.0 +
                        (t1.tv_usec - t0.tv_usec) / 1000.0;

    // Verify
    CHECK_CUDA(cudaMemcpy(h_buf, d_buf, count * sizeof(float), cudaMemcpyDeviceToHost));
    float expected = (float)(num_ranks * (num_ranks + 1)) / 2.0f;
    int errors = 0;
    for (int i = 0; i < count; i++) {
        if (fabsf(h_buf[i] - expected) > 1e-5f) errors++;
    }
    if (errors == 0)
        printf("GPU %d: PASSED\n", rank);
    else
        printf("GPU %d: FAILED (%d errors)\n", rank, errors);

    CHECK_CUDA(cudaFree(d_tmp));
    CHECK_CUDA(cudaFree(d_buf));
    free(h_buf);
    return NULL;
}

int main(int argc, char** argv) {
    int num_gpus;
    CHECK_CUDA(cudaGetDeviceCount(&num_gpus));
    printf("Found %d GPUs\n", num_gpus);

    int num_ranks = num_gpus;
    int count = 4 * 1024 * 1024; // 4M floats = 16MB

    if (argc > 1) num_ranks = atoi(argv[1]);
    if (argc > 2) count = atoi(argv[2]);
    if (num_ranks > num_gpus) num_ranks = num_gpus;
    count = (count / num_ranks) * num_ranks;

    printf("Multi-GPU Ring AllReduce: %d GPUs, %d floats (%.2f MB)\n",
           num_ranks, count, count * sizeof(float) / (1024.0f * 1024.0f));

    pthread_barrier_init(&barrier, NULL, num_ranks);

    pthread_t threads[8];
    RankArgs args[8];
    double elapsed[8];

    for (int r = 0; r < num_ranks; r++) {
        args[r] = {r, num_ranks, count, NULL, &elapsed[r]};
        pthread_create(&threads[r], NULL, ring_allreduce_thread, &args[r]);
    }
    for (int r = 0; r < num_ranks; r++) {
        pthread_join(threads[r], NULL);
    }

    double avg_ms = 0;
    for (int r = 0; r < num_ranks; r++) avg_ms += elapsed[r];
    avg_ms /= num_ranks;

    double data_size_gb = (double)count * sizeof(float) / (1024.0 * 1024.0 * 1024.0);
    double algbw = data_size_gb / (avg_ms / 1000.0);
    double busbw = algbw * 2.0 * (num_ranks - 1) / num_ranks;

    printf("\nPerformance: %.2f ms, AlgBW: %.2f GB/s, BusBW: %.2f GB/s\n",
           avg_ms, algbw, busbw);

    pthread_barrier_destroy(&barrier);
    return 0;
}

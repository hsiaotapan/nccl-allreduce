#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <sys/time.h>
#include <math.h>

#define CHECK_CUDA(call)                                                         \
    do {                                                                          \
        cudaError_t err = call;                                                  \
        if (err != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error at %s:%d (rank %d): %s\n",              \
                    __FILE__, __LINE__, -1, cudaGetErrorString(err));            \
            exit(1);                                                              \
        }                                                                        \
    } while (0)

__global__ void reduce_kernel(float* dst, const float* src, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[idx] += src[idx];
    }
}

struct GlobalContext {
    float* d_bufs[8];       // device buffers per rank
    int num_ranks;
    int count;
    pthread_barrier_t barrier;
    double elapsed_ms[8];
};

void* ring_allreduce_thread(void* arg) {
    int rank = *(int*)arg;
    // Recover context from thread-local trick: rank is index into global
    // We pass context pointer after the int
    GlobalContext* ctx = *(GlobalContext**)((char*)arg + sizeof(int));

    int num_ranks = ctx->num_ranks;
    int count = ctx->count;
    int chunk_size = count / num_ranks;

    CHECK_CUDA(cudaSetDevice(rank));

    // Enable peer access
    for (int r = 0; r < num_ranks; r++) {
        if (r != rank) {
            int can_access;
            CHECK_CUDA(cudaDeviceCanAccessPeer(&can_access, rank, r));
            if (can_access) {
                cudaDeviceEnablePeerAccess(r, 0);
            } else {
                fprintf(stderr, "Warning: GPU %d cannot access GPU %d peer memory\n", rank, r);
            }
        }
    }

    float* d_buf;
    CHECK_CUDA(cudaMalloc(&d_buf, count * sizeof(float)));

    // Initialize: rank r has all values = r+1
    float* h_buf = (float*)malloc(count * sizeof(float));
    for (int i = 0; i < count; i++) h_buf[i] = (float)(rank + 1);
    CHECK_CUDA(cudaMemcpy(d_buf, h_buf, count * sizeof(float), cudaMemcpyHostToDevice));

    // Publish buffer pointer
    ctx->d_bufs[rank] = d_buf;
    pthread_barrier_wait(&ctx->barrier);

    float* d_tmp;
    CHECK_CUDA(cudaMalloc(&d_tmp, chunk_size * sizeof(float)));

    // Create stream for async operations
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    dim3 block(256);
    dim3 grid((chunk_size + 255) / 256);

    // Warmup
    for (int w = 0; w < 5; w++) {
        int prev_rank = (rank - 1 + num_ranks) % num_ranks;
        CHECK_CUDA(cudaMemcpyPeerAsync(d_tmp, rank,
                    ctx->d_bufs[prev_rank], prev_rank,
                    chunk_size * sizeof(float), stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }
    pthread_barrier_wait(&ctx->barrier);

    // Reset data after warmup
    CHECK_CUDA(cudaMemcpy(d_buf, h_buf, count * sizeof(float), cudaMemcpyHostToDevice));
    pthread_barrier_wait(&ctx->barrier);

    struct timeval t0, t1;
    gettimeofday(&t0, NULL);

    // Phase 1: Scatter-Reduce
    for (int step = 0; step < num_ranks - 1; step++) {
        int recv_chunk = (rank - step - 1 + num_ranks) % num_ranks;
        int send_chunk = (rank - step + num_ranks) % num_ranks;
        int prev_rank = (rank - 1 + num_ranks) % num_ranks;

        // P2P copy from prev rank's send_chunk into tmp
        CHECK_CUDA(cudaMemcpyPeerAsync(d_tmp, rank,
                    ctx->d_bufs[prev_rank] + send_chunk * chunk_size, prev_rank,
                    chunk_size * sizeof(float), stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        // Reduce: my_buf[recv_chunk] += tmp
        reduce_kernel<<<grid, block, 0, stream>>>(
            d_buf + recv_chunk * chunk_size, d_tmp, chunk_size);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        pthread_barrier_wait(&ctx->barrier);
    }

    // Phase 2: Allgather
    for (int step = 0; step < num_ranks - 1; step++) {
        int send_chunk = (rank - step + num_ranks) % num_ranks;
        int prev_rank = (rank - 1 + num_ranks) % num_ranks;
        int offset = send_chunk * chunk_size;

        CHECK_CUDA(cudaMemcpyPeerAsync(d_buf + offset, rank,
                    ctx->d_bufs[prev_rank] + offset, prev_rank,
                    chunk_size * sizeof(float), stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        pthread_barrier_wait(&ctx->barrier);
    }

    gettimeofday(&t1, NULL);
    ctx->elapsed_ms[rank] = (t1.tv_sec - t0.tv_sec) * 1000.0 +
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
        printf("GPU %d: FAILED (%d/%d errors, first val=%.2f expected=%.2f)\n",
               rank, errors, count, h_buf[0], expected);

    CHECK_CUDA(cudaStreamDestroy(stream));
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

    if (argc > 1) num_ranks = atoi(argv[1]);
    if (argc > 2) count = atoi(argv[2]);
    if (num_ranks <= 0) num_ranks = num_gpus;
    if (num_ranks > num_gpus) num_ranks = num_gpus;
    if (num_ranks > 8) num_ranks = 8;
    count = (count / num_ranks) * num_ranks;

    printf("Multi-GPU Ring AllReduce: %d GPUs, %d floats (%.2f MB)\n",
           num_ranks, count, count * sizeof(float) / (1024.0f * 1024.0f));

    // Print topology
    printf("P2P Access Matrix:\n");
    for (int i = 0; i < num_ranks; i++) {
        printf("  GPU %d:", i);
        for (int j = 0; j < num_ranks; j++) {
            if (i == j) { printf(" -"); continue; }
            int can;
            cudaDeviceCanAccessPeer(&can, i, j);
            printf(" %d", can);
        }
        printf("\n");
    }

    GlobalContext ctx;
    ctx.num_ranks = num_ranks;
    ctx.count = count;
    pthread_barrier_init(&ctx.barrier, NULL, num_ranks);

    // Thread arguments: pack rank + context pointer
    struct ThreadArg {
        int rank;
        GlobalContext* ctx;
    };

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

    printf("\nPerformance: %.2f ms, AlgBW: %.2f GB/s, BusBW: %.2f GB/s\n",
           max_ms, algbw, busbw);

    pthread_barrier_destroy(&ctx.barrier);
    return 0;
}

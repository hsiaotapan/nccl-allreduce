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

#define CHECK_NCCL(call)                                                         \
    do {                                                                          \
        ncclResult_t res = call;                                                 \
        if (res != ncclSuccess) {                                                \
            fprintf(stderr, "NCCL error at %s:%d: %s\n", __FILE__, __LINE__,     \
                    ncclGetErrorString(res));                                     \
            exit(1);                                                              \
        }                                                                        \
    } while (0)

struct BenchArgs {
    int rank;
    int num_ranks;
    int count;
    int warmup_iters;
    int bench_iters;
    ncclComm_t comm;
    cudaStream_t stream;
    double* elapsed_ms;
};

void* nccl_bench_thread(void* arg) {
    BenchArgs* a = (BenchArgs*)arg;
    CHECK_CUDA(cudaSetDevice(a->rank));

    float* d_sendbuf;
    float* d_recvbuf;
    CHECK_CUDA(cudaMalloc(&d_sendbuf, a->count * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_recvbuf, a->count * sizeof(float)));

    // Init data
    float* h_buf = (float*)malloc(a->count * sizeof(float));
    for (int i = 0; i < a->count; i++) h_buf[i] = (float)(a->rank + 1);
    CHECK_CUDA(cudaMemcpy(d_sendbuf, h_buf, a->count * sizeof(float), cudaMemcpyHostToDevice));

    // Warmup
    for (int i = 0; i < a->warmup_iters; i++) {
        CHECK_NCCL(ncclAllReduce(d_sendbuf, d_recvbuf, a->count,
                    ncclFloat, ncclSum, a->comm, a->stream));
        CHECK_CUDA(cudaStreamSynchronize(a->stream));
    }

    // Benchmark
    struct timeval t0, t1;
    CHECK_CUDA(cudaStreamSynchronize(a->stream));
    gettimeofday(&t0, NULL);

    for (int i = 0; i < a->bench_iters; i++) {
        CHECK_NCCL(ncclAllReduce(d_sendbuf, d_recvbuf, a->count,
                    ncclFloat, ncclSum, a->comm, a->stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(a->stream));
    gettimeofday(&t1, NULL);

    *a->elapsed_ms = ((t1.tv_sec - t0.tv_sec) * 1000.0 +
                      (t1.tv_usec - t0.tv_usec) / 1000.0) / a->bench_iters;

    // Verify
    CHECK_CUDA(cudaMemcpy(h_buf, d_recvbuf, a->count * sizeof(float), cudaMemcpyDeviceToHost));
    float expected = (float)(a->num_ranks * (a->num_ranks + 1)) / 2.0f;
    int errors = 0;
    for (int i = 0; i < a->count && i < 100; i++) {
        if (fabsf(h_buf[i] - expected) > 1e-3f) errors++;
    }
    if (errors > 0)
        printf("GPU %d: NCCL verification FAILED\n", a->rank);

    CHECK_CUDA(cudaFree(d_sendbuf));
    CHECK_CUDA(cudaFree(d_recvbuf));
    free(h_buf);
    return NULL;
}

int main(int argc, char** argv) {
    int num_gpus;
    CHECK_CUDA(cudaGetDeviceCount(&num_gpus));

    int num_ranks = num_gpus;
    int count = 4 * 1024 * 1024;
    int warmup = 10;
    int iters = 100;

    if (argc > 1) num_ranks = atoi(argv[1]);
    if (argc > 2) count = atoi(argv[2]);
    if (argc > 3) iters = atoi(argv[3]);
    if (num_ranks > num_gpus) num_ranks = num_gpus;

    printf("NCCL Benchmark: %d GPUs, %d floats (%.2f MB), %d iterations\n",
           num_ranks, count, count * sizeof(float) / (1024.0f * 1024.0f), iters);

    // Create NCCL communicators
    ncclComm_t comms[8];
    int devs[8];
    for (int i = 0; i < num_ranks; i++) devs[i] = i;
    CHECK_NCCL(ncclCommInitAll(comms, num_ranks, devs));

    // Create streams
    cudaStream_t streams[8];
    for (int i = 0; i < num_ranks; i++) {
        CHECK_CUDA(cudaSetDevice(i));
        CHECK_CUDA(cudaStreamCreate(&streams[i]));
    }

    pthread_t threads[8];
    BenchArgs args[8];
    double elapsed[8];

    for (int r = 0; r < num_ranks; r++) {
        args[r] = {r, num_ranks, count, warmup, iters, comms[r], streams[r], &elapsed[r]};
        pthread_create(&threads[r], NULL, nccl_bench_thread, &args[r]);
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

    printf("\nNCCL AllReduce: %.3f ms avg, AlgBW: %.2f GB/s, BusBW: %.2f GB/s\n",
           avg_ms, algbw, busbw);

    // Cleanup
    for (int i = 0; i < num_ranks; i++) {
        CHECK_CUDA(cudaSetDevice(i));
        CHECK_CUDA(cudaStreamDestroy(streams[i]));
        ncclCommDestroy(comms[i]);
    }
    return 0;
}

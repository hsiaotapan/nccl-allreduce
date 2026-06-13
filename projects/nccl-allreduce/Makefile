NVCC = nvcc
NVCC_FLAGS = -O2 -std=c++17 -arch=sm_89
LDFLAGS = -lcuda -lnccl

all: ring_allreduce multi_gpu_ring nccl_benchmark

ring_allreduce: ring_allreduce.cu
	$(NVCC) $(NVCC_FLAGS) -o $@ $<

multi_gpu_ring: multi_gpu_ring.cu
	$(NVCC) $(NVCC_FLAGS) -o $@ $< $(LDFLAGS)

nccl_benchmark: nccl_benchmark.cu
	$(NVCC) $(NVCC_FLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -f ring_allreduce multi_gpu_ring nccl_benchmark

.PHONY: all clean

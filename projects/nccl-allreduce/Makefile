NVCC = nvcc
NVCC_FLAGS = -O2 -std=c++17
LDFLAGS_NCCL = -lnccl
ARCH ?= sm_89

all: ring_allreduce multi_gpu_ring nccl_benchmark

ring_allreduce: ring_allreduce.cu
	$(NVCC) $(NVCC_FLAGS) -arch=$(ARCH) -o $@ $<

multi_gpu_ring: multi_gpu_ring.cu
	$(NVCC) $(NVCC_FLAGS) -arch=$(ARCH) -o $@ $< -lpthread

nccl_benchmark: nccl_benchmark.cu
	$(NVCC) $(NVCC_FLAGS) -arch=$(ARCH) -o $@ $< $(LDFLAGS_NCCL) -lpthread

bench: all
	@echo "=== Single GPU IPC (4 ranks, 4M floats) ==="
	./ring_allreduce 4 4194304
	@echo ""
	@echo "=== Multi-GPU Ring ==="
	./multi_gpu_ring
	@echo ""
	@echo "=== NCCL Baseline ==="
	./nccl_benchmark

sweep: multi_gpu_ring nccl_benchmark
	@echo "size_floats,custom_ms,nccl_ms,custom_busbw,nccl_busbw"
	@for size in 1024 4096 16384 65536 262144 1048576 4194304 16777216; do \
		custom=$$(./multi_gpu_ring 0 $$size 2>/dev/null | grep "Performance" | awk '{print $$2, $$NF}'); \
		nccl=$$(./nccl_benchmark 0 $$size 50 2>/dev/null | grep "AllReduce" | awk '{print $$3, $$NF}'); \
		echo "$$size,$$custom,$$nccl"; \
	done

clean:
	rm -f ring_allreduce multi_gpu_ring nccl_benchmark

.PHONY: all clean bench sweep

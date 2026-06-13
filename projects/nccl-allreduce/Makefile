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
	@echo "=== Multi-GPU Ring (pipeline=4) ==="
	./multi_gpu_ring 0 4194304 4
	@echo ""
	@echo "=== NCCL Baseline ==="
	./nccl_benchmark 0 4194304 100

sweep: multi_gpu_ring nccl_benchmark
	@printf "%-12s %-10s %-10s %-10s %-10s %-10s\n" "Size(B)" "Custom_ms" "NCCL_ms" "Custom_BW" "NCCL_BW" "Ratio"
	@for size in 1024 4096 16384 65536 262144 1048576 4194304 16777216; do \
		custom_ms=$$(./multi_gpu_ring 0 $$size 4 2>&1 | grep "Time (max)" | awk '{print $$3}'); \
		custom_bw=$$(./multi_gpu_ring 0 $$size 4 2>&1 | grep "BusBW" | awk '{print $$2}'); \
		nccl_ms=$$(./nccl_benchmark 0 $$size 100 2>&1 | grep "Latency" | awk '{print $$2}'); \
		nccl_bw=$$(./nccl_benchmark 0 $$size 100 2>&1 | grep "BusBW" | awk '{print $$2}'); \
		printf "%-12d %-10s %-10s %-10s %-10s\n" $$(($$size * 4)) "$$custom_ms" "$$nccl_ms" "$$custom_bw" "$$nccl_bw"; \
	done

clean:
	rm -f ring_allreduce multi_gpu_ring nccl_benchmark

.PHONY: all clean bench sweep

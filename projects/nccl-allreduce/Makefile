NVCC = nvcc
NVCC_FLAGS = -O2 -std=c++17
LDFLAGS_NCCL = -lnccl
ARCH ?= sm_100

# Default: only build what doesn't need NCCL
all: ring_allreduce multi_gpu_ring

# Build with NCCL (AutoDL multi-GPU)
with-nccl: ring_allreduce multi_gpu_ring nccl_benchmark

ring_allreduce: ring_allreduce.cu
	$(NVCC) $(NVCC_FLAGS) -arch=$(ARCH) -o $@ $< -lpthread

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

bench-nccl: with-nccl
	@echo "=== Single GPU IPC (4 ranks, 4M floats) ==="
	./ring_allreduce 4 4194304
	@echo ""
	@echo "=== Multi-GPU Ring (pipeline=4) ==="
	./multi_gpu_ring 0 4194304 4
	@echo ""
	@echo "=== NCCL Baseline ==="
	./nccl_benchmark 0 4194304 100

sweep: with-nccl
	@echo "=== Bandwidth Sweep: Custom Ring vs NCCL ==="
	@printf "%-12s %-12s %-12s %-12s %-12s %-8s\n" "Size(B)" "Custom(ms)" "NCCL(ms)" "Custom_BW" "NCCL_BW" "Ratio"
	@printf "%-12s %-12s %-12s %-12s %-12s %-8s\n" "--------" "----------" "--------" "---------" "-------" "-----"
	@for size in 256 1024 4096 16384 65536 262144 1048576 4194304 16777216; do \
		c_out=$$(./multi_gpu_ring 0 $$size 4 2>&1); \
		c_ms=$$(echo "$$c_out" | grep "Time (max)" | awk '{print $$3}'); \
		c_bw=$$(echo "$$c_out" | grep "BusBW" | awk '{print $$2}'); \
		n_out=$$(./nccl_benchmark 0 $$size 100 2>&1); \
		n_ms=$$(echo "$$n_out" | grep "Latency" | awk '{print $$2}'); \
		n_bw=$$(echo "$$n_out" | grep "BusBW" | awk '{print $$2}'); \
		if [ -n "$$c_bw" ] && [ -n "$$n_bw" ]; then \
			ratio=$$(echo "$$c_bw $$n_bw" | awk '{if($$2>0) printf "%.1f%%", $$1/$$2*100; else print "N/A"}'); \
		else \
			ratio="N/A"; \
		fi; \
		printf "%-12d %-12s %-12s %-12s %-12s %-8s\n" $$(($$size * 4)) "$${c_ms:-N/A}" "$${n_ms:-N/A}" "$${c_bw:-N/A}" "$${n_bw:-N/A}" "$$ratio"; \
	done

sweep-ipc: ring_allreduce
	@echo "=== Single-GPU Thread Sweep (4 ranks) ==="
	@printf "%-12s %-12s %-12s %-12s %-12s %-12s\n" "Size(B)" "Time(ms)" "BusBW" "Memcpy%" "Kernel%" "Barrier%"
	@printf "%-12s %-12s %-12s %-12s %-12s %-12s\n" "--------" "--------" "------" "-------" "-------" "--------"
	@for size in 1024 4096 16384 65536 262144 1048576 4194304; do \
		out=$$(./ring_allreduce 4 $$size 2>&1); \
		t_ms=$$(echo "$$out" | grep "Total time" | awk '{print $$5}'); \
		bw=$$(echo "$$out" | grep "BusBW" | awk '{print $$2}'); \
		mcpy=$$(echo "$$out" | grep "breakdown" | sed 's/.*memcpy=//;s/%%.*//' ); \
		kern=$$(echo "$$out" | grep "breakdown" | sed 's/.*kernel=//;s/%%.*//' ); \
		barr=$$(echo "$$out" | grep "breakdown" | sed 's/.*barrier\/sync=//;s/%%.*//'); \
		printf "%-12d %-12s %-12s %-12s %-12s %-12s\n" $$(($$size * 4)) "$${t_ms:-N/A}" "$${bw:-N/A}" "$${mcpy:-N/A}%%" "$${kern:-N/A}%%" "$${barr:-N/A}%%"; \
	done

clean:
	rm -f ring_allreduce multi_gpu_ring nccl_benchmark

.PHONY: all with-nccl clean bench bench-nccl sweep sweep-ipc

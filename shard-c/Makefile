CC ?= gcc
CFLAGS ?= -O3 -march=native -fopenmp -Wall -Wextra -Wno-unused-parameter
DNNL_DIR ?= third_party/onednn
all: shard_c bench_kernels
shard_c: shard_c.c luts.h
	$(CC) $(CFLAGS) -DCIN_HAVE_BROTLI -I$(DNNL_DIR)/include shard_c.c -o $@ -L$(DNNL_DIR)/lib -ldnnl -Wl,-rpath,$(abspath $(DNNL_DIR)/lib) -lbrotlienc -lbrotlidec -lm
shard_c_nodnnl: shard_c.c luts.h
	$(CC) $(CFLAGS) -DCIN_NO_DNNL shard_c.c -o $@ -lm
bench_kernels: bench_kernels.cpp
	g++ -O3 -march=native -fopenmp -I$(DNNL_DIR)/include bench_kernels.cpp -o $@ -L$(DNNL_DIR)/lib -ldnnl -Wl,-rpath,$(abspath $(DNNL_DIR)/lib)
clean:
	rm -f shard_c shard_c_nodnnl bench_kernels

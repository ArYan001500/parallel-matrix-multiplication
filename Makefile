MPICC ?= mpicc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra
.PHONY: all check

all: build/matmul build/blocks build/omp-recursive build/mpi-recursive

build/matmul: p3_matmul.c | build
	$(CC) $(CFLAGS) -fopenmp $< -o $@

build/blocks: p3_matmul.c | build
	$(MPICC) $(CFLAGS) -DUSE_MPI $< -o $@

build/omp-recursive: recursive.c | build
	$(CC) $(CFLAGS) -fopenmp $< -o $@

build/mpi-recursive: recursive.c | build
	$(MPICC) $(CFLAGS) -DUSE_MPI $< -o $@

check: all
	python3 check.py

build:
	mkdir -p $@

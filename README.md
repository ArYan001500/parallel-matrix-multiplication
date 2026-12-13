# Matrix multiplication with OpenMP and MPI

This project was part of the **Parallel Processing** course taught by **Prof. Massoud Reza Hashemi** at **Isfahan University of Technology (IUT)**. All reported benchmarks ran on the university's computing cluster.

On the 8 × 8 input, the sequential loop took a median of **0.316 µs**. With 1,024 rows, the lowest median time came from four OpenMP threads and 2 × 2 output tiles. It took **0.26059 s**, compared with **1.35747 s** for the sequential loop.

![Median time and range for the sequential, element and tile implementations](data/university-performance.png)

## Build and check

Use Linux with GCC, OpenMP, Open MPI, Make and Python 3.9 or later. The programs read Linux CPU affinity data so the output includes the actual placement. Run as a regular user.

```sh
make check
python3 results.py
```

The first command builds four executables and checks every entry of the small product in all seven modes. The second reads [108 recorded measurements](data/trials.csv), checks the matrix hashes and prints the median time, speedup and efficiency. It runs without a compiler or cluster.

## Who owns the result?

[The element and tile implementations](p3_matmul.c) give each output location one writer. An element task computes one dot product. A tile task accumulates four entries together. At size 8, there are 64 cells or 16 output tiles. In the MPI version, rank zero gathers the finished pieces.

[The recursive implementation](recursive.c) divides each input into quadrants down to 2 × 2 matrix products. Several workers can contribute to one output tile. Each worker keeps a private partial matrix, then the program adds the matrices entry by entry. MPI uses `MPI_Reduce` with `MPI_SUM`. OpenMP uses a barrier followed by a parallel summation loop.

The plot covers the 78 runs with a single writer per output. The other 30 trials tested the recursive implementation separately.

| Method at N = 1024 | Workers | Median time | Speedup over sequential |
| --- | ---: | ---: | ---: |
| Sequential | 1 | 1.35747 s | 1.000 |
| OpenMP, elements | 4 | 0.53884 s | 2.519 |
| OpenMP, tiles | 4 | 0.26059 s | 5.209 |
| OpenMP, recursive | 4 | 0.38799 s | 3.499 |
| MPI, tiles | 6 | 1.39772 s | 0.971 |
| MPI, recursive | 6 | 2.76828 s | 0.490 |

The sequential reference computes one cell at a time. The tile speedup includes the effect of changing the memory access pattern as well as running on four cores.

## Run individual cases

Each executable takes a mode, matrix size, worker count and output file. Use a fresh destination for each result. The programs write row-major signed 32-bit integers in native byte order.

```sh
make
./build/matmul seq 8 1 build/reference.i32
./build/matmul omp-element 8 4 build/element.i32
./build/matmul omp-tile 8 4 build/tile.i32
./build/omp-recursive omp-recursive 8 4 build/recursive.i32
mpiexec --oversubscribe -n 3 ./build/blocks mpi-element 8 3 build/mpi-element.i32
mpiexec --oversubscribe -n 3 ./build/blocks mpi-tile 8 3 build/mpi-tile.i32
mpiexec --oversubscribe -n 3 ./build/mpi-recursive mpi-recursive 8 3 build/mpi-rec.i32
cmp build/reference.i32 build/mpi-rec.i32
```

For zero-based indices, `A[i,j] = 1 + (i+j) % 8` and `B[i,j] = 8 - (i+j) % 8`. At size 1,024, each dot product repeats the eight-term pattern 128 times. The first entry therefore changes from 120 to 15,360. The [small matrix](data/corner-8.csv) and the [upper left corner of the large matrix](data/corner-1024.csv) show the same factor throughout.

## Repeat the full sweep

The recorded runs used GCC 11.4 and Open MPI 4.1.2 on three nodes with four physical cores each. Use a three-line `hosts.txt` with one allocated host per line, each followed by `slots=4`. Start on the first node with a shared directory or place the executables at the same path on all three nodes.

```sh
python3 benchmark.py --hostfile hosts.txt --output runs/sample.csv
python3 results.py runs/sample.csv
```

[benchmark.py](benchmark.py) pins the sequential loop to one logical CPU. OpenMP runs on the first node. MPI distributes 3, 6 or 12 ranks evenly across the three nodes. Some OpenMP runs deliberately use 64 threads on four physical cores. The 64 private partial matrices alone take 256 MiB at size 1,024.

Each configuration has three trials. At size 8, the program divides the time for a batch of 100 products by 100. At size 1,024 it times one product. MPI time includes input broadcasts and assembly of the result. The `kernel` column records the compute region separately for MPI. Speedup is the sequential median divided by the parallel median. Efficiency divides that speedup by the number of workers.

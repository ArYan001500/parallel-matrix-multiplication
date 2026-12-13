"""Check every entry of an 8 x 8 product, including uneven work splits."""
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory


def product():
    a = [[1 + (i + j) % 8 for j in range(8)] for i in range(8)]
    b = [[8 - (i + j) % 8 for j in range(8)] for i in range(8)]
    return [sum(x * y for x, y in zip(row, col)) for row in a for col in zip(*b)]


def check(path, mode, binary, workers):
    cmd = ["./build/" + binary, mode, "8", str(workers), str(path)]
    if mode.startswith("mpi-"):
        cmd = ["mpiexec", "--oversubscribe", "-n", str(workers), *cmd]
    output = subprocess.check_output(
        cmd, env={**os.environ, "OMP_WAIT_POLICY": "PASSIVE"}, timeout=60,
    )
    assert f"mode={mode} n=8 workers={workers} ".encode() in output
    assert struct.unpack("=64i", path.read_bytes()) == tuple(product())
    print(f"{mode}: all 64 entries matched")


if __name__ == "__main__":
    cases = [
        ("seq", "matmul", 1),
        ("omp-element", "matmul", 4),
        ("omp-tile", "matmul", 4),
        ("omp-recursive", "omp-recursive", 4),
        ("mpi-element", "blocks", 3),
        ("mpi-tile", "blocks", 3),
        ("mpi-recursive", "mpi-recursive", 3),
    ]
    with TemporaryDirectory() as work:
        for mode, binary, count in cases:
            check(Path(work) / (mode + ".i32"), mode, binary, count)

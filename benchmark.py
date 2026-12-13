"""Run the two problem sizes on a three-node Linux allocation."""
import argparse
import csv
from pathlib import Path
import subprocess
import hashlib
import os
import struct
from tempfile import TemporaryDirectory

from check import product


def configurations():
    yield "seq", "matmul", 1
    for p in (4, 64):
        yield "omp-element", "matmul", p
    for p in (2, 4, 8, 16):
        yield "omp-tile", "matmul", p
    for mode in ("mpi-element", "mpi-tile"):
        for p in (3, 6, 12):
            yield mode, "blocks", p
    for p in (4, 64):
        yield "omp-recursive", "omp-recursive", p
    for p in (3, 6, 12):
        yield "mpi-recursive", "mpi-recursive", p


def measure(hostfile, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_DYNAMIC="FALSE", OMP_WAIT_POLICY="PASSIVE")
    with TemporaryDirectory() as work, output.open("x", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["mode", "n", "workers", "trial", "seconds", "kernel",
                         "batch", "matrix_sha256"])
        for n in (8, 1024):
            scale = n // 8
            corner = [scale * value for value in product()]
            expected = b"".join(struct.pack("=8i", *corner[i:i+8]) * scale
                                for i in range(0, 64, 8)) * scale
            for mode, binary, p in configurations():
                prefix = []
                settings = env.copy()
                if mode == "seq":
                    prefix = ["taskset", "-c", str(min(os.sched_getaffinity(0)))]
                    settings["OMP_PROC_BIND"] = "FALSE"
                elif mode.startswith("omp-"):
                    settings.update(OMP_PLACES="cores", OMP_PROC_BIND="spread")
                else:
                    prefix = ["mpiexec", "--hostfile", str(hostfile), "-n", str(p),
                              "--map-by", f"ppr:{p // 3}:node", "--bind-to", "core",
                              "--nooversubscribe"]
                for trial in range(1, 4):
                    dest = Path(work) / f"{mode}-{n}-{p}-{trial}.i32"
                    cmd = [*prefix, f"./build/{binary}", mode, str(n), str(p), str(dest)]
                    text = subprocess.check_output(cmd, env=settings, timeout=300, text=True)
                    line, = [s for s in text.splitlines() if s.startswith("RESULT ")]
                    fields = dict(v.split("=") for v in line.split()[1:])
                    result = dest.read_bytes()
                    if result != expected or int(fields["workers"]) != p:
                        raise ValueError(f"Incorrect matrix or worker count in {mode}")
                    writer.writerow([mode, n, p, trial, fields["seconds"], fields["kernel"],
                                     fields["batch"], hashlib.sha256(result).hexdigest()])
                    fp.flush()
                    dest.unlink()
                print(f"{mode}, n={n}, workers={p} verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hostfile", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/trials.csv"))
    args = parser.parse_args()
    measure(args.hostfile.resolve(strict=True), args.output)

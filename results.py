"""Recompute the reported statistics from the archived trials."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median
import sys
from hashlib import sha256
import struct

from check import product


def main():
    data = Path(__file__).with_name("data")
    groups = defaultdict(list)
    hashes = {}
    base = product()
    for n in (8, 1024):
        # The inputs repeat every eight indices along all three axes.
        scale = n // 8
        corner = [[scale * x for x in base[i:i + 8]] for i in range(0, 64, 8)]
        with (data / f"corner-{n}.csv").open() as fp:
            assert corner == [[int(x) for x in row] for row in csv.reader(fp)]
        matrix = b"".join(struct.pack("<8i", *row) * scale for row in corner) * scale
        hashes[n] = sha256(matrix).hexdigest()
    trials = Path(sys.argv[1]) if len(sys.argv) > 1 else data / "trials.csv"
    with trials.open() as fp:
        for row in csv.DictReader(fp):
            n, workers = int(row["n"]), int(row["workers"])
            assert int(row["batch"]) == (100 if n == 8 else 1)
            assert row["matrix_sha256"] == hashes[n]
            groups[n, row["mode"], workers].append((int(row["trial"]), float(row["seconds"])))
    assert len(groups) == 36
    times = {}
    for key, samples in groups.items():
        assert sorted(i for i, _ in samples) == [1, 2, 3]
        times[key] = median(value for _, value in samples)
    print("n mode workers median_s speedup efficiency")
    for (n, mode, workers), seconds in sorted(times.items()):
        speedup = times[n, "seq", 1] / seconds
        print(n, mode, workers, f"{seconds:.9g} {speedup:.5f} {speedup / workers:.5f}")


if __name__ == "__main__":
    main()

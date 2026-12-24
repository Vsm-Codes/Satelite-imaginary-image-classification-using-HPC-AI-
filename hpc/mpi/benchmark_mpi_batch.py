import csv
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean, stdev

PROCESS_COUNTS = [1, 2, 4]
REPEATS = 3

INPUT_DIR = "data/eurosat/eurosat/2750/HerbaceousVegetation"
SCRIPT = "hpc/mpi/batch_predict_mpi.py"
OUTPUT = Path("outputs/mpi_batch_benchmark.csv")

env = os.environ.copy()
env["PYTHONPATH"] = os.getcwd()
env["OMP_NUM_THREADS"] = "1"
env["MKL_NUM_THREADS"] = "1"

records = []

for processes in PROCESS_COUNTS:
    for repeat in range(1, REPEATS + 1):
        output_file = f"outputs/mpi_batch_p{processes}_r{repeat}.csv"

        command = [
            "mpirun",
            "--oversubscribe",
            "-np", str(processes),
            sys.executable,
            SCRIPT,
            "--input", INPUT_DIR,
            "--output", output_file,
            "--batch-size", "8"
        ]

        print(
            f"\nRunning MPI processes={processes}, "
            f"repeat={repeat}/{REPEATS}",
            flush=True
        )

        start = time.perf_counter()

        result = subprocess.run(
            command,
            env=env,
            capture_output=True,
            text=True
        )

        elapsed = time.perf_counter() - start

        if result.returncode != 0:
            print(result.stdout)
            print(result.stderr)
            raise RuntimeError(
                f"MPI benchmark failed: processes={processes}"
            )

        match = re.search(
            r"Maximum inference time:\s*([\d.]+)\s*seconds",
            result.stdout
        )

        count_match = re.search(
            r"Successful predictions:\s*(\d+)",
            result.stdout
        )

        if not match or not count_match:
            print(result.stdout)
            raise RuntimeError("Could not parse MPI output.")

        inference_time = float(match.group(1))
        images = int(count_match.group(1))

        if images != 3000:
            raise RuntimeError(
                f"Expected 3000 predictions, got {images}"
            )

        records.append({
            "processes": processes,
            "repeat": repeat,
            "images": images,
            "inference_time_sec": inference_time,
            "total_wall_time_sec": round(elapsed, 3)
        })

        print(
            f"Inference: {inference_time:.2f}s | "
            f"Wall time: {elapsed:.2f}s",
            flush=True
        )

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "processes",
            "repeat",
            "images",
            "inference_time_sec",
            "total_wall_time_sec"
        ]
    )
    writer.writeheader()
    writer.writerows(records)

baseline = mean(
    r["inference_time_sec"]
    for r in records if r["processes"] == 1
)

print("\n========== MPI SCALING SUMMARY ==========")

for processes in PROCESS_COUNTS:
    times = [
        r["inference_time_sec"]
        for r in records if r["processes"] == processes
    ]

    avg = mean(times)
    deviation = stdev(times) if len(times) > 1 else 0
    speedup = baseline / avg
    efficiency = speedup / processes * 100

    print(
        f"{processes} processes | "
        f"Mean: {avg:.2f}s | "
        f"Std: {deviation:.2f}s | "
        f"Speedup: {speedup:.2f}x | "
        f"Efficiency: {efficiency:.2f}%"
    )

print(f"\nCSV saved: {OUTPUT}")

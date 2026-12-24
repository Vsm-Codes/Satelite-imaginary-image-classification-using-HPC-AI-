import csv
import os
import re
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "hpc/mpi/resnet50_mpi_inference.py"
OUTPUT = PROJECT_ROOT / "outputs/mpi_benchmark.csv"

PROCESS_COUNTS = [1, 2, 4]
REPEATS = 3

env = os.environ.copy()
env["PYTHONPATH"] = str(PROJECT_ROOT)
env["OMP_NUM_THREADS"] = "1"

results = []

for processes in PROCESS_COUNTS:
    for repeat in range(1, REPEATS + 1):
        print(
            f"\nRunning MPI processes={processes}, "
            f"repeat={repeat}/{REPEATS}",
            flush=True
        )

        command = [
            "mpirun",
            "--oversubscribe",
            "-np",
            str(processes),
            sys.executable,
            str(SCRIPT)
        ]

        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=env,
            capture_output=True,
            text=True
        )

        if completed.returncode != 0:
            print("Benchmark failed!")
            print(completed.stdout)
            print(completed.stderr)
            sys.exit(completed.returncode)

        match = re.search(
            r"Inference time:\s+([\d.]+)\s+seconds",
            completed.stdout
        )

        accuracy_match = re.search(
            r"Test accuracy:\s+([\d.]+)%",
            completed.stdout
        )

        if not match or not accuracy_match:
            print("Could not extract benchmark results.")
            print(completed.stdout)
            sys.exit(1)

        elapsed = float(match.group(1))
        accuracy = float(accuracy_match.group(1))

        results.append({
            "processes": processes,
            "repeat": repeat,
            "inference_time_sec": elapsed,
            "accuracy_pct": accuracy
        })

        print(f"Inference time: {elapsed:.2f} seconds")
        print(f"Accuracy: {accuracy:.2f}%")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "processes",
            "repeat",
            "inference_time_sec",
            "accuracy_pct"
        ]
    )
    writer.writeheader()
    writer.writerows(results)

print(f"\nBenchmark results saved to: {OUTPUT}")

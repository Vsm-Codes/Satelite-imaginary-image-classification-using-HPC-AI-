import csv
from collections import defaultdict
from statistics import mean

import matplotlib.pyplot as plt

INPUT = "outputs/mpi_batch_benchmark.csv"
OUTPUT = "outputs/mpi_batch_performance.png"

groups = defaultdict(list)

with open(INPUT, newline="") as file:
    for row in csv.DictReader(file):
        groups[int(row["processes"])].append(
            float(row["inference_time_sec"])
        )

processes = sorted(groups)
times = [mean(groups[p]) for p in processes]

baseline = times[0]
speedups = [baseline / t for t in times]
efficiencies = [
    speedup / p * 100
    for speedup, p in zip(speedups, processes)
]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].bar(
    [str(p) for p in processes],
    times
)
axes[0].set_title("MPI Batch Inference Time")
axes[0].set_xlabel("MPI Processes")
axes[0].set_ylabel("Mean Time (seconds)")
axes[0].grid(axis="y", alpha=0.3)

axes[1].bar(
    [str(p) for p in processes],
    speedups
)
axes[1].plot(
    [str(p) for p in processes],
    processes,
    marker="o",
    linestyle="--",
    label="Ideal speedup"
)
axes[1].set_title("MPI Speedup")
axes[1].set_xlabel("MPI Processes")
axes[1].set_ylabel("Speedup")
axes[1].legend()
axes[1].grid(axis="y", alpha=0.3)

fig.tight_layout()
fig.savefig(OUTPUT, dpi=200)
plt.close(fig)

print("MPI batch performance graph saved:", OUTPUT)

print("\nParallel efficiency:")
for p, speedup, efficiency in zip(
    processes, speedups, efficiencies
):
    print(
        f"{p} processes: "
        f"speedup={speedup:.2f}x, "
        f"efficiency={efficiency:.2f}%"
    )

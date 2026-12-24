import csv
import statistics
from pathlib import Path

CSV_FILE = Path("outputs/mpi_benchmark.csv")
SVG_FILE = Path("outputs/mpi_performance.svg")

if not CSV_FILE.exists():
    raise FileNotFoundError(f"Benchmark CSV not found: {CSV_FILE}")

groups = {}

with CSV_FILE.open(newline="") as file:
    for row in csv.DictReader(file):
        processes = int(row["processes"])
        elapsed = float(row["inference_time_sec"])
        groups.setdefault(processes, []).append(elapsed)

processes = sorted(groups)
averages = {
    p: statistics.mean(groups[p])
    for p in processes
}

if 1 not in averages:
    raise ValueError("1-process baseline is missing.")

baseline = averages[1]

width, height = 900, 520
left, right = 110, 820
top, bottom = 110, 390

max_time = max(averages.values()) * 1.15
bar_width = 100
gap = 110

parts = [
    f'<svg xmlns="http://www.w3.org/2000/svg" '
    f'width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
    '<rect width="100%" height="100%" fill="white"/>',
    '<text x="450" y="45" text-anchor="middle" '
    'font-size="25" font-family="Arial">MPI ResNet50 Performance</text>',
    '<text x="450" y="75" text-anchor="middle" '
    'font-size="15" font-family="Arial">Average of three runs</text>',
]

for i, p in enumerate(processes):
    x = left + 45 + i * (bar_width + gap)
    bar_height = averages[p] / max_time * (bottom - top)
    y = bottom - bar_height
    speedup = baseline / averages[p]

    parts.append(
        f'<rect x="{x}" y="{y:.1f}" width="{bar_width}" '
        f'height="{bar_height:.1f}" fill="#3977b8"/>'
    )
    parts.append(
        f'<text x="{x + bar_width / 2}" y="{y - 10:.1f}" '
        f'text-anchor="middle" font-size="16" font-family="Arial">'
        f'{averages[p]:.2f}s</text>'
    )
    parts.append(
        f'<text x="{x + bar_width / 2}" y="{bottom + 25}" '
        f'text-anchor="middle" font-size="15" font-family="Arial">'
        f'{p} process</text>'
    )

parts.extend([
    f'<line x1="{left}" y1="{bottom}" x2="{right}" '
    f'y2="{bottom}" stroke="black"/>',
    '<text x="450" y="450" text-anchor="middle" '
    'font-size="17" font-family="Arial">MPI process count</text>',
    '<text x="450" y="490" text-anchor="middle" '
    'font-size="15" font-family="Arial">'
    + " | ".join(
        f"{p} process: {baseline / averages[p]:.2f}x"
        for p in processes
    )
    + '</text>',
    '</svg>',
])

SVG_FILE.parent.mkdir(parents=True, exist_ok=True)
SVG_FILE.write_text("\n".join(parts))

print(f"Graph saved: {SVG_FILE}")
print("\nMPI performance summary:")

for p in processes:
    speedup = baseline / averages[p]
    efficiency = speedup / p * 100
    print(
        f"{p} processes | "
        f"Mean: {averages[p]:.2f}s | "
        f"Speedup: {speedup:.2f}x | "
        f"Efficiency: {efficiency:.2f}%"
    )

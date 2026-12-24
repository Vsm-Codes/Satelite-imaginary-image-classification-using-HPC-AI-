import csv
import argparse
import time
from pathlib import Path

import torch
from PIL import Image

from src.resnet50 import create_resnet50
from src.resnet50_preprocessing import resnet50_eval_transform


CHECKPOINT_PATH = Path("outputs/best_resnet50.pth")
CSV_PATH = Path("outputs/single_image_benchmark.csv")

def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark ResNet50 single-image inference."
    )

    parser.add_argument("--image", required=True)
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu"
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=100)

    return parser.parse_args()


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)

def save_benchmark_result(result):
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

    file_exists = CSV_PATH.exists()

    with open(CSV_PATH, "a", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "device",
                "image",
                "warmup_runs",
                "measured_runs",
                "image_loading_ms",
                "preprocessing_ms",
                "mean_latency_ms",
                "median_latency_ms",
                "p95_latency_ms",
            ],
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(result)
def benchmark(args):

    device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    if not Path(args.image).is_file():
        raise FileNotFoundError(args.image)

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(CHECKPOINT_PATH)

    # Load model
    model = create_resnet50(
        num_classes=10,
        pretrained=False,
        freeze_backbone=True
    )

    model.load_state_dict(
        torch.load(
            CHECKPOINT_PATH,
            map_location=device,
            weights_only=True
        )
    )

    model.to(device)
    model.eval()

    # Measure image loading
    start = time.perf_counter()
    image = Image.open(args.image).convert("RGB")
    image_load_time = time.perf_counter() - start

    # Measure preprocessing
    start = time.perf_counter()
    image_tensor = resnet50_eval_transform(image)
    image_tensor = image_tensor.unsqueeze(0).to(device)
    synchronize(device)
    preprocessing_time = time.perf_counter() - start

    # Warmup
    with torch.inference_mode():
        for _ in range(args.warmup):
            model(image_tensor)

    synchronize(device)

    # Inference benchmark
    timings = []

    with torch.inference_mode():
        for _ in range(args.runs):
            synchronize(device)
            start = time.perf_counter()

            outputs = model(image_tensor)

            synchronize(device)
            timings.append(
                (time.perf_counter() - start) * 1000
            )

    timings.sort()

    mean_latency = sum(timings) / len(timings)
    median_latency = timings[len(timings) // 2]
    p95_latency = timings[int(0.95 * (len(timings) - 1))]
    result = {
        "device": str(device),
        "image": args.image,
        "warmup_runs": args.warmup,
        "measured_runs": args.runs,
        "image_loading_ms": round(image_load_time * 1000, 3),
        "preprocessing_ms": round(preprocessing_time * 1000, 3),
        "mean_latency_ms": round(mean_latency, 3),
        "median_latency_ms": round(median_latency, 3),
        "p95_latency_ms": round(p95_latency, 3),
    }

    save_benchmark_result(result)
    print(f"CSV saved: {CSV_PATH}")

    print("\n========== RESNET50 INFERENCE BENCHMARK ==========")
    print(f"Device:                 {device}")
    print(f"Warmup runs:            {args.warmup}")
    print(f"Measured runs:          {args.runs}")
    print(f"Image loading:          {image_load_time * 1000:.3f} ms")
    print(f"Preprocessing:          {preprocessing_time * 1000:.3f} ms")
    print(f"Mean inference latency: {mean_latency:.3f} ms")
    print(f"Median latency:         {median_latency:.3f} ms")
    print(f"P95 latency:            {p95_latency:.3f} ms")


if __name__ == "__main__":
    args = parse_args()

    if args.warmup < 0 or args.runs < 1:
        raise ValueError("Warmup must be non-negative and runs must be positive.")

    benchmark(args)

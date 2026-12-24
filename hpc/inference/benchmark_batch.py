import argparse
import csv
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision.datasets import EuroSAT

from src.resnet50 import create_resnet50
from src.resnet50_preprocessing import resnet50_eval_transform


CHECKPOINT = Path("outputs/best_resnet50.pth")
OUTPUT = Path("outputs/batch_benchmark.csv")
BATCH_SIZES = [1, 4, 8, 16]
WARMUP_BATCHES = 3


def load_images(folder):
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    paths = sorted(
        p for p in Path(folder).rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    )
    if not paths:
        raise RuntimeError("No images found.")
    return paths


def load_model(device):
    dataset = EuroSAT(root="data/eurosat", download=False)
    model = create_resnet50(
        num_classes=len(dataset.classes),
        pretrained=False,
        freeze_backbone=True
    )
    state = torch.load(
        CHECKPOINT, map_location=device, weights_only=True
    )
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def prepare_batch(paths):
    tensors = []
    for path in paths:
        with Image.open(path) as image:
            tensors.append(
                resnet50_eval_transform(image.convert("RGB"))
            )
    return torch.stack(tensors)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def benchmark(model, paths, device, batch_size):
    processed = 0
    start = None

    try:
        # Warmup
        for i in range(min(WARMUP_BATCHES, len(paths) // batch_size)):
            batch_paths = paths[i * batch_size:(i + 1) * batch_size]
            inputs = prepare_batch(batch_paths).to(device)
            with torch.inference_mode():
                model(inputs)
            synchronize(device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        synchronize(device)
        start = time.perf_counter()

        for offset in range(0, len(paths), batch_size):
            batch_paths = paths[offset:offset + batch_size]
            inputs = prepare_batch(batch_paths).to(device)

            with torch.inference_mode():
                model(inputs)

            synchronize(device)
            processed += len(batch_paths)

        elapsed = time.perf_counter() - start

        return {
            "status": "SUCCESS",
            "images": processed,
            "total_time_sec": round(elapsed, 3),
            "images_per_sec": round(processed / elapsed, 2),
            "ms_per_image": round(elapsed * 1000 / processed, 3),
            "peak_gpu_memory_mb": (
                round(torch.cuda.max_memory_allocated() / 1024**2, 2)
                if device.type == "cuda" else ""
            )
        }

    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {
            "status": "OOM",
            "images": processed,
            "total_time_sec": "",
            "images_per_sec": "",
            "ms_per_image": "",
            "peak_gpu_memory_mb": ""
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument(
        "--device", choices=["cpu", "cuda", "both"], default="both"
    )
    args = parser.parse_args()

    paths = load_images(args.input)

    devices = ["cpu", "cuda"] if args.device == "both" else [args.device]
    results = []

    print(f"Images found: {len(paths)}")

    for device_name in devices:
        if device_name == "cuda" and not torch.cuda.is_available():
            print("CUDA unavailable. Skipping.")
            continue

        device = torch.device(device_name)
        print(f"\n========== {device_name.upper()} ==========")

        torch.set_num_threads(8)
        model = load_model(device)

        for batch_size in BATCH_SIZES:
            print(f"Testing batch size {batch_size}...", flush=True)

            result = benchmark(model, paths, device, batch_size)
            row = {
                "device": device_name,
                "batch_size": batch_size,
                **result
            }
            results.append(row)

            print(row)

            if device.type == "cuda":
                torch.cuda.empty_cache()

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "device", "batch_size", "status", "images",
        "total_time_sec", "images_per_sec",
        "ms_per_image", "peak_gpu_memory_mb"
    ]

    with open(OUTPUT, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nBenchmark results saved: {OUTPUT}")


if __name__ == "__main__":
    main()

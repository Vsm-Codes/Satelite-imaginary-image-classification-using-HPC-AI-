"""Benchmark the trained EuroSAT models (Custom CNN, ResNet18, ResNet50).

Run from the project root:
    python -m src.benchmark
    python benchmark.py --device cuda --batch-size 32 --num-workers 4
"""
import argparse
import csv
import statistics
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.dataset import SatelliteDataset
from src.model import SatelliteCNN
from src.resnet18 import create_resnet18
from src.resnet18_dataloader import create_resnet18_dataloaders
from src.resnet50 import create_resnet50
from src.resnet50_dataloader import create_resnet50_dataloaders
from src.split_dataset import create_dataset_splits

CHECKPOINTS = {
    "Custom CNN": "outputs/best_cnn.pth",
    "ResNet18": "outputs/best_resnet18.pth",
    "ResNet50": "outputs/best_resnet50.pth",
}

BUILDERS = {
    "Custom CNN": SatelliteCNN,
    "ResNet18": lambda: create_resnet18(pretrained=False, freeze_backbone=True),
    "ResNet50": lambda: create_resnet50(pretrained=False, freeze_backbone=True),
}


def parse_args():
    p = argparse.ArgumentParser(description="Benchmark satellite classifiers")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--threads", type=int, default=None, help="CPU threads")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--latency-runs", type=int, default=50)
    p.add_argument("--output", default="outputs/benchmark_results.csv")
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("batch-size must be >= 1")

    if args.latency_runs < 2:
        p.error("latency-runs must be >= 2")

    if args.warmup < 0:
        p.error("warmup cannot be negative")

    if args.num_workers < 0:
        p.error("num-workers cannot be negative")

    if args.threads is not None and args.threads < 1:
        p.error("threads must be >= 1")
    return args


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def get_model_size(checkpoint_path):
    return Path(checkpoint_path).stat().st_size / (1024 * 1024)


def create_test_datasets(train_idx, val_idx, test_idx):
    """Keep each model's own transforms; loader settings are applied later."""
    cnn = SatelliteDataset(root="./data/eurosat", indices=test_idx, split="test")
    r18 = create_resnet18_dataloaders(train_idx, val_idx, test_idx)[2].dataset
    r50 = create_resnet50_dataloaders(train_idx, val_idx, test_idx)[2].dataset
    return {"Custom CNN": cnn, "ResNet18": r18, "ResNet50": r50}


def load_model(name, device):
    path = Path(CHECKPOINTS[name])
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    model = BUILDERS[name]()
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()


def synchronize(device):
    # CUDA calls are asynchronous: without this we would time only the launch.
    if device.type == "cuda":
        torch.cuda.synchronize()


def timed_forward(model, images, device):
    synchronize(device)
    start = time.perf_counter()
    logits = model(images)
    synchronize(device)
    return logits, time.perf_counter() - start


def macro_f1(confusion):
    tp = confusion.diag().float()
    denom = (confusion.sum(0) + confusion.sum(1)).float()
    present = confusion.sum(1) > 0
    return (2 * tp[present] / denom[present]).mean().item()


@torch.inference_mode()
def benchmark_inference(model, loader, device, warmup=5, latency_runs=50):
    if len(loader.dataset) == 0:
        raise ValueError("Test dataset is empty.")

    # Warm up on copies of one batch, so no test image is left unevaluated.
    first_images = next(iter(loader))[0].to(device)
    single = first_images[:1]
    for _ in range(warmup):
        model(first_images)
        model(single)

    # True single-image latency (batch size 1).
    times = [timed_forward(model, single, device)[1] * 1000
             for _ in range(latency_runs)]
    median_ms = statistics.median(times)
    p95_ms = statistics.quantiles(times, n=20, method="inclusive")[-1]

    # Batched throughput and accuracy over the whole test set.
    total_time, total_images, confusion = 0.0, 0, None
    for images, labels in loader:
        images = images.to(device)
        logits, elapsed = timed_forward(model, images, device)
        total_time += elapsed
        total_images += images.size(0)

        n = logits.size(1)
        if confusion is None:
            confusion = torch.zeros(n, n, dtype=torch.long)
        pairs = labels.cpu() * n + logits.argmax(1).cpu()
        confusion += torch.bincount(pairs, minlength=n * n).reshape(n, n)

    return {
        "latency_median_ms": median_ms,
        "latency_p95_ms": p95_ms,
        "throughput_img_s": total_images / total_time,
        "accuracy_pct": 100 * confusion.diag().sum().item() / total_images,
        "macro_f1": macro_f1(confusion),
        "test_images": total_images,
    }


def save_results(rows, output):
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available.")
    device = torch.device(args.device)
    if args.threads:
        torch.set_num_threads(args.threads)

    print("\n========== MODEL BENCHMARKING ==========")
    print(f"Device: {device} | batch: {args.batch_size} | "
          f"threads: {torch.get_num_threads()}")

    _, train_idx, val_idx, test_idx = create_dataset_splits()
    datasets = create_test_datasets(train_idx, val_idx, test_idx)

    rows = []
    for name, dataset in datasets.items():
        print(f"\n--- {name} ---")
        try:
            model = load_model(name, device)
        except FileNotFoundError as err:
            print(f"Skipped: {err}")
            continue

        loader = DataLoader(
            dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=device.type == "cuda",
        )
        total, trainable = count_parameters(model)
        row = {
            "model": name,
            "total_params": total,
            "trainable_params": trainable,
            "size_mb": get_model_size(CHECKPOINTS[name]),
            **benchmark_inference(model, loader, device,
                                  args.warmup, args.latency_runs),
        }
        rows.append(row)

        print(f"Parameters:    {total:,} (trainable {trainable:,})")
        print(f"Model size:    {row['size_mb']:.2f} MB")
        print(f"Latency (bs=1): median {row['latency_median_ms']:.2f} ms, "
              f"p95 {row['latency_p95_ms']:.2f} ms")
        print(f"Throughput:    {row['throughput_img_s']:.2f} images/s")
        print(f"Accuracy:      {row['accuracy_pct']:.2f}% | "
              f"macro-F1 {row['macro_f1']:.4f}")

    if not rows:
        raise SystemExit("No models were benchmarked.")
    save_results(rows, args.output)
    print(f"\nSaved: {args.output}")


# The entry point stays LAST, after every function is defined.
if __name__ == "__main__":
    run_benchmark(parse_args())
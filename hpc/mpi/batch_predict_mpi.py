import argparse
import csv
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from mpi4py import MPI
from torchvision.datasets import EuroSAT

from src.resnet50 import create_resnet50
from src.resnet50_preprocessing import resnet50_eval_transform


CHECKPOINT_PATH = Path("outputs/best_resnet50.pth")
DATASET_PATH = "data/eurosat"

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

torch.set_num_threads(1)


def parse_args():
    parser = argparse.ArgumentParser(
        description="MPI batch satellite image classification."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument(
        "--output",
        default="outputs/mpi_batch_predictions.csv"
    )
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def find_images(folder):
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}

    return sorted(
        str(path) for path in Path(folder).rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    )


def load_model(device, num_classes):
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(CHECKPOINT_PATH)

    model = create_resnet50(
        num_classes=num_classes,
        pretrained=False,
        freeze_backbone=True
    )

    state_dict = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model


def predict_batch(model, image_paths, class_names, device):
    tensors = []
    valid_paths = []
    errors = []

    for image_path in image_paths:
        try:
            with Image.open(image_path) as image:
                tensor = resnet50_eval_transform(
                    image.convert("RGB")
                )

            tensors.append(tensor)
            valid_paths.append(image_path)

        except Exception as error:
            errors.append({
                "image": image_path,
                "error": str(error)
            })

    if not tensors:
        return [], errors

    inputs = torch.stack(tensors).to(device)

    with torch.inference_mode():
        outputs = model(inputs)
        probabilities = F.softmax(outputs, dim=1)

    confidences, indices = torch.max(probabilities, dim=1)

    results = []

    for path, confidence, index in zip(
        valid_paths, confidences, indices
    ):
        results.append({
            "image": path,
            "predicted_class": class_names[index.item()],
            "confidence_percent": round(
                confidence.item() * 100, 2
            )
        })

    return results, errors


def main():
    args = parse_args()

    if args.batch_size < 1:
        raise ValueError("Batch size must be positive.")

    # Root rank discovers images and broadcasts the list.
    if rank == 0:
        input_path = Path(args.input)

        if not input_path.is_dir():
            raise NotADirectoryError(
                f"Invalid input directory: {input_path}"
            )

        image_paths = find_images(input_path)

        if not image_paths:
            raise RuntimeError("No supported images found.")
    else:
        image_paths = None

    image_paths = comm.bcast(image_paths, root=0)

    # Load the same class mapping on all ranks.
    dataset = EuroSAT(root=DATASET_PATH, download=False)
    class_names = dataset.classes

    # Strided distribution: each rank gets different images.
    local_paths = image_paths[rank::size]

    print(
        f"Rank {rank}/{size}: assigned {len(local_paths)} images",
        flush=True
    )

    # Each MPI rank loads its own CPU model.
    device = torch.device("cpu")
    model = load_model(device, len(class_names))

    local_results = []
    local_errors = []

    comm.Barrier()
    start_time = MPI.Wtime()

    for start in range(0, len(local_paths), args.batch_size):
        batch_paths = local_paths[start:start + args.batch_size]

        results, errors = predict_batch(
            model,
            batch_paths,
            class_names,
            device
        )

        local_results.extend(results)
        local_errors.extend(errors)

    local_elapsed = MPI.Wtime() - start_time

    print(
        f"Rank {rank}: predicted {len(local_results)} images "
        f"in {local_elapsed:.2f} seconds",
        flush=True
    )

    # Collect predictions and errors at root.
    gathered_results = comm.gather(local_results, root=0)
    gathered_errors = comm.gather(local_errors, root=0)

    max_elapsed = comm.reduce(
        local_elapsed,
        op=MPI.MAX,
        root=0
    )

    if rank == 0:
        all_results = [
            result
            for rank_results in gathered_results
            for result in rank_results
        ]

        all_errors = [
            error
            for rank_errors in gathered_errors
            for error in rank_errors
        ]

        # Restore original input ordering.
        order = {
            path: index
            for index, path in enumerate(image_paths)
        }
        all_results.sort(
            key=lambda row: order[row["image"]]
        )

        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", newline="") as file:
            fields = [
                "image",
                "predicted_class",
                "confidence_percent"
            ]
            writer = csv.DictWriter(
                file,
                fieldnames=fields
            )
            writer.writeheader()
            writer.writerows(all_results)

        total = len(image_paths)
        successful = len(all_results)
        skipped = len(all_errors)

        print("\n========== MPI BATCH CLASSIFICATION ==========")
        print(f"MPI processes:          {size}")
        print(f"Total images:           {total}")
        print(f"Successful predictions: {successful}")
        print(f"Skipped images:         {skipped}")
        print(f"Maximum inference time: {max_elapsed:.2f} seconds")

        if max_elapsed > 0:
            print(
                f"Aggregate throughput:   "
                f"{successful / max_elapsed:.2f} images/sec"
            )

        print(f"Output CSV:              {output_path}")

        if all_errors:
            print("\nSkipped image details:")
            for error in all_errors[:10]:
                print(f"{error['image']}: {error['error']}")

        print("===============================================")


if __name__ == "__main__":
    main()

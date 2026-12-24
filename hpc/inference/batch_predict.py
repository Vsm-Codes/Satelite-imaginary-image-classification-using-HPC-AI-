import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.datasets import EuroSAT

from src.resnet50 import create_resnet50
from src.resnet50_preprocessing import resnet50_eval_transform


CHECKPOINT_PATH = Path("outputs/best_resnet50.pth")
DATASET_PATH = "data/eurosat"
OUTPUT_PATH = Path("outputs/batch_predictions.csv")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch satellite image classification using ResNet50."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument(
        "--device", choices=["auto", "cpu", "cuda"], default="auto"
    )
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def find_images(input_path):
    input_path = Path(input_path)

    if not input_path.is_dir():
        raise NotADirectoryError(f"Invalid input directory: {input_path}")

    extensions = {".jpg", ".jpeg", ".png", ".bmp"}

    images = sorted(
        path for path in input_path.rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    )

    if not images:
        raise RuntimeError("No supported images found.")

    return images


def load_model(device, class_count):
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(CHECKPOINT_PATH)

    model = create_resnet50(
        num_classes=class_count,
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

    for image_path in image_paths:
        try:
            with Image.open(image_path) as image:
                tensor = resnet50_eval_transform(image.convert("RGB"))

            tensors.append(tensor)
            valid_paths.append(image_path)

        except Exception as error:
            print(f"Skipping {image_path}: {error}")

    if not tensors:
        return []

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
            "image": str(path),
            "predicted_class": class_names[index.item()],
            "confidence_percent": round(confidence.item() * 100, 2)
        })

    return results


def save_results(results):
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", newline="") as file:
        fields = ["image", "predicted_class", "confidence_percent"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)


def main():
    args = parse_args()

    if args.batch_size < 1:
        raise ValueError("Batch size must be positive.")

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")
        device = torch.device(args.device)

    dataset = EuroSAT(root=DATASET_PATH, download=False)
    class_names = dataset.classes

    image_paths = find_images(args.input)
    model = load_model(device, len(class_names))

    all_results = []

    for start in range(0, len(image_paths), args.batch_size):
        batch_paths = image_paths[start:start + args.batch_size]

        results = predict_batch(
            model, batch_paths, class_names, device
        )

        all_results.extend(results)

        print(
            f"Processed {min(start + args.batch_size, len(image_paths))}"
            f"/{len(image_paths)} images"
        )

    save_results(all_results)

    print("\n========== BATCH CLASSIFICATION ==========")
    print(f"Device: {device}")
    print(f"Total images found: {len(image_paths)}")
    print(f"Successful predictions: {len(all_results)}")
    print(f"Skipped images: {len(image_paths) - len(all_results)}")
    print(f"Results saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

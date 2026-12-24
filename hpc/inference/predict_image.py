import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.datasets import EuroSAT

from src.resnet50 import create_resnet50
from src.resnet50_preprocessing import resnet50_eval_transform


CHECKPOINT_PATH = Path("outputs/best_resnet50.pth")
DATASET_PATH = "data/eurosat"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Classify a satellite image using ResNet50."
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the satellite image."
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Inference device (default: auto)."
    )

    return parser.parse_args()


def predict(image_path, device):

    if not Path(image_path).is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {CHECKPOINT_PATH}"
        )

    dataset = EuroSAT(
        root=DATASET_PATH,
        download=False
    )

    class_names = dataset.classes

    model = create_resnet50(
        num_classes=len(class_names),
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

    image = Image.open(image_path).convert("RGB")
    image_tensor = resnet50_eval_transform(image)
    image_tensor = image_tensor.unsqueeze(0).to(device)

    with torch.inference_mode():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)

    confidence, predicted_index = torch.max(
        probabilities, dim=1
    )

    predicted_class = class_names[predicted_index.item()]
    confidence_percent = confidence.item() * 100

    top_probabilities, top_indices = torch.topk(
        probabilities, k=3, dim=1
    )

    print("\n========== SATELLITE IMAGE CLASSIFICATION ==========")
    print(f"Image: {image_path}")
    print(f"Device: {device}")
    print(f"Predicted Class: {predicted_class}")
    print(f"Confidence: {confidence_percent:.2f}%")

    print("\nTop 3 Predictions:")

    for probability, index in zip(
        top_probabilities[0],
        top_indices[0]
    ):
        print(
            f"{class_names[index.item()]:25s} "
            f"{probability.item() * 100:.2f}%"
        )


if __name__ == "__main__":
    args = parse_args()

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")

        device = torch.device(args.device)

    predict(args.image, device)

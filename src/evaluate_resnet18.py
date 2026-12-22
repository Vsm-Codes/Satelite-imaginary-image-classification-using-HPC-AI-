
import torch
from sklearn.metrics import classification_report, confusion_matrix

from src.resnet18 import create_resnet18
from src.split_dataset import create_dataset_splits
from src.resnet18_dataloader import create_resnet18_dataloaders


DEVICE = torch.device("cpu")
CHECKPOINT_PATH = "outputs/best_resnet18.pth"


def evaluate():

    # Load dataset splits
    dataset, train_idx, val_idx, test_idx = create_dataset_splits()

    # Create test DataLoader
    _, _, test_loader = create_resnet18_dataloaders(
        train_idx, val_idx, test_idx
    )

    # Load ResNet18 architecture
    model = create_resnet18(
        num_classes=10,
        pretrained=False,
        freeze_backbone=True
    )

    # Load trained checkpoint
    model.load_state_dict(
        torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model = model.to(DEVICE)
    model.eval()

    all_predictions = []
    all_labels = []

    correct = 0
    total = 0

    # Test evaluation
    with torch.inference_mode():

        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    test_accuracy = 100 * correct / total

    print("\n========== RESNET18 TEST RESULTS ==========")
    print(f"Test Images: {total}")
    print(f"Correct Predictions: {correct}")
    print(f"Test Accuracy: {test_accuracy:.2f}%")

    class_names = dataset.classes

    print("\nClassification Report:")

    print(
        classification_report(
            all_labels,
            all_predictions,
            target_names=class_names,
            digits=4
        )
    )

    print("\nConfusion Matrix:")

    print(
        confusion_matrix(
            all_labels,
            all_predictions
        )
    )


if __name__ == "__main__":
    evaluate()

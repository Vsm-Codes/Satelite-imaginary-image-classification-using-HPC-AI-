
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from src.model import SatelliteCNN
from src.split_dataset import create_dataset_splits
from src.dataloader import create_dataloaders


# 1. Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# 2. Load dataset splits
dataset, train_idx, val_idx, test_idx = create_dataset_splits()

# 3. Create DataLoaders
train_loader, val_loader, test_loader = create_dataloaders(
    train_idx,
    val_idx,
    test_idx
)

# 4. Initialize model
model = SatelliteCNN(num_classes=10).to(device)

# 5. Load best trained model
model.load_state_dict(
    torch.load("outputs/best_cnn.pth", map_location=device)
)

model.eval()

# 6. Test evaluation
all_labels = []
all_predictions = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        all_labels.extend(labels.tolist())
        all_predictions.extend(predicted.cpu().tolist())


# 7. Calculate accuracy
test_accuracy = accuracy_score(
    all_labels,
    all_predictions
)

print("\nTest Accuracy:", round(test_accuracy * 100, 2), "%")


# 8. Classification report
print("\nClassification Report:")

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=dataset.classes,
        digits=4
    )
)


# 9. Confusion matrix
print("\nConfusion Matrix:")

print(
    confusion_matrix(
        all_labels,
        all_predictions
    )
)

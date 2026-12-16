
import os
import torch
import torch.nn as nn
import torch.optim as optim

from src.model import SatelliteCNN
from src.split_dataset import create_dataset_splits
from src.dataloader import create_dataloaders


# 1. Select CPU or GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Selected device:", device)


# 2. Create dataset splits
dataset, train_idx, val_idx, test_idx = create_dataset_splits()


# 3. Create DataLoaders
train_loader, val_loader, test_loader = create_dataloaders(
    train_idx,
    val_idx,
    test_idx
)


# 4. Initialize CNN model
model = SatelliteCNN(num_classes=10).to(device)


# 5. Define loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


# 6. Training configuration
EPOCHS = 5
best_val_accuracy = 0.0

os.makedirs("outputs", exist_ok=True)


# 7. Training loop
for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Forward propagation
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()

        # Update model weights
        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs.data, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_loss = running_loss / len(train_loader)
    train_accuracy = 100 * correct / total


    # 8. Validation loop
    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)

            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    val_loss = val_loss / len(val_loader)
    val_accuracy = 100 * val_correct / val_total


    # 9. Display epoch results
    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
    print(f"Training Loss: {train_loss:.4f}")
    print(f"Training Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")


    # 10. Save best model
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            "outputs/best_cnn.pth"
        )

        print("Best model saved!")


print("\nTraining completed!")
print(f"Best Validation Accuracy: {best_val_accuracy:.2f}%")

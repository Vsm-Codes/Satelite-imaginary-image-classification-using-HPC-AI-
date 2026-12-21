
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim

from src.resnet50 import create_resnet50
from src.split_dataset import create_dataset_splits
from src.resnet50_dataloader import create_resnet50_dataloaders


# Configuration
EPOCHS = 5
LEARNING_RATE = 0.001
DEVICE = torch.device("cpu")


def train():

    # Load dataset splits
    _, train_idx, val_idx, test_idx = create_dataset_splits()

    train_loader, val_loader, test_loader = create_resnet50_dataloaders(
        train_idx, val_idx, test_idx
    )

    # Load ResNet50
    model = create_resnet50(
        num_classes=10,
        pretrained=True,
        freeze_backbone=True
    )

    model = model.to(DEVICE)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.fc.parameters(),
        lr=LEARNING_RATE
    )

    best_val_accuracy = 0.0

    os.makedirs("outputs", exist_ok=True)

    # Training loop
    for epoch in range(EPOCHS):

        start_time = time.time()

        model.train()
        model.eval()
        model.fc.train()

        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)

            predictions = torch.argmax(outputs, dim=1)

            train_correct += (predictions == labels).sum().item()
            train_total += labels.size(0)

        train_loss /= train_total
        train_accuracy = 100 * train_correct / train_total

        # Validation
        model.eval()

        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)

                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)

                predictions = torch.argmax(outputs, dim=1)

                val_correct += (predictions == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= val_total
        val_accuracy = 100 * val_correct / val_total

        epoch_time = time.time() - start_time

        print(f"\nEpoch [{epoch+1}/{EPOCHS}]")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Train Accuracy: {train_accuracy:.2f}%")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_accuracy:.2f}%")
        print(f"Epoch Time: {epoch_time:.2f} seconds")

        # Save best model
        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            torch.save(
                model.state_dict(),
                "outputs/best_resnet50.pth"
            )

            print("Best ResNet50 model saved!")

    print("\nTraining completed!")
    print(f"Best Validation Accuracy: {best_val_accuracy:.2f}%")


if __name__ == "__main__":
    train()

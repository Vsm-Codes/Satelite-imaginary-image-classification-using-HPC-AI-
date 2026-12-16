
import torch
import torch.nn as nn
import torch.optim as optim

from src.model import SatelliteCNN
from src.split_dataset import train_idx, val_idx, test_idx
from src.dataloader import create_dataloaders


# 1. Device selection
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Selected device:", device)


# 2. Create DataLoaders
train_loader, val_loader, test_loader = create_dataloaders(
    train_idx,
    val_idx,
    test_idx
)


# 3. Initialize model
model = SatelliteCNN(num_classes=10).to(device)


# 4. Loss function
criterion = nn.CrossEntropyLoss()


# 5. Optimizer
optimizer = optim.Adam(model.parameters(), lr=0.001)


print("Model initialized successfully!")
print("Loss function:", criterion)
print("Optimizer:", optimizer)

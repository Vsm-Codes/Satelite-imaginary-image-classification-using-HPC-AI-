
from torch.utils.data import DataLoader

from src.resnet18_dataset import ResNet18SatelliteDataset


DATA_DIR = "./data/eurosat"
BATCH_SIZE = 8
NUM_WORKERS = 0


def create_resnet18_dataloaders(train_idx, val_idx, test_idx):

    train_dataset = ResNet18SatelliteDataset(
        DATA_DIR, train_idx, split="train"
    )

    val_dataset = ResNet18SatelliteDataset(
        DATA_DIR, val_idx, split="val"
    )

    test_dataset = ResNet18SatelliteDataset(
        DATA_DIR, test_idx, split="test"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    return train_loader, val_loader, test_loader

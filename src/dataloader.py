
from torch.utils.data import DataLoader

from src.dataset import SatelliteDataset


DATA_DIR = "./data/eurosat"
BATCH_SIZE = 32


def create_dataloaders(train_idx, val_idx, test_idx):

    # Create datasets
    train_dataset = SatelliteDataset(
        root=DATA_DIR,
        indices=train_idx,
        split="train"
    )

    val_dataset = SatelliteDataset(
        root=DATA_DIR,
        indices=val_idx,
        split="val"
    )

    test_dataset = SatelliteDataset(
        root=DATA_DIR,
        indices=test_idx,
        split="test"
    )

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader, test_loader

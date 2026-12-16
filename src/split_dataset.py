
from torchvision.datasets import EuroSAT
from sklearn.model_selection import train_test_split
from collections import Counter


def create_dataset_splits():

    # 1. Load EuroSAT dataset
    dataset = EuroSAT(
        root="./data/eurosat",
        download=False
    )

    # 2. Get image indices and labels
    indices = list(range(len(dataset)))
    targets = dataset.targets

    # 3. Split 70% training and 30% temporary
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.30,
        random_state=42,
        stratify=targets
    )

    # 4. Split temporary data into 15% validation and 15% testing
    temp_targets = [targets[i] for i in temp_idx]

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=42,
        stratify=temp_targets
    )

    # 5. Display split information
    print("Dataset splitting completed!")

    print("\nTotal images:", len(dataset))
    print("Training images:", len(train_idx))
    print("Validation images:", len(val_idx))
    print("Testing images:", len(test_idx))

    # 6. Display training class distribution
    print("\nTraining class distribution:")

    train_counts = Counter(targets[i] for i in train_idx)

    for class_id, count in sorted(train_counts.items()):
        print(dataset.classes[class_id], ":", count)

    # 7. Verify split sizes
    print(
        "\nTotal after splitting:",
        len(train_idx) + len(val_idx) + len(test_idx)
    )

    # 8. Check data leakage
    train_set = set(train_idx)
    val_set = set(val_idx)
    test_set = set(test_idx)

    print("\nChecking data leakage...")

    print("Train-Validation overlap:", len(train_set & val_set))
    print("Train-Test overlap:", len(train_set & test_set))
    print("Validation-Test overlap:", len(val_set & test_set))

    print("Unique images:", len(train_set | val_set | test_set))

    if (
        len(train_set & val_set) == 0
        and len(train_set & test_set) == 0
        and len(val_set & test_set) == 0
        and len(train_set | val_set | test_set) == len(dataset)
    ):
        print("\nSUCCESS: No data leakage detected!")
    else:
        raise ValueError("ERROR: Data leakage detected!")

    return dataset, train_idx, val_idx, test_idx


# Run verification only when this file is executed directly as a module
if __name__ == "__main__":

    from src.dataloader import create_dataloaders

    dataset, train_idx, val_idx, test_idx = create_dataset_splits()

    train_loader, val_loader, test_loader = create_dataloaders(
        train_idx,
        val_idx,
        test_idx
    )

    images, labels = next(iter(train_loader))

    print("\nDataLoader Verification:")
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Testing batches:", len(test_loader))

    print("\nFirst training batch:")
    print("Images shape:", images.shape)
    print("Labels shape:", labels.shape)
    print("Image data type:", images.dtype)
    print("First 10 labels:", labels[:10].tolist())

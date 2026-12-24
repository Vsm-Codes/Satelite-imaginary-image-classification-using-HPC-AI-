import io
from contextlib import redirect_stdout

import torch
from torch.utils.data import DataLoader
from mpi4py import MPI

from src.resnet50 import create_resnet50
from src.resnet50_dataset import ResNet50SatelliteDataset
from src.split_dataset import create_dataset_splits


# Configuration
CHECKPOINT_PATH = "outputs/best_resnet50.pth"
DATA_DIR = "./data/eurosat"
BATCH_SIZE = 8

# MPI setup
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# Avoid CPU thread oversubscription:
# each MPI process uses one PyTorch CPU thread.
torch.set_num_threads(1)


def main():
    # Recreate the same deterministic train/validation/test split.
    # Suppress repeated split information from non-root ranks.
    if rank == 0:
        dataset, train_idx, val_idx, test_idx = create_dataset_splits()
    else:
        with redirect_stdout(io.StringIO()):
            dataset, train_idx, val_idx, test_idx = create_dataset_splits()

    # Strided partition: each rank receives different test indices.
    local_indices = test_idx[rank::size]

    print(
        f"Rank {rank}/{size}: assigned {len(local_indices)} test images",
        flush=True
    )

    # Each process creates its own test dataset and DataLoader.
    test_dataset = ResNet50SatelliteDataset(
        root=DATA_DIR,
        indices=local_indices,
        split="test"
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Load the same trained ResNet50 checkpoint on every rank.
    model = create_resnet50(
        num_classes=10,
        pretrained=False,
        freeze_backbone=True
    )

    state_dict = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    local_correct = 0
    local_total = 0

    # Start inference timing after model and data setup.
    comm.Barrier()
    start_time = MPI.Wtime()

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1)

            local_correct += (predictions == labels).sum().item()
            local_total += labels.size(0)

    local_elapsed = MPI.Wtime() - start_time

    print(
        f"Rank {rank}: processed {local_total} images "
        f"in {local_elapsed:.2f} seconds",
        flush=True
    )

    # Combine results from all MPI processes.
    total_correct = comm.reduce(
        local_correct, op=MPI.SUM, root=0
    )
    total_images = comm.reduce(
        local_total, op=MPI.SUM, root=0
    )
    max_inference_time = comm.reduce(
        local_elapsed, op=MPI.MAX, root=0
    )

    if rank == 0:
        accuracy = 100.0 * total_correct / total_images

        print("\n========== MPI RESNET50 RESULTS ==========")
        print(f"MPI processes:       {size}")
        print(f"Total test images:   {total_images}")
        print(f"Correct predictions: {total_correct}")
        print(f"Test accuracy:       {accuracy:.2f}%")
        print(f"Inference time:      {max_inference_time:.2f} seconds")
        print("==========================================")

        if total_images != len(test_idx):
            print("WARNING: Test image count does not match expected count!")


if __name__ == "__main__":
    main()

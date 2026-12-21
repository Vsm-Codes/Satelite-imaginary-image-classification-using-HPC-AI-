
from torch.utils.data import Dataset
from torchvision.datasets import EuroSAT

from src.resnet50_preprocessing import (
    resnet50_train_transform,
    resnet50_eval_transform
)


class ResNet50SatelliteDataset(Dataset):

    def __init__(self, root, indices, split="train"):

        self.dataset = EuroSAT(
            root=root,
            download=False
        )

        self.indices = indices

        if split == "train":
            self.transform = resnet50_train_transform
        else:
            self.transform = resnet50_eval_transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):

        actual_index = self.indices[index]

        image, label = self.dataset[actual_index]

        image = self.transform(image)

        return image, label

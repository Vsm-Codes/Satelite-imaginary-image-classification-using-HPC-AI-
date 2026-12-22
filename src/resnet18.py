
import torch.nn as nn
from torchvision import models


def create_resnet18(
    num_classes=10,
    pretrained=True,
    freeze_backbone=True
):

    # Load pretrained ResNet18 weights
    if pretrained:
        weights = models.ResNet18_Weights.DEFAULT
    else:
        weights = None

    model = models.resnet18(weights=weights)

    # Freeze backbone parameters
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Replace final classification layer
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model

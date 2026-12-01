"""Shared model factory used by training, CLI inference, and the web app."""

from __future__ import annotations

from torch import nn
from torchvision import models


def build_model(backbone: str, class_count: int, pretrained: bool = True) -> nn.Module:
    """Create a torchvision classifier with a configurable binary head."""

    if backbone == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, class_count)
    elif backbone == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, class_count)
    elif backbone == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, class_count)
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")
    return model


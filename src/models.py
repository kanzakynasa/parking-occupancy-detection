"""Model definitions for Parking Occupancy Detection (Custom CNN & MobileNetV2)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

CLASS_NAMES = ["empty", "occupied"]


class CustomCNN(nn.Module):
    """Baseline 3-block Convolutional Neural Network for 64x64 parking slot patches.

    Architecture matches the report specification:
    - Block 1: Conv2d(3->32, 3x3, pad=1) + BatchNorm2d + ReLU + MaxPool2d(2) -> 32x32
    - Block 2: Conv2d(32->64, 3x3, pad=1) + BatchNorm2d + ReLU + MaxPool2d(2) -> 16x16
    - Block 3: Conv2d(64->128, 3x3, pad=1) + BatchNorm2d + ReLU + MaxPool2d(2) -> 8x8
    - Classifier: Flatten -> Linear(8192->128) + ReLU + Dropout(0.4) -> Linear(128->2)
    """

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 64x64 -> 32x32
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 2: 32x32 -> 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 3: 16x16 -> 8x8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


def build_mobilenet_v2(pretrained: bool = True, num_classes: int = 2) -> nn.Module:
    """Build MobileNetV2 with optional ImageNet weights and 2-class head."""
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model


def load_trained_model(model_type: str, weights_path: str, device: torch.device) -> nn.Module:
    """Instantiate architecture and load saved PyTorch state_dict."""
    key = model_type.lower().strip()
    if key in ("custom_cnn", "cnn", "custom cnn"):
        model = CustomCNN(num_classes=2)
    elif key in ("mobilenetv2", "mobilenet", "mobilenet_v2"):
        model = build_mobilenet_v2(pretrained=False, num_classes=2)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

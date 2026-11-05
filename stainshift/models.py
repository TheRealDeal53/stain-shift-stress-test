"""Model definitions used in the study."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class SmallCNN(nn.Module):
    """Three conv blocks (32/64/128 channels), global average pooling, dropout, linear."""

    def __init__(self, num_classes: int = 9, dropout: float = 0.3):
        super().__init__()
        layers, c_in = [], 3
        for c_out in (32, 64, 128):
            layers += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                       nn.BatchNorm2d(c_out), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(128, num_classes)

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.features[-4]  # last conv (16 x 16 at 64 px input)

    def forward(self, x):
        x = F.adaptive_avg_pool2d(self.features(x), 1).flatten(1)
        return self.fc(self.dropout(x))


def resnet18_64(num_classes: int = 9, pretrained: bool = True) -> nn.Module:
    """ImageNet ResNet-18 adapted to 64 x 64 input.

    The stem's max-pool is removed, so the last block sees a 4 x 4 grid instead
    of 2 x 2. That keeps Grad-CAM heatmaps readable at this resolution.
    """
    from torchvision.models import resnet18

    m = resnet18(weights="DEFAULT" if pretrained else None)
    m.maxpool = nn.Identity()
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    m.gradcam_layer = m.layer4[-1]
    return m


PHIKON_ID = "owkin/phikon"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PhikonEncoder(nn.Module):
    """Frozen Phikon ViT-B/16 (Filiot et al. 2023), a pathology foundation model.

    Takes RGB in [0, 1] at any size; resizes to 224 and applies ImageNet
    normalisation internally. Returns the 768-d CLS embedding.
    """

    def __init__(self, model_id: str = PHIKON_ID):
        super().__init__()
        from transformers import ViTModel

        self.vit = ViTModel.from_pretrained(model_id, add_pooling_layer=False)
        self.vit.requires_grad_(False).eval()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def train(self, mode: bool = True):
        return super().train(False)  # always frozen

    @torch.no_grad()
    def forward(self, x):
        x = F.interpolate(x.float(), size=224, mode="bicubic", align_corners=False).clamp(0, 1)
        x = (x - self.mean) / self.std
        dtype = next(self.vit.parameters()).dtype  # supports .half() for speed
        return self.vit(pixel_values=x.to(dtype)).last_hidden_state[:, 0].float()


class ProbeHead(nn.Module):
    """Feature standardisation + linear classifier (the trainable part of a linear probe)."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor, num_classes: int = 9):
        super().__init__()
        self.register_buffer("mean", mean.float().clone())
        self.register_buffer("std", std.float().clamp_min(1e-6).clone())
        self.fc = nn.Linear(len(mean), num_classes)

    def forward(self, f):
        return self.fc((f - self.mean) / self.std)


class FoundationProbe(nn.Module):
    """Frozen encoder + probe head. Input: RGB in [0, 1], not normalised."""

    def __init__(self, encoder: nn.Module, head: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, x):
        return self.head(self.encoder(x))


def build_model(arch: str, num_classes: int = 9) -> nn.Module:
    if arch == "smallcnn":
        return SmallCNN(num_classes)
    if arch == "resnet18":
        return resnet18_64(num_classes)
    raise ValueError(f"unknown arch {arch!r}")

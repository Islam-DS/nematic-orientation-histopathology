"""STAGE 31 models (docs_v2/stage31_reviewer_protocol.md B2): ImageNet-pretrained ResNet-18 with a Q head."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class ResNetQ(nn.Module):
    def __init__(self, n_classes=2, pretrained=True):
        super().__init__()
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=w)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.layer1, self.layer2, self.layer3 = r.layer1, r.layer2, r.layer3
        self.q_head = nn.Conv2d(256, 2, 1)
        self.classifier = nn.Linear(256, n_classes)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x, return_dense_q=True):
        H, W = x.shape[-2:]
        f = self.layer3(self.layer2(self.layer1(self.stem((x - self.mean) / self.std))))
        logits = self.classifier(f.mean(dim=(2, 3)))
        q = F.interpolate(self.q_head(f), size=(H // 2, W // 2), mode="bilinear", align_corners=False)
        return (logits, q) if return_dense_q else logits

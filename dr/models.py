"""Backbones, output heads and fine-tuning stages."""
import copy

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models as tv

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
# builder, ImageNet weights, name of the classifier, the top two of four stages (fine-tuned)
BACKBONES = {
    "resnet18": (tv.resnet18, tv.ResNet18_Weights.IMAGENET1K_V1, "fc", ("layer3", "layer4")),
    "convnext_tiny": (tv.convnext_tiny, tv.ConvNeXt_Tiny_Weights.IMAGENET1K_V1, "classifier",
                      ("features.4", "features.5", "features.6", "features.7")),
    "swin_tiny": (tv.swin_t, tv.Swin_T_Weights.IMAGENET1K_V1, "head",
                  ("features.4", "features.5", "features.6", "features.7", "norm")),
}


class Detector(nn.Module):
    """Takes 256 px photos in [0, 1]. Returns logits (N, 1) for disease, or (N, 2) for disease and damage."""

    def __init__(self, backbone="resnet18", quality_head=False, pretrained=True):
        super().__init__()
        build, weights, self.head, self.top = BACKBONES[backbone]
        self.net = build(weights=weights if pretrained else None)
        outputs = 2 if quality_head else 1
        if backbone == "convnext_tiny":
            self.net.classifier[2] = nn.Linear(self.net.classifier[2].in_features, outputs)
        else:
            setattr(self.net, self.head, nn.Linear(getattr(self.net, self.head).in_features, outputs))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        x = F.interpolate(x, 224, mode="bilinear", align_corners=False)
        return self.net((x - self.mean) / self.std)

    def set_stage(self, stage):
        """'head': only the new output layer learns. 'finetune': the top two stages learn as well."""
        prefixes = (self.head,) + (self.top if stage == "finetune" else ())
        for name, p in self.net.named_parameters():
            p.requires_grad = name.startswith(tuple(f"{q}." for q in prefixes))

    def train_mode(self):
        """train(), but frozen parts stay in eval mode, so their BatchNorm statistics do not drift
        and they apply no stochastic depth."""
        self.train()
        for m in self.net.modules():
            params = list(m.parameters())
            if params and not any(p.requires_grad for p in params):
                m.eval()

    def param_groups(self, head_lr, encoder_lr):
        head, encoder = [], []
        for name, p in self.net.named_parameters():
            if p.requires_grad:
                (head if name.startswith(f"{self.head}.") else encoder).append(p)
        return [{"params": head, "lr": head_lr}] + ([{"params": encoder, "lr": encoder_lr}] if encoder else [])


@torch.no_grad()
def adapt_batchnorm(model, batches):
    """Copy of model whose BatchNorm statistics are re-estimated on new photos. Uses no labels and no training."""
    model = copy.deepcopy(model).eval()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None  # plain average over all batches
            m.train()
    for x in batches:
        model(x)
    return model.eval()


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")

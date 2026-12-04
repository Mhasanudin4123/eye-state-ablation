"""Model zoo. 'notebook_cnn' is a PyTorch re-implementation of Model 1 in the Kaggle notebook;
everything else comes from timm."""
import timm
import torch
import torch.nn as nn


class NotebookCNN(nn.Module):
    """Conv32-Conv64-MaxPool-Conv64-AvgPool3-Drop.5-FC90-Drop.5-FC64-Drop.25-FC32-out
    (Kaggle notebook, Model 1). Output = 2 logits instead of 1 sigmoid (equivalent)."""

    def __init__(self, num_classes=2, in_chans=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_chans, 32, 3), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3), nn.ReLU(inplace=True),
            nn.AvgPool2d(3),
            nn.Dropout(0.5),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.LazyLinear(90), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(90, 64), nn.ReLU(inplace=True), nn.Dropout(0.25),
            nn.Linear(64, 32), nn.ReLU(inplace=True),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


VIT_PREFIXES = ("deit", "vit")


def build_model(name, img_size, pretrained=True, freeze_backbone=False, num_classes=2):
    if name == "notebook_cnn":
        model = NotebookCNN(num_classes)
    else:
        kw = {}
        if name.startswith(VIT_PREFIXES):
            if img_size % 16:
                raise ValueError(f"{name} needs img_size divisible by 16, got {img_size}")
            kw["img_size"] = img_size
        model = timm.create_model(name, pretrained=pretrained, num_classes=num_classes, **kw)
        if freeze_backbone:  # mimics the notebook's InceptionV3 (frozen ImageNet backbone)
            for p in model.parameters():
                p.requires_grad = False
            for p in model.get_classifier().parameters():
                p.requires_grad = True
    model.eval()
    with torch.no_grad():  # materialise lazy layers
        model(torch.zeros(1, 3, img_size, img_size))
    return model


def count_params(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)

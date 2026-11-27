"""Shared data pipeline and model definitions for the classical and hybrid models."""
import math
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import Dataset
from torchvision import models, transforms

from quantum import make_quantum_layer

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLASS_NAMES = ["Malignant", "Benign"]  # label 0, label 1

TRAIN_TRFM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.RandomAffine(degrees=15, scale=(0.8, 1.2), shear=17),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)
EVAL_TRFM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class MammoDataset(Dataset):
    def __init__(self, df: pd.DataFrame, train: bool):
        self.paths = df["path"].tolist()
        self.labels = df["pathology"].astype(int).tolist()
        self.trfm = TRAIN_TRFM if train else EVAL_TRFM

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.trfm(img), self.labels[idx]


def patient_split(df: pd.DataFrame, val_frac: float = 0.2, seed: int = 42):
    """Stratified train/val split grouped by patient_id (no patient in both)."""
    k = round(1 / val_frac)
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    tr_idx, va_idx = next(sgkf.split(df, df["pathology"], groups=df["patient_id"]))
    tr, va = df.iloc[tr_idx].reset_index(drop=True), df.iloc[va_idx].reset_index(drop=True)
    assert not set(tr.patient_id) & set(va.patient_id)
    return tr, va


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
class ClassicalResNet(nn.Module):
    """ResNet152, fine-tuned from `unfreeze_from` onward, dropout + linear head."""

    def __init__(self, unfreeze_from: str = "layer3", pretrained: bool = True):
        super().__init__()
        resnet = models.resnet152(weights="DEFAULT" if pretrained else None)
        unfreeze = False
        for name, child in resnet.named_children():
            if name == unfreeze_from:
                unfreeze = True
            for p in child.parameters():
                p.requires_grad = unfreeze
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
        self.dropout = nn.Dropout(p=0.5)
        self.classifier = nn.Linear(2048, 2)

    def forward(self, x):
        x = torch.flatten(self.feature_extractor(x), 1)
        return self.classifier(self.dropout(x))

    def trainable_backbone_params(self):
        return [p for p in self.feature_extractor.parameters() if p.requires_grad]


class DressedHead(nn.Module):
    """2048 -> Linear -> tanh*pi/2 -> [8-qubit circuit | classical control] -> Linear -> 2.

    middle="torch"/"pennylane"/"lightning": the quantum circuit (see quantum.py).
    middle="classical": ablation control, Linear(8,8)+tanh (bounded in [-1,1]
    like <Z> expectation values) — isolates what the circuit itself contributes.
    """

    def __init__(self, middle: str = "torch", n_qubits: int = 8, q_depth: int = 6):
        super().__init__()
        self.pre_net = nn.Linear(2048, n_qubits)
        if middle == "classical":
            self.q_layer = nn.Sequential(nn.Linear(n_qubits, n_qubits), nn.Tanh())
        else:
            self.q_layer = make_quantum_layer(middle, n_qubits, q_depth)
        self.post_net = nn.Linear(n_qubits, 2)

    def forward(self, feats):
        x = torch.tanh(self.pre_net(feats.float())) * (math.pi / 2)
        x = self.q_layer(x).to(x.dtype)
        return self.post_net(x)


class HybridModel(nn.Module):
    """Frozen (fine-tuned) feature extractor + trainable dressed head."""

    def __init__(self, feature_extractor: nn.Module, middle: str = "torch", n_qubits=8, q_depth=6):
        super().__init__()
        self.feature_extractor = feature_extractor
        for p in self.feature_extractor.parameters():
            p.requires_grad = False
        self.head = DressedHead(middle, n_qubits, q_depth)

    def features(self, x):
        with torch.no_grad():
            return torch.flatten(self.feature_extractor(x), 1)

    def forward(self, x):
        feats = self.features(x)  # may run under autocast (bf16) — frozen, forward only
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self.head(feats.float())  # head + circuit always fp32

    def train(self, mode: bool = True):
        # Keep frozen BatchNorm on running stats.
        super().train(mode)
        self.feature_extractor.eval()
        return self

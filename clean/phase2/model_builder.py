import torch
from torch import nn

from .config import INPUT_SHAPE, NUM_CLASSES


class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class DualBranchModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_a = FeatureExtractor()
        self.feature_b = FeatureExtractor()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head_a = nn.Linear(32, NUM_CLASSES)
        self.head_b = nn.Linear(32, NUM_CLASSES)

    def forward(self, x1, x2):
        fa = self.pool(self.feature_a(x1)).flatten(1)
        fb = self.pool(self.feature_b(x2)).flatten(1)
        return self.head_a(fa), self.head_b(fb)


class CombinedSudokuModel(nn.Module):
    def __init__(self, feature_a=None, feature_b=None):
        super().__init__()
        self.feature_a = feature_a or FeatureExtractor()
        self.feature_b = feature_b or FeatureExtractor()
        self.concat = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, NUM_CLASSES),
        )

    def forward(self, x):
        fa = self.feature_a(x)
        fb = self.feature_b(x)
        x = torch.cat([fa, fb], dim=1)
        x = self.concat(x)
        return self.classifier(x)


def build_dual_branch_model():
    model = DualBranchModel()
    return model, model.feature_a, model.feature_b


def build_finetune_model(feature_a, feature_b):
    return CombinedSudokuModel(feature_a=feature_a, feature_b=feature_b)


def build_combined_model(feature_a, feature_b):
    return build_finetune_model(feature_a, feature_b)


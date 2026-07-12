import os

import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .augment_pipeline import augment_numpy
from .config import BATCH_SIZE, FT_DATASET_PATH, FT_RUN_DIR, SEED


class SingleBranchDataset(Dataset):
    def __init__(self, x, y, train=False):
        self.x = x
        self.y = y
        self.train = train

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        img = self.x[idx]
        if self.train:
            img = augment_numpy(img)
        img = torch.from_numpy(img).permute(2, 0, 1).float()
        label = torch.tensor(self.y[idx], dtype=torch.long)
        return img, label


def load_finetune_dataset(path=FT_DATASET_PATH):
    ft_data = np.load(path, allow_pickle=True)
    return (
        ft_data["X_train"],
        ft_data["y_train"],
        ft_data["X_val"],
        ft_data["y_val"],
        ft_data["X_test"],
        ft_data["y_test"],
    )


def build_ft_train_dataset(x, y):
    return DataLoader(
        SingleBranchDataset(x, y, train=True), batch_size=BATCH_SIZE, shuffle=True
    )


def build_ft_val_dataset(x, y):
    return DataLoader(
        SingleBranchDataset(x, y, train=False), batch_size=BATCH_SIZE, shuffle=False
    )


def build_finetune_model(feature_a, feature_b):
    from .model_builder import CombinedSudokuModel

    feature_a.requires_grad_(False)
    feature_b.requires_grad_(False)
    return CombinedSudokuModel(feature_a=feature_a, feature_b=feature_b)


def compute_class_weights(y):
    class_weights = compute_class_weight(
        class_weight="balanced", classes=np.unique(y), y=y
    )
    return {int(k): float(v) for k, v in zip(np.unique(y), class_weights)}


def compile_and_train(
    model, train_ds, val_ds, class_weight_dict, run_dir=FT_RUN_DIR, phase=1, device=None
):
    os.makedirs(run_dir, exist_ok=True)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    lr = 1e-3 if phase == 1 else 1e-5
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr
    )
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(
            [class_weight_dict[i] for i in sorted(class_weight_dict)],
            dtype=torch.float32,
            device=device,
        )
    )
    history = {"accuracy": [], "val_accuracy": [], "loss": [], "val_loss": []}
    best_val = -1.0
    epochs = 40

    for epoch in range(epochs):
        model.train()
        tl = ta = 0.0
        steps = 0
        for img, y in train_ds:
            img, y = img.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(img)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            tl += loss.item()
            ta += (out.argmax(1) == y).float().mean().item()
            steps += 1
        vl = va = 0.0
        vsteps = 0
        model.eval()
        with torch.no_grad():
            for img, y in val_ds:
                img, y = img.to(device), y.to(device)
                out = model(img)
                loss = criterion(out, y)
                vl += loss.item()
                va += (out.argmax(1) == y).float().mean().item()
                vsteps += 1
        tl /= max(steps, 1)
        ta /= max(steps, 1)
        vl /= max(vsteps, 1)
        va /= max(vsteps, 1)
        history["accuracy"].append(ta)
        history["val_accuracy"].append(va)
        history["loss"].append(tl)
        history["val_loss"].append(vl)
        if va >= best_val:
            best_val = va
            torch.save(
                model.state_dict(), os.path.join(run_dir, f"phase{phase}_best.pt")
            )
        print(
            f"phase {phase} epoch {epoch + 1}/{epochs} loss={tl:.4f} acc={ta:.4f} val_loss={vl:.4f} val_acc={va:.4f}"
        )

    class History:
        def __init__(self, history):
            self.history = history

    return History(history)

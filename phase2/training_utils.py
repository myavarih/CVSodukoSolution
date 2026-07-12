import os

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .augment_pipeline import augment_numpy
from .config import BATCH_SIZE, EPOCHS, SEED


class DualBranchDataset(Dataset):
    def __init__(self, x, y, train=False):
        self.x = x
        self.y = y
        self.train = train

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        img = self.x[idx]
        if self.train:
            aug = augment_numpy(img)
        else:
            aug = img
        img = torch.from_numpy(img).permute(2, 0, 1).float()
        aug = torch.from_numpy(aug).permute(2, 0, 1).float()
        label = torch.tensor(self.y[idx], dtype=torch.long)
        return img, aug, label


def build_train_dataset(x, y):
    return DataLoader(
        DualBranchDataset(x, y, train=True), batch_size=BATCH_SIZE, shuffle=True
    )


def build_val_dataset(x, y):
    return DataLoader(
        DualBranchDataset(x, y, train=False), batch_size=BATCH_SIZE, shuffle=False
    )


def _accuracy(logits, target):
    return (logits.argmax(dim=1) == target).float().mean().item()


def train_dual_branch_model(
    model, train_ds, val_ds, run_dir, checkpoint_dir, device=None
):
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(run_dir, exist_ok=True)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    history = {"accuracy": [], "val_accuracy": [], "loss": [], "val_loss": []}
    best_val = -1.0

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        total_acc = 0.0
        steps = 0
        for img, aug, y in train_ds:
            img, aug, y = img.to(device), aug.to(device), y.to(device)
            optimizer.zero_grad()
            out1, out2 = model(img, aug)
            loss = criterion(out1, y) + criterion(out2, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_acc += (_accuracy(out1, y) + _accuracy(out2, y)) / 2
            steps += 1
        train_loss = total_loss / max(steps, 1)
        train_acc = total_acc / max(steps, 1)

        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        vsteps = 0
        with torch.no_grad():
            for img, aug, y in val_ds:
                img, aug, y = img.to(device), aug.to(device), y.to(device)
                out1, out2 = model(img, aug)
                loss = criterion(out1, y) + criterion(out2, y)
                val_loss += loss.item()
                val_acc += (_accuracy(out1, y) + _accuracy(out2, y)) / 2
                vsteps += 1
        val_loss /= max(vsteps, 1)
        val_acc /= max(vsteps, 1)

        history["accuracy"].append(train_acc)
        history["val_accuracy"].append(val_acc)
        history["loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        torch.save(
            model.state_dict(),
            os.path.join(checkpoint_dir, f"epoch_{epoch + 1:03d}.pt"),
        )
        if val_acc >= best_val:
            best_val = val_acc
            torch.save(model.state_dict(), os.path.join(run_dir, "best_model.pt"))
        print(
            f"epoch {epoch + 1}/{EPOCHS} loss={train_loss:.4f} acc={train_acc:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

    class History:
        def __init__(self, history):
            self.history = history

    return History(history)

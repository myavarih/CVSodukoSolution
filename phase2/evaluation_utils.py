from collections import Counter
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix

from .config import NUM_CLASSES

PLOT_DIR = None


def set_plot_dir(plot_dir):
    global PLOT_DIR
    PLOT_DIR = plot_dir


def _savefig(name):
    if PLOT_DIR is None:
        return
    os.makedirs(PLOT_DIR, exist_ok=True)
    plt.savefig(os.path.join(PLOT_DIR, name), dpi=160, bbox_inches="tight")


def plot_history(history, title):
    hist = history.history
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(hist["accuracy"], label="train")
    plt.plot(hist["val_accuracy"], label="val")
    plt.title(f"{title} - Accuracy")
    plt.legend()
    plt.grid()
    plt.subplot(1, 2, 2)
    plt.plot(hist["loss"], label="train")
    plt.plot(hist["val_loss"], label="val")
    plt.title(f"{title} - Loss")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    _savefig(
        f"{title.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('/', '_')}_history.png"
    )


def evaluate_dual_branch_model(model, test_ds, y_test, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    probs1, probs2 = [], []
    with torch.no_grad():
        for img, aug, _ in test_ds:
            img, aug = img.to(device), aug.to(device)
            out1, out2 = model(img, aug)
            probs1.append(out1.softmax(dim=1).cpu().numpy())
            probs2.append(out2.softmax(dim=1).cpu().numpy())
    prob1, prob2 = np.concatenate(probs1), np.concatenate(probs2)
    pred1 = np.argmax(prob1, axis=1)
    pred2 = np.argmax(prob2, axis=1)
    pred_ens = np.argmax((prob1 + prob2) / 2, axis=1)

    for label, preds in [
        ("Model 1 Head", pred1),
        ("Model 2 Head", pred2),
        ("Ensemble (avg)", pred_ens),
    ]:
        print(f"\n{'=' * 50}")
        print(f"  {label}")
        print("=" * 50)
        print(classification_report(y_test, preds))

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    for ax, preds, title in zip(
        axes,
        [pred1, pred2, pred_ens],
        ["Model 1 Head", "Model 2 Head", "Ensemble (avg)"],
    ):
        cm = confusion_matrix(y_test, preds)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=range(NUM_CLASSES),
            yticklabels=range(NUM_CLASSES),
            ax=ax,
        )
        ax.set_title(f"CM - {title}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    plt.suptitle("Confusion Matrices - Test Set", fontsize=14, y=1.02)
    plt.tight_layout()
    _savefig("stage1_confusion_matrices.png")
    return pred1, pred2, pred_ens


def evaluate_finetuned_model(model, ft_test_ds, y_ft_test, x_ft_test, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    probs = []
    with torch.no_grad():
        for img, _ in ft_test_ds:
            img = img.to(device)
            out = model(img)
            probs.append(out.softmax(dim=1).cpu().numpy())
    y_pred = np.argmax(np.concatenate(probs), axis=1)
    print("\nClassification Report:")
    print(classification_report(y_ft_test, y_pred))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    cm = confusion_matrix(y_ft_test, y_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=range(NUM_CLASSES),
        yticklabels=range(NUM_CLASSES),
        ax=axes[0],
    )
    axes[0].set_title("Confusion Matrix - Real Sudoku Cells Test Set")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")

    report = classification_report(y_ft_test, y_pred, output_dict=True)
    classes = [str(i) for i in range(NUM_CLASSES) if str(i) in report]
    f1_scores = [report[c]["f1-score"] for c in classes]
    axes[1].bar(classes, f1_scores, color="steelblue")
    axes[1].axhline(
        report["macro avg"]["f1-score"],
        color="red",
        linestyle="--",
        label=f"macro avg: {report['macro avg']['f1-score']:.3f}",
    )
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Per-class F1 Score")
    axes[1].set_xlabel("Class")
    axes[1].set_ylabel("F1")
    axes[1].legend()
    axes[1].grid(axis="y")
    plt.tight_layout()
    _savefig("stage2_confusion_matrix_and_f1.png")

    return y_pred


def show_wrong_predictions(x_ft_test, y_ft_test, y_pred):
    wrong_idx = np.where(y_pred != y_ft_test)[0]
    print(
        f"Wrong predictions: {len(wrong_idx)} / {len(y_ft_test)} ({100 * len(wrong_idx) / len(y_ft_test):.1f}%)"
    )
    show_idx = wrong_idx[:60]
    n = len(show_idx)
    cols = 10
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.8, rows * 2.2))
    axes = axes.flatten()
    for i, idx in enumerate(show_idx):
        ax = axes[i]
        ax.imshow(x_ft_test[idx].squeeze(), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"T:{y_ft_test[idx]} P:{y_pred[idx]}", fontsize=8, color="red")
        ax.axis("off")
    for ax in axes[n:]:
        ax.axis("off")
    plt.suptitle(
        f"Wrong Predictions ({len(wrong_idx)} total) - True:T Predicted:P",
        fontsize=12,
        y=1.01,
    )
    plt.tight_layout()
    _savefig("stage2_wrong_predictions.png")
    print("\nError breakdown (true class → predicted class):")
    error_pairs = Counter(zip(y_ft_test[wrong_idx], y_pred[wrong_idx]))
    for (true, pred), count in sorted(error_pairs.items(), key=lambda x: -x[1]):
        print(f"  {true} → {pred} : {count}x")

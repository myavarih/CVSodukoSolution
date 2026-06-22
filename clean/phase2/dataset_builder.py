# data/dataset_builder.py
# Combines MNIST + Chars74K, generates empty cells, splits and saves the dataset.

import os
import numpy as np
from sklearn.model_selection import train_test_split

from .config import DATASET_PATH, SEED, PLOTS_ROOT
from .mnist_loader import load_mnist
from .chars74k_loader import load_chars74k
from .image_ops import enhance_digit, generate_empty_cell

NUM_EMPTY = 14_000


def build_dataset(save_path: str = DATASET_PATH):
    """
    Builds the full digit + empty-cell dataset and saves it as a .npz file.

    Split: 70% train / 15% val / 15% test  (stratified, seed=SEED)

    Saved arrays (all float32 images with channel dim, uint8 labels):
        X_train, y_train
        X_val,   y_val
        X_test,  y_test
    """

    # ── 1. Load source datasets ───────────────────────────────────────────────
    mnist_images, mnist_labels     = load_mnist()
    chars_images, chars_labels     = load_chars74k()

    # ── 2. Combine digit sources ──────────────────────────────────────────────
    digit_images = np.concatenate([mnist_images, chars_images], axis=0)
    digit_labels = np.concatenate([mnist_labels, chars_labels], axis=0)

    print(f"Combined digits: {len(digit_images):,} samples")

    # ── 3. Apply enhance_digit to every digit image ───────────────────────────
    print("Applying enhance_digit …")
    digit_images = np.array(
        [enhance_digit(img) for img in digit_images],
        dtype=np.float32
    )

    # ── 4. Generate empty cells (label = 0) ───────────────────────────────────
    print(f"Generating {NUM_EMPTY:,} empty cells …")
    empty_images = np.array(
        [generate_empty_cell() for _ in range(NUM_EMPTY)],
        dtype=np.float32
    ) / 255.0
    empty_labels = np.zeros(NUM_EMPTY, dtype=np.uint8)

    # ── 5. Final concatenation ────────────────────────────────────────────────
    X = np.concatenate([digit_images, empty_images], axis=0)
    y = np.concatenate([digit_labels, empty_labels],  axis=0)

    print(f"Full dataset: {X.shape}  labels: {y.shape}")
    unique, counts = np.unique(y, return_counts=True)
    for cls, cnt in zip(unique, counts):
        print(f"  class {cls}: {cnt:,}")

    # ── 6. Stratified 70 / 15 / 15 split ─────────────────────────────────────
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
    )

    # ── 7. Add channel dimension  (N, 28, 28) → (N, 28, 28, 1) ───────────────
    X_train = X_train[..., np.newaxis]
    X_val   = X_val[...,   np.newaxis]
    X_test  = X_test[...,  np.newaxis]

    print(f"train: {X_train.shape}  val: {X_val.shape}  test: {X_test.shape}")

    # ── 8. Save ───────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez_compressed(
        save_path,
        X_train=X_train, y_train=y_train,
        X_val=X_val,     y_val=y_val,
        X_test=X_test,   y_test=y_test,
    )
    print(f"Dataset saved to: {save_path}")

    return X_train, y_train, X_val, y_val, X_test, y_test


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    X_train, y_train, X_val, y_val, X_test, y_test = build_dataset()

    # Visualise a few samples per class
    classes = sorted(np.unique(y_train))
    samples_per_class = 5
    fig, axes = plt.subplots(len(classes), samples_per_class, figsize=(14, 16))
    fig.suptitle("Dataset samples (MNIST + Chars74K + empty cells)", fontsize=14)

    for row, cls in enumerate(classes):
        idx = np.where(y_train == cls)[0]
        chosen = np.random.choice(idx, size=samples_per_class, replace=False)
        for col, i in enumerate(chosen):
            ax = axes[row, col]
            ax.imshow(X_train[i].squeeze(), cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            if col == 0:
                ax.set_title(f"Class {cls}", fontsize=9, loc="left", pad=2)

    plt.tight_layout()
    os.makedirs(PLOTS_ROOT, exist_ok=True)
    plt.savefig(os.path.join(PLOTS_ROOT, "dataset_samples.png"), dpi=160, bbox_inches="tight")
    plt.show()

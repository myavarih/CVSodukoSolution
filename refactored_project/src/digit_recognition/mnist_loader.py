"""Load MNIST, remove digit 0, and normalize to [0, 1]."""

import numpy as np
from torchvision.datasets import MNIST


def load_mnist():
    """
    Returns:
        images : float32 ndarray, shape (N, 28, 28), values in [0, 1]
        labels : uint8  ndarray, shape (N,),         values in 1..9
    """
    train_ds = MNIST(root="~/.cache/torchvision", train=True, download=True)
    test_ds = MNIST(root="~/.cache/torchvision", train=False, download=True)

    x_train = train_ds.data.numpy()
    y_train = train_ds.targets.numpy()
    x_test = test_ds.data.numpy()
    y_test = test_ds.targets.numpy()

    # Combine train + test splits
    images = np.concatenate([x_train, x_test], axis=0)
    labels = np.concatenate([y_train, y_test], axis=0)

    # Remove digit 0 (not present on a sudoku board)
    mask = labels != 0
    images = images[mask]
    labels = labels[mask]

    # Normalise to [0, 1]
    images = images.astype(np.float32) / 255.0

    print(f"MNIST loaded: {len(images):,} samples, classes: {np.unique(labels)}")
    return images, labels


# ── Quick sanity-check plot (only when run directly) ─────────────────────────
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    imgs, lbls = load_mnist()

    fig, axes = plt.subplots(3, 5, figsize=(10, 6))
    for ax in axes.flatten():
        idx = np.random.randint(len(imgs))
        ax.imshow(imgs[idx], cmap="gray")
        ax.set_title(f"Label: {lbls[idx]}")
        ax.axis("off")
    plt.suptitle("MNIST Samples (Digits 1-9)")
    plt.tight_layout()
    plt.show()

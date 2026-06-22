# data/chars74k_loader.py
# Loads the Chars74K Sudoku dataset.
# Downloads it automatically via kagglehub if the local path doesn't exist.

import cv2
import os
import numpy as np

from .config import CHARS74K_PATH


def load_chars74k(path: str = CHARS74K_PATH):
    """
    Walks <path>/train/ and <path>/test/ for digit folders 1–9.
    Reads each image, resizes to 28×28, normalises to [0, 1].

    Returns:
        images : float32 ndarray, shape (N, 28, 28), values in [0, 1]
        labels : uint8  ndarray, shape (N,),         values in 1..9
    """
    if not os.path.exists(path):
        print(f"Chars74K not found at '{path}', downloading via kagglehub …")
        try:
            import kagglehub
            path = kagglehub.dataset_download("rasethi/chars74k-sudoku")
            print(f"Downloaded to: {path}")
        except ImportError:
            raise RuntimeError(
                "kagglehub is not installed. Run:  pip install kagglehub\n"
                "Or download the dataset manually and set CHARS74K_PATH in config.py."
            )

    images = []
    labels = []

    for split in ["train", "test"]:
        split_path = os.path.join(path, split)

        if not os.path.exists(split_path):
            print(f"  Warning: split folder not found: {split_path}")
            continue

        for digit in range(1, 10):          # exclude 0
            digit_path = os.path.join(split_path, str(digit))

            if not os.path.exists(digit_path):
                continue

            for filename in os.listdir(digit_path):
                filepath = os.path.join(digit_path, filename)
                img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)

                if img is None:
                    continue

                img = cv2.resize(img, (28, 28))
                img = img.astype(np.float32) / 255.0

                images.append(img)
                labels.append(digit)

    images = np.array(images, dtype=np.float32)
    labels = np.array(labels, dtype=np.uint8)

    print(f"Chars74K loaded: {len(images):,} samples, classes: {np.unique(labels)}")
    return images, labels


# ── Quick sanity-check plot (only when run directly) ─────────────────────────
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    imgs, lbls = load_chars74k()

    fig, axes = plt.subplots(3, 5, figsize=(10, 6))
    for ax in axes.flatten():
        idx = np.random.randint(len(imgs))
        ax.imshow(imgs[idx], cmap="gray")
        ax.set_title(str(lbls[idx]))
        ax.axis("off")
    plt.suptitle("Chars74K Sudoku Samples")
    plt.tight_layout()
    plt.show()

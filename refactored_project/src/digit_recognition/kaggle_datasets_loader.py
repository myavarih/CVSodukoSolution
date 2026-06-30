# clean/phase2/kaggle_datasets_loader.py
# Loads all 5 Kaggle datasets for Phase 2 / Stage 1 training.
# Replaces the original MNIST + Chars74K sources.

import cv2
import os
import numpy as np

KAGGLE_DATASETS = [
    "kshitijdhama/printed-digits-dataset",
    "dhruvmomoman/printed-digits",
    "preatcher/standard-fonts-digit-dataset-09",
    "shreyasubbu/synthetic-character-set",
    "karnikakapoor/digits",
]

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}


def _load_images_from_dir(root_path):
    """
    Recursively walk a directory tree, load images from digit-named subdirs.

    Returns:
        images: float32 ndarray (N, 28, 28), values in [0, 1]
        labels: uint8 ndarray (N,),         values in 1..9  (digit 0 excluded)
    """
    images = []
    labels = []

    for dirpath, _, filenames in os.walk(root_path):
        parent = os.path.basename(dirpath)
        if not parent.isdigit():
            continue
        label = int(parent)
        if label < 0 or label > 9:
            continue
        if label == 0:
            continue

        for fname in filenames:
            ext = os.path.splitext(fname)[1].lower()
            if ext not in IMAGE_EXTENSIONS:
                continue
            fpath = os.path.join(dirpath, fname)
            img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (28, 28))
            img = img.astype(np.float32) / 255.0
            images.append(img)
            labels.append(label)

    return np.array(images, dtype=np.float32), np.array(labels, dtype=np.uint8)


def load_all_kaggle_datasets():
    """
    Downloads and loads all 5 Kaggle datasets, combines into one array.

    Returns:
        images : float32 ndarray, shape (N, 28, 28), values in [0, 1]
        labels : uint8  ndarray, shape (N,),         values in 1..9
    """
    import kagglehub

    all_images = []
    all_labels = []

    for ds_name in KAGGLE_DATASETS:
        print(f"Loading Kaggle dataset: {ds_name} …")
        try:
            path = kagglehub.dataset_download(ds_name)
            print(f"  Downloaded to: {path}")
        except Exception as e:
            print(f"  WARNING: Failed to download '{ds_name}': {e}")
            continue

        images, labels = _load_images_from_dir(path)
        if len(images) == 0:
            print(f"  WARNING: No digit images found in '{ds_name}'")
            continue

        print(f"  Loaded {len(images):,} samples, classes: {np.unique(labels)}")
        all_images.append(images)
        all_labels.append(labels)

    if len(all_images) == 0:
        raise RuntimeError("No images loaded from any Kaggle dataset!")

    combined_images = np.concatenate(all_images, axis=0)
    combined_labels = np.concatenate(all_labels, axis=0)

    print(f"\nTotal from all Kaggle datasets: {len(combined_images):,} samples")
    unique, counts = np.unique(combined_labels, return_counts=True)
    for cls, cnt in zip(unique, counts):
        print(f"  class {cls}: {cnt:,}")

    return combined_images, combined_labels


# ── Quick sanity-check plot (only when run directly) ─────────────────────────
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    imgs, lbls = load_all_kaggle_datasets()

    fig, axes = plt.subplots(3, 5, figsize=(10, 6))
    for ax in axes.flatten():
        idx = np.random.randint(len(imgs))
        ax.imshow(imgs[idx], cmap="gray")
        ax.set_title(f"Label: {lbls[idx]}")
        ax.axis("off")
    plt.suptitle("Kaggle Dataset Samples (Digits 1-9)")
    plt.tight_layout()
    plt.show()

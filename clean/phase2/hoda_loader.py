# hoda_loader.py
# Loads the Hoda dataset -- the standard handwritten Farsi digit dataset
# (Khosravi & Kabir, 2005-2007) -- for use alongside the Kaggle sources.
#
# The dataset's official distribution format is a pair of custom binary
# ".cdb" files (not the D.J. Bernstein "cdb" format). Rather than
# re-implementing that binary parser from scratch, this loader fetches the
# reference reader (amir-saniyan/HodaDatasetReader on GitHub), which also
# bundles the dataset's .cdb files directly in the repo, and calls its
# `read_hoda_cdb` function. This mirrors how kaggle_datasets_loader.py
# fetches its sources at runtime via kagglehub instead of hand-parsing
# vendor formats.

import os
import subprocess
import sys

import cv2
import numpy as np

from .config import HODA_CACHE_DIR

HODA_REPO_URL = "https://github.com/amir-saniyan/HodaDatasetReader.git"

CDB_FILES = [
    "Train 60000.cdb",
    "Test 20000.cdb",
    "RemainingSamples.cdb",
]


def _ensure_repo(cache_dir: str) -> str:
    """Clone the HodaDatasetReader repo (code + bundled .cdb files) if needed.

    Returns the path to the repo's DigitDB directory.
    """
    repo_dir = os.path.join(cache_dir, "HodaDatasetReader")

    if not os.path.exists(repo_dir):
        print(f"Hoda dataset not found at '{repo_dir}', cloning reference reader + data …")
        os.makedirs(cache_dir, exist_ok=True)
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", HODA_REPO_URL, repo_dir],
                check=True,
            )
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            raise RuntimeError(
                "Failed to download the Hoda dataset automatically "
                f"(tried `git clone {HODA_REPO_URL}`): {e}\n"
                "You can also clone it manually and set HODA_CACHE_DIR in config.py "
                "to its parent directory."
            )

    digitdb_dir = os.path.join(repo_dir, "DigitDB")
    if not os.path.exists(digitdb_dir):
        raise RuntimeError(f"Expected DigitDB directory not found at: {digitdb_dir}")

    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)

    return digitdb_dir


def load_hoda(cache_dir: str = None, size: int = 28):
    """
    Downloads (if needed) and loads the Hoda Farsi digit dataset.

    Returns:
        images : float32 ndarray, shape (N, size, size), values in [0, 1]
        labels : uint8  ndarray, shape (N,),               values in 1..9

    Digit 0 is excluded, matching the other phase2 loaders: in this project
    label 0 is reserved for "empty cell", not the digit zero.
    """
    cache_dir = str(cache_dir or HODA_CACHE_DIR)
    digitdb_dir = _ensure_repo(cache_dir)

    from HodaDatasetReader import read_hoda_cdb  # provided by the cloned repo

    all_images = []
    all_labels = []

    for cdb_name in CDB_FILES:
        cdb_path = os.path.join(digitdb_dir, cdb_name)
        if not os.path.exists(cdb_path):
            print(f"  Warning: missing {cdb_path}, skipping")
            continue

        print(f"Reading {cdb_name} …")
        images, labels = read_hoda_cdb(cdb_path)

        for img, label in zip(images, labels):
            if label == 0:
                continue
            resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
            all_images.append(resized.astype(np.float32) / 255.0)
            all_labels.append(label)

    if not all_images:
        raise RuntimeError("No samples loaded from the Hoda dataset.")

    images = np.array(all_images, dtype=np.float32)
    labels = np.array(all_labels, dtype=np.uint8)

    print(f"Hoda loaded: {len(images):,} samples, classes: {np.unique(labels)}")
    return images, labels


# ── Quick sanity-check plot (only when run directly) ─────────────────────────
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    imgs, lbls = load_hoda()

    fig, axes = plt.subplots(3, 5, figsize=(10, 6))
    for ax in axes.flatten():
        idx = np.random.randint(len(imgs))
        ax.imshow(imgs[idx], cmap="gray")
        ax.set_title(f"Label: {lbls[idx]}")
        ax.axis("off")
    plt.suptitle("Hoda Dataset Samples (Farsi Digits 1-9)")
    plt.tight_layout()
    plt.show()

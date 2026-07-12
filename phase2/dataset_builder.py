import os
import numpy as np

from sklearn.model_selection import train_test_split

from .config import KAGGLE_DATASET_PATH, SEED, PLOTS_ROOT
from .kaggle_datasets_loader import load_all_kaggle_datasets
from .hoda_loader import load_hoda
from .image_ops import enhance_digit, generate_empty_cell
rng = np.random.default_rng()


def build_dataset(save_path: str = KAGGLE_DATASET_PATH, include_hoda: bool = True):
    """
    Builds the full digit + empty-cell dataset and saves it as a .npz file.

    Split: 70% train / 15% val / 15% test  (stratified, seed=SEED)
    Empty cells are generated to roughly match the average count per digit class.

    Saved arrays (all float32 images with channel dim, uint8 labels):
        X_train, y_train
        X_val,   y_val
        X_test,  y_test
    """

    kaggle_images, kaggle_labels = load_all_kaggle_datasets()
    print(f"Kaggle digits: {len(kaggle_images):,} samples")

    if include_hoda:
        try:
            hoda_images, hoda_labels = load_hoda()
            digit_images = np.concatenate([kaggle_images, hoda_images], axis=0)
            digit_labels = np.concatenate([kaggle_labels, hoda_labels], axis=0)
        except Exception as e:
            print(f"WARNING: could not load Hoda dataset, continuing without it: {e}")
            digit_images, digit_labels = kaggle_images, kaggle_labels
    else:
        digit_images, digit_labels = kaggle_images, kaggle_labels

    print(f"Combined digits: {len(digit_images):,} samples")

    unique, counts = np.unique(digit_labels, return_counts=True)
    avg_per_class = int(np.mean(counts))
    num_empty = avg_per_class
    print(
        f"Average per digit class: {avg_per_class} → generating {num_empty:,} empty cells"
    )

    print("Applying enhance_digit …")
    digit_images = np.array(
        [enhance_digit(img) for img in digit_images], dtype=np.float32
    )

    print(f"Generating {num_empty:,} empty cells …")
    empty_images = (
        np.array([generate_empty_cell() for _ in range(num_empty)], dtype=np.float32)
        / 255.0
    )
    empty_labels = np.zeros(num_empty, dtype=np.uint8)

    X = np.concatenate([digit_images, empty_images], axis=0)
    y = np.concatenate([digit_labels, empty_labels], axis=0)

    print(f"Full dataset: {X.shape}  labels: {y.shape}")
    unique, counts = np.unique(y, return_counts=True)
    for cls, cnt in zip(unique, counts):
        print(f"  class {cls}: {cnt:,}")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
    )

    X_train = X_train[..., np.newaxis]
    X_val = X_val[..., np.newaxis]
    X_test = X_test[..., np.newaxis]

    print(f"train: {X_train.shape}  val: {X_val.shape}  test: {X_test.shape}")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez_compressed(
        save_path,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )
    print(f"Dataset saved to: {save_path}")

    return X_train, y_train, X_val, y_val, X_test, y_test


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    X_train, y_train, X_val, y_val, X_test, y_test = build_dataset()

    classes = sorted(np.unique(y_train))
    samples_per_class = 5
    fig, axes = plt.subplots(len(classes), samples_per_class, figsize=(14, 16))
    fig.suptitle(
        "Dataset samples (5 Kaggle datasets + Hoda + empty cells)", fontsize=14
    )

    for row, cls in enumerate(classes):
        idx = np.nonzero(y_train == cls)[0]
        chosen = rng.choice(idx, size=samples_per_class, replace=False)
        for col, i in enumerate(chosen):
            ax = axes[row, col]
            ax.imshow(X_train[i].squeeze(), cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            if col == 0:
                ax.set_title(f"Class {cls}", fontsize=9, loc="left", pad=2)

    plt.tight_layout()
    os.makedirs(PLOTS_ROOT, exist_ok=True)
    plt.savefig(
        os.path.join(PLOTS_ROOT, "dataset_samples.png"), dpi=160, bbox_inches="tight"
    )
    plt.show()

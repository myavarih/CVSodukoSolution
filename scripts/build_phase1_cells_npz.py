#!/usr/bin/env python3
"""Build a Keras-ready NPZ from phase 1 Sudoku cell crops.

This script packages cell crops from:
  - data/derived/phase1/cells/source_1
  - data/derived/phase1/cells/source_3

Labels are read from the corresponding raw Sudoku manifests:
  - data/raw/sudoku/source_1/manifests/*.dat
  - data/raw/sudoku/source_3/manifests/*.dat

The output contains:
  - X: float32 images normalized to [0, 1], shape (N, 28, 28, 1)
  - y: uint8 labels in [0, 9], where 0 is the blank cell class
  - meta fields describing the source/image/cell origin
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


ROOT = Path("data")
DERIVED_CELLS = ROOT / "derived" / "phase1" / "cells"
RAW_SUDOKU = ROOT / "raw" / "sudoku"
DEFAULT_OUTPUT = ROOT / "derived" / "phase1" / "phase1_cells_dataset.npz"
DEFAULT_SEED = 42


@dataclass(frozen=True)
class CellRecord:
    source: str
    image_name: str
    row: int
    col: int
    image_path: Path
    label: int


def parse_dat_manifest(path: Path) -> np.ndarray:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    grid_lines = []
    for line in lines:
        parts = line.split()
        if len(parts) != 9:
            continue
        if all(part.isdigit() for part in parts):
            grid_lines.append(line)
    if len(grid_lines) != 9:
        raise ValueError(f"Expected 9 grid rows in {path}, found {len(grid_lines)}")
    grid = []
    for line in grid_lines:
        row = [int(token) for token in line.split()]
        if len(row) != 9:
            raise ValueError(f"Expected 9 values per row in {path}, got {len(row)} in: {line}")
        grid.append(row)
    return np.array(grid, dtype=np.uint8)


def iter_records(source: str, cell_root: Path, manifest_root: Path) -> Iterable[CellRecord]:
    for image_dir in sorted(p for p in cell_root.iterdir() if p.is_dir()):
        manifest_path = manifest_root / f"{image_dir.name}.dat"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing manifest for {image_dir.name}: {manifest_path}")
        grid = parse_dat_manifest(manifest_path)
        for row in range(9):
            for col in range(9):
                image_path = image_dir / f"row{row}_col{col}.jpg"
                if not image_path.exists():
                    raise FileNotFoundError(f"Missing cell crop: {image_path}")
                yield CellRecord(
                    source=source,
                    image_name=image_dir.name,
                    row=row,
                    col=col,
                    image_path=image_path,
                    label=int(grid[row, col]),
                )


def load_cell(path: Path, size: int) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Failed to read image: {path}")
    if image.shape != (size, size):
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    image = image.astype(np.float32) / 255.0
    return image[..., np.newaxis]


def build_dataset(records: list[CellRecord], size: int) -> dict[str, np.ndarray]:
    x = np.stack([load_cell(record.image_path, size) for record in records], axis=0)
    y = np.array([record.label for record in records], dtype=np.uint8)
    sources = np.array([record.source for record in records], dtype=object)
    image_names = np.array([record.image_name for record in records], dtype=object)
    rows = np.array([record.row for record in records], dtype=np.uint8)
    cols = np.array([record.col for record in records], dtype=np.uint8)
    paths = np.array([str(record.image_path) for record in records], dtype=object)
    return {
        "X": x,
        "y": y,
        "sources": sources,
        "image_names": image_names,
        "rows": rows,
        "cols": cols,
        "paths": paths,
    }


def split_indices(labels: np.ndarray, seed: int, train_ratio: float, val_ratio: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not np.isclose(train_ratio + val_ratio, 0.9):
        raise ValueError("train_ratio + val_ratio must leave 10% for test in this script")

    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []

    for label in np.unique(labels):
        class_idx = np.flatnonzero(labels == label)
        rng.shuffle(class_idx)

        n = len(class_idx)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        n_train = min(n_train, n)
        n_val = min(n_val, n - n_train)
        n_test = n - n_train - n_val

        train_idx.extend(class_idx[:n_train].tolist())
        val_idx.extend(class_idx[n_train:n_train + n_val].tolist())
        test_idx.extend(class_idx[n_train + n_val:n_train + n_val + n_test].tolist())

    train_idx = np.array(train_idx, dtype=np.int64)
    val_idx = np.array(val_idx, dtype=np.int64)
    test_idx = np.array(test_idx, dtype=np.int64)

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)
    return train_idx, val_idx, test_idx


def split_dataset(x: np.ndarray, y: np.ndarray, seed: int = DEFAULT_SEED) -> dict[str, np.ndarray]:
    train_idx, val_idx, test_idx = split_indices(y, seed=seed, train_ratio=0.8, val_ratio=0.1)
    return {
        "X_train": x[train_idx],
        "y_train": y[train_idx],
        "X_val": x[val_idx],
        "y_val": y[val_idx],
        "X_test": x[test_idx],
        "y_test": y[test_idx],
        "train_indices": train_idx,
        "val_indices": val_idx,
        "test_indices": test_idx,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an NPZ from phase 1 Sudoku cell crops.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output .npz path")
    parser.add_argument("--size", type=int, default=28, help="Resize each crop to NxN pixels")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed for stratified splitting")
    args = parser.parse_args()

    sources = [
        ("source_1", DERIVED_CELLS / "source_1", RAW_SUDOKU / "source_1" / "manifests"),
        ("source_3", DERIVED_CELLS / "source_3", RAW_SUDOKU / "source_3" / "manifests"),
    ]

    records: list[CellRecord] = []
    for source_name, cell_root, manifest_root in sources:
        if not cell_root.exists():
            raise FileNotFoundError(f"Missing derived cells directory: {cell_root}")
        if not manifest_root.exists():
            raise FileNotFoundError(f"Missing manifest directory: {manifest_root}")
        records.extend(iter_records(source_name, cell_root, manifest_root))

    if not records:
        raise RuntimeError("No phase 1 cell crops found.")

    dataset = build_dataset(records, args.size)
    splits = split_dataset(dataset["X"], dataset["y"], seed=args.seed)
    dataset.update(splits)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **dataset)

    print(f"Wrote {args.output}")
    print(f"Samples: {dataset['X'].shape[0]}")
    print(f"Train/Val/Test: {dataset['X_train'].shape[0]}/{dataset['X_val'].shape[0]}/{dataset['X_test'].shape[0]}")
    print(f"Image shape: {dataset['X_train'].shape[1:]}")
    print(f"Label classes: {sorted(set(dataset['y'].tolist()))}")


if __name__ == "__main__":
    main()

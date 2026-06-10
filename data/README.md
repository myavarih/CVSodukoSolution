# Data Layout

This directory is organized as a single pipeline:

```
raw/  →  curated/  →  derived/
```

- `raw/` — immutable source datasets (never modified in place)
- `curated/` — train/validation/test splits built from raw sources
- `derived/` — generated artifacts (warped grids, cell crops, predictions, etc.)

---

## Directory Tree

```
data/
├── README.md
├── data.zip
├── raw/                           # Immutable source datasets
│   ├── README.md
│   ├── sudoku/
│   │   ├── README.md
│   │   ├── source_1/                   # 203 labeled Sudoku photos
│   │   │   ├── images/                 # .jpg files
│   │   │   ├── manifests/              # .dat files (grid digits)
│   │   │   └── labels/                 # outlines_sorted.csv (4-corner coords)
│   │   ├── source_2/                   # 1016 Roboflow localization images
│   │   │   ├── images/                 # train/test/valid splits
│   │   │   └── labels/                 # _annotations.csv (bounding boxes)
│   │   └── source_3/                   # Procedurally generated Sudoku grids (100)
│   │       ├── images/                 # .jpg files
│   │       ├── manifests/              # .dat files (grid digits)
│   │       └── labels/                 # .json files (corner coordinates)
│   └── digits/                     # Placeholders for MNIST, public, generated digit sets
│       ├── README.md
│       ├── generated/
│       ├── mnist/
│       └── public_datasets/
├── curated/                       # Train/val/test splits per phase
│   ├── README.md
│   ├── phase1/
│   │   ├── README.md
│   │   ├── sudoku/                    # Combined splits from source_1 + source_2 + source_3
│   │   │   ├── README.md
│   │   │   ├── manifests/             # split_map.csv
│   │   │   ├── labels/
│   │   │   ├── train/                 # images/ + labels/ per source
│   │   │   ├── test/
│   │   │   └── val/
│   │   └── manual_test/
│   │       └── third_dataset_only/    # Roboflow images for sanity checks
│   │           ├── README.md
│   │           ├── images/
│   │           ├── labels/
│   │           └── manifests/
│   └── phase2/
│       ├── README.md
│       ├── digits/                    # Empty — for MNIST + other digit sets
│       │   ├── README.md
│       │   ├── train/
│       │   ├── test/
│       │   └── val/
│       └── sudoku_cells/             # Empty — for cell crops from phase 1
│           ├── README.md
│           ├── manifests/
│           ├── labels/
│           ├── train/
│           ├── test/
│           └── val/
├── derived/                       # Pipeline outputs (all empty)
│   ├── README.md
│   ├── phase1/
│   │   ├── debug_steps/
│   │   ├── predictions/
│   │   └── warped_grids/
│   └── phase2/
│       ├── cell_crops/
│       ├── confusion_matrices/
│       └── predictions/
├── first dataset/                 # Original Wicht/Hennebert dataset
│   ├── README.rst
│   ├── datasets/                   # V1/V2 tarballs + desc files
│   ├── images/
│   ├── mixed/                      # Artificially completed puzzles
│   ├── mixed_incomplete/
│   ├── mixed_natural/
│   ├── original/                   # Unmodified originals
│   ├── tools/
│   └── wip/
├── second dataset/                # Synthetic Sudoku dataset
│   └── resources/
│       ├── csv/
│       └── images/
│           ├── blurry/
│           ├── empty/
│           ├── filled/
│           ├── generated/
│           └── handwritten/
└── third dataset/                 # Roboflow Segmentation_Sudokus export
    └── Segmentation_Sudokus.v1i.tensorflow/
```

---

## Folder Descriptions

### `raw/`
Immutable source data, never edited in place. Three Sudoku sources plus digit placeholders.

| Source | Contents | Labels |
|--------|----------|--------|
| `source_1` | 203 photos of newspaper Sudoku (smartphone camera) | `.dat` (9×9 grid), `outlines_sorted.csv` (4-corner) |
| `source_2` | 1016 Roboflow-exported Sudoku images, 640×640 | `_annotations.csv` (bounding boxes) |
| `source_3` | 100 procedurally generated Sudoku images | `.dat` (grid), `.json` (corner coords) |

### `curated/`
Train/val/test splits for each phase, kept at source-image level to avoid leakage.
- **phase1/sudoku/** — mixed splits from source_1, source_2, and source_3 (images + labels only, no manifests)
- **phase2/digits/** — reserved for MNIST + public digit corpora
- **phase2/sudoku_cells/** — reserved for cell crops from phase 1 warped grids

### `derived/`
Recreatable pipeline outputs (all currently empty):
- **phase1/** — debug visualizations, predictions, warped/extracted grids
- **phase2/** — digit cell crops, confusion matrices, classification predictions

### Standalone dataset folders
- **first dataset/** — original Wicht/Hennebert release with all variants (mixed, incomplete, original backups)
- **second dataset/** — synthetic handwritten Sudoku data (blurry, empty, filled, generated, handwritten)
- **third dataset/** — Roboflow TF export (source images + augmentation pipeline)

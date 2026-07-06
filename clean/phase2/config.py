# config.py - shared constants used across phase2 modules

import os
from pathlib import Path
from datetime import datetime

SEED = 42
BATCH_SIZE = 256
EPOCHS = 20
NUM_CLASSES = 10
INPUT_SHAPE = (28, 28, 1)

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOCAL_RUNTIME_ROOT = PROJECT_ROOT / ".runtime"
LOCAL_DATASET_ROOT = PROJECT_ROOT / "clean" / "phase1" / "npz"
PLOTS_ROOT = LOCAL_RUNTIME_ROOT / "sudoku_runs" / "plots"
LOGS_ROOT = LOCAL_RUNTIME_ROOT / "sudoku_runs" / "logs"

BASE_DIR = str(LOCAL_RUNTIME_ROOT / "sudoku_runs")
RUN_NAME = "stage1_dual_branch"
RUN_DIR = os.path.join(BASE_DIR, RUN_NAME)
CHECKPOINT_DIR = os.path.join(RUN_DIR, "checkpoints")
FT_RUN_DIR = os.path.join(BASE_DIR, "stage2_finetune")

HODA_CACHE_DIR = LOCAL_RUNTIME_ROOT / "hoda_dataset"

KAGGLE_RAW_NPZ_PATH = str(LOCAL_DATASET_ROOT / "kaggle_raw.npz")
KAGGLE_DATASET_PATH = str(LOCAL_DATASET_ROOT / "kaggle_dataset.npz")
FT_DATASET_PATH = str(LOCAL_DATASET_ROOT / "phase1_cells_dataset.npz")
STAGE1_MODEL_PATH = os.path.join(RUN_DIR, "stage1_best.pt")
STAGE2_MODEL_PATH = os.path.join(FT_RUN_DIR, "stage2_final.pt")


def make_run_stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")
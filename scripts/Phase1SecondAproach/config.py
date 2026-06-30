from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = BASE_DIR / "data" / "raw" / "sudoku"

OUTPUT_PATH = Path(__file__).resolve().parent / "output"
OUTPUT_PATH.mkdir(exist_ok=True)

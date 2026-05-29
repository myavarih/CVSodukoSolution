# Sudoku Phase 1

This repository now includes a first-pass OpenCV pipeline for Sudoku grid extraction.

## Run

```bash
pip install -r requirements.txt
python src/sudoku_cv/phase1.py path/to/image-or-folder --output-dir outputs/phase1
```

The script will:
- detect the Sudoku board
- warp it to a square view
- split it into 81 cell crops
- save debug artifacts for each processed image

Use `--no-save-cells` if you only want the warped board and intermediate images.

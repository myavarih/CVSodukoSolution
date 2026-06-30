# Questions for the Author

These need answers before the report can be finalized. The LaTeX was updated with best-guess corrections where possible, but the items below are genuinely ambiguous.

---

## 1. Title Page Identity

The title page still has "Your Name", "Student ID: XXXXXXX", "University". Should I fill these in? If so, provide:
- Full name(s) (project is in pairs per the assignment rules)
- Student ID(s)
- Institution name
- Course name (currently "Computer Vision & Machine Learning" — confirm or correct)

## 2. Training Strategy: Doc vs Code Mismatch

**This is the biggest discrepancy in the report.**

The report (Section 3.2.3) and the training strategy TikZ figure describe a 3-stage pipeline:
1. Train `DualBranchModel` on Dataset A (two views per sample — original + augmented)
2. Transfer extracted feature extractors into `CombinedSudokuModel`, freeze, train classifier
3. Unfreeze and fine-tune

But the actual code (`clean/phase2/main.py`) does something different:
1. Train `CombinedSudokuModel` directly on Dataset A (single input, both branches see the same image)
2. Load those weights, freeze feature extractors, train classifier on Dataset B
3. Unfreeze and fine-tune on Dataset B

The `DualBranchModel` and its training code exist in `training_utils.py` but are never called from `main.py`.

**Question:** Which is the truth? Did you use the DualBranchModel at some earlier point and then switch? Should the report describe what the code actually does, or the originally intended approach?

## 3. Stage 1 Accuracy Numbers Conflict

The narrative text (Section 4.3.1) says Stage 1 reached "approximately 88% training and 90% validation accuracy."

But Table 4.3 says Stage 1 achieved 97.6% training and 99.6% validation accuracy.

These can't both be correct. Which numbers reflect the actual final run?

## 4. Stage 1 Epoch Count

The report says Stage 1 runs for 20 epochs. The `config.py` constant `EPOCHS = 20` supports this. But `compile_and_train()` hardcodes `epochs = 40`. Since `main.py` calls `compile_and_train` for Stage 1, the actual Stage 1 training ran for 40 epochs, not 20.

**Question:** Was Stage 1 actually 20 or 40 epochs?

## 5. Phase 1 Detection Accuracy Numbers

Table 4.1 (Grid Detection Performance) has all placeholder values. Do you have the actual numbers from running `phase1/main.py`? If you still have terminal output or logs, these can be filled in. Otherwise, re-run the script and capture the summary.

## 6. End-to-End Pipeline Results

Section 4.4 (End-to-End Pipeline Results) is essentially empty — no success rate, no sample overlay images. Do you have:
- End-to-end success rate numbers?
- Sample overlay images (original → solved) to include as figures?

## 7. Dataset Source Citations

The bibliography has three TODO entries:
- `source1repo` — the GitHub repository for Source 1. From ScratchPad.md this appears to be `wichtounet/sudoku_dataset`. Confirm?
- `source2roboflow` — the Roboflow dataset for Source 2. From ScratchPad.md this looks like `iatopics/segmentation_sudokus` or `puzzles/puzzles-vdcc5`. Which one?
- `source3gen` — the Sudoku image generation script for Source 3. From ScratchPad.md this looks like `francois-rozet/sudoku`. Confirm?

## 8. "Four" vs "Five" Kaggle Datasets

The report text says "four Kaggle datasets" (Section 4.3.1). The code (`kaggle_datasets_loader.py`) loads from five:
1. `kshitijdhama/printed-digits-dataset`
2. `dhruvmomoman/printed-digits`
3. `preatcher/standard-fonts-digit-dataset-09`
4. `shreyasubbu/synthetic-character-set`
5. `karnikakapoor/digits`

Was one dataset excluded in the final run, or is "four" simply wrong?

## 9. Binarization Mode

The report describes adaptive thresholding followed by morphological cleaning. But `THRESH_MODE` is set to `"simple_invert"`, which skips all morphological cleaning (the function returns early). The debug strip panel titles still say "Adaptive Threshold" and "Morph Cleaned" even in simple_invert mode.

**Question:** Is the current `simple_invert` mode the final intended approach? If so, the report text and figure captions need updating.

## 10. Dataset B Sample Count

The report says Dataset B has 24,057 cells and gives a train/val/test split of 19,246 / 2,406 / 2,405. Are these numbers from the actual final run? The TODO on line 278 asks to add the total count — 24,057 appears later in Section 4.3.2. Should line 278's TODO just reference 24,057?

---

## New Questions (Second Pass)

### 11. Why Does `compile_and_train` Ignore `config.EPOCHS`?

`config.py` sets `EPOCHS = 20`, and `train_dual_branch_model` uses it. But `compile_and_train` (the function actually called from `main.py`) hardcodes `epochs = 40`. Was this intentional? If 40 is correct, `config.EPOCHS` should be updated (or the variable removed since it's misleading). If 20 was intended, the hardcoded value is a bug.

### 12. `simple_invert` Mode: Why the Sharpening Kernel?

The `simple_invert` branch applies a Laplacian-style sharpening kernel (`[0,-1,0; -1,5,-1; 0,-1,0]`) to the inverted image before returning. This amplifies edges but also amplifies noise. Was this tested against plain `bitwise_not` without sharpening? What was the accuracy difference? The report doesn't mention this kernel.

### 13. Why 80/10/10 Split for Dataset B but 70/15/15 for Dataset A?

`make_npz.py` splits Dataset B (Phase 1 cells) as 80/10/10 (train/val/test). `dataset_builder.py` splits Dataset A (Kaggle digits) as 70/15/15. Different split ratios for the two datasets. Was this intentional? If Dataset B is smaller, the larger training fraction makes sense, but it should be noted.

### 14. `generate_empty_cell()` Logic: Nested If Without Else

`image_ops.py:112-121` — the empty cell generation uses a single `r = np.random.rand()` with cascading `if r < 0.25`, `if r < 0.60`, `if r < 0.80`. These are non-exclusive — if `r < 0.25`, all three conditions trigger (dust+smudge AND edges AND more edges). Was this intentional stacking, or should these be `elif`?

### 15. Source 2 Not Used for Dataset B

`make_npz.py:163-164` only iterates over `source_1` and `source_3` for building Dataset B. Source 2 (Roboflow) cells are never used for training. Was Source 2 excluded intentionally? The Phase 1 pipeline extracts and saves cells for Source 2 too (if detection succeeds), but they don't flow into the training data.

### 16. What Happened to MNIST and Chars74K?

The project definition lists MNIST and Chars74K as recommended datasets. The codebase has loader files for both (`mnist_loader.py`, `chars74k_loader.py`) but neither is used — the project switched to 5 Kaggle datasets instead. Should the report mention this design decision and why? Was MNIST tried and discarded?

### 17. `sodukoGenerator` Solver vs `phase3` Solver

The `sodukoGenerator/solver.py` (from `francois-rozet/sudoku`) uses a sophisticated constraint-tracking approach with counters for valid placements. The project's own `phase3/solver_utils.py` uses simpler MRV backtracking. The project definition says "using open-source and educational solver implementations is permitted." Did you consider using the generator's solver for Phase 3? Why implement a separate one?

### 18. Phase 4 Benchmark: Were Numbers Captured?

`phase4_exports/benchmark_report.json` exists. Are these numbers included in the report? The export/benchmark infrastructure is complete but it's unclear if the report's benchmark section uses these actual numbers or placeholders.

### 19. Class Weighting Decisions

Both Stage 1 and Stage 2 use `compute_class_weight("balanced")` from sklearn. For Stage 1, this compensates for the generated empty cells (class 0) vs digit classes. But the empty cell count is already calibrated to match the average per-class count (`dataset_builder.py:33`). So balanced weighting on already-balanced classes produces weights ≈ 1.0. Is the weighting doing anything meaningful for Stage 1?

### 20. ONNX Opset Version

`export_utils.py:58` uses `opset_version=17` with a comment about avoiding the dynamo path. Is opset 17 the minimum required, or was this just the latest stable at the time? The ONNX model will need to be loaded by `onnxruntime` — should we document the minimum `onnxruntime` version that supports opset 17?

# Code & Approach Recommendations

Observations from reviewing the full codebase against the report and project definition. Sorted by impact.

---

## Critical / High Impact

### 1. Dead Code: DualBranchModel is Never Used

`training_utils.py` contains `DualBranchModel`, `DualBranchDataset`, `train_dual_branch_model()`, and `evaluation_utils.py` has `evaluate_dual_branch_model()` — none called from `main.py`. The actual Stage 1 trains `CombinedSudokuModel` directly with `SingleBranchDataset`.

**Recommendation:** Either:
- (a) Switch to actually using DualBranchModel for Stage 1 (as the report describes), giving both branches genuinely different training signals (original + augmented). This is architecturally more interesting and makes the dual-branch design justified. OR
- (b) Remove DualBranchModel entirely and update the report to reflect what the code does.

Option (a) makes the report honest AND the architecture defensible. The current setup feeds identical inputs to both branches — they learn near-identical features, making the dual-branch redundant.

**Related dead code to clean up if choosing (b):**
- `training_utils.py`: `DualBranchDataset`, `build_train_dataset`, `build_val_dataset`, `train_dual_branch_model`
- `evaluation_utils.py`: `evaluate_dual_branch_model`
- `model_builder.py`: `DualBranchModel`, `build_dual_branch_model`, `build_finetune_model`, `build_combined_model`
- `fine_tuning_utils.py`: `build_finetune_model` (shadows the one in `model_builder.py`)

### 2. Both Branches See Identical Inputs

`CombinedSudokuModel.forward()` runs `feature_a(x)` and `feature_b(x)` on the **same** tensor `x`, then concatenates results. With no architectural difference between FeatureExtractors and identical inputs, both branches converge to near-identical weights → concatenation doubles parameter count for no representational gain.

**Recommendation:** If keeping dual-branch:
- Feed branch A the original image and branch B an augmented/transformed version (what `DualBranchDataset` was designed for)
- OR give branches different architectures (different kernel sizes, different depths)
- OR remove branch B entirely and halve the concat input channels

### 3. No Learning Rate Scheduling

All training stages use fixed learning rates (1e-3 or 1e-5) with no scheduler. The `sodukoGenerator/model.py` (RozNet) already uses `StepLR` — the main project should too.

**Recommendation:** Add `ReduceLROnPlateau` or `CosineAnnealingLR`:
```python
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
# in training loop:
scheduler.step(val_loss)
```
Expected improvement: ~0.1-0.3% accuracy, trivial to implement.

### 4. No Early Stopping

Training runs for exactly 40 epochs (`compile_and_train` hardcodes `epochs = 40`, ignoring `config.EPOCHS = 20`) regardless of convergence. If validation loss plateaus or increases, training continues wasting compute and risking overfitting.

**Recommendation:** Add early stopping with patience ~10. Also fix the epoch count mismatch — either use `config.EPOCHS` or document that 40 is intentional.

### 5. Binarization Mode Mismatch Between Code and Report

`THRESH_MODE = "simple_invert"` skips all morphological cleaning (grid line removal, noise opening) — the function returns early at line 207 of `phase1/main.py`. The adaptive mode has carefully tuned morphological operations for removing grid artifacts, but none of this runs. Debug panel titles still show "Adaptive Threshold" and "Morph Cleaned" even in `simple_invert` mode.

**Recommendation:** If `simple_invert` works better empirically, update the report and panel titles. If it doesn't, switch back to adaptive. The sharpening kernel in `simple_invert` mode (Laplacian-style `[0,-1,0; -1,5,-1; 0,-1,0]`) amplifies noise on already-noisy images — evaluate if this hurts more than it helps.

### 6. Confidence-Based Rejection Missing in Pipeline

The pipeline predicts all 81 cells and attempts to solve regardless of prediction confidence. Low-confidence predictions (< 50%) are the primary cause of solver failures ("Inconsistent clue" errors). The Streamlit app already shows low-confidence warnings but the pipeline doesn't act on this.

**Recommendation:**
```python
CONF_THRESHOLD = 0.7
max_conf = confidences.max(axis=-1)
board[max_conf < CONF_THRESHOLD] = 0  # let solver fill uncertain cells
```
This alone would significantly improve end-to-end success rate.

---

## Medium Impact

### 7. `sodukoGenerator/` is an External Dependency, Not Integrated

The `sodukoGenerator/` directory is a standalone fork from `francois-rozet/sudoku`. It contains its own model architecture (`RozNet`, 11-class), its own solver (`Sudoku` class with constraint-tracking), and its own training pipeline — none of which are used by the main project. It's only used for generating source_3 images.

**Issues:**
- Directory name has a typo: `sodukoGenerator` → should be `sudokuGenerator`
- Contains `model.py` with `RozNet` and training code unrelated to the project's CNN
- Its solver is more sophisticated than `phase3/solver_utils.py` (uses constraint counters, option tracking) — worth noting in the report as a comparison
- `digits.py` is an empty file

**Recommendation:** Either:
- Move just the `generator.py` + `solver.py` to `scripts/` or `tools/`, strip unused parts, cite the source
- Or keep it isolated but add a README explaining it's a third-party tool for data generation

### 8. Solver Could Use Constraint Propagation

The backtracking solver with MRV is solid but purely search-based. A single round of naked-singles propagation before backtracking would solve most easy puzzles instantly and reduce search tree size for harder ones. The `sodukoGenerator/solver.py` already demonstrates a more sophisticated approach.

**Recommendation:** Add constraint propagation (Peter Norvig's approach). The project definition explicitly permits using educational solver implementations.

### 9. Augmentation Applied Identically to Stage 1 and Stage 2

`compile_and_train()` uses `SingleBranchDataset` (from `fine_tuning_utils.py`) which applies the full Sudoku-specific augmentation pipeline for all stages. But the augmentation pipeline was designed for Sudoku cells — grid-line artifacts, dust, smudges — which makes less sense for clean Kaggle digits in Stage 1. Stage 1 trains on Kaggle printed digit datasets that are already clean.

**Recommendation:** Use lighter augmentation for Stage 1 (rotation, scale, noise only — no grid edges, dust, smudges) and full augmentation for Stage 2 (real Sudoku cell conditions).

### 10. Phase 4 `main.py` Crashes If Solver Fails

`phase4/main.py:21` does `cv2.imwrite(str(args.output), result.overlay)` — but `result.overlay` is `None` when the solver fails. The pipeline handles this gracefully with error messages, but the CLI entry point doesn't check.

**Recommendation:**
```python
if result.overlay is not None:
    cv2.imwrite(str(args.output), result.overlay)
elif result.overlay_original is not None:
    cv2.imwrite(str(args.output), result.overlay_original)
else:
    print(f"Pipeline failed: {result.error}")
    sys.exit(1)
```

### 11. `mnist_loader.py` and `chars74k_loader.py` Are Unused Dead Code

Neither file is imported from `main.py` or anywhere else. The project switched from MNIST/Chars74K to 5 Kaggle datasets loaded via `kaggle_datasets_loader.py`. The `config.py` references `CHARS74K_PATH` which doesn't exist (was removed).

**Recommendation:** Delete both files. If needed for historical reference, they're in git history.

### 12. `phase1main.py` (Root-Level) is a Duplicate Draft

The root-level `phase1main.py` is an earlier, simpler version of the Phase 1 pipeline. It uses different parameters (warp size 450 instead of 252, different thresholding, no illumination normalization, no ground truth evaluation). It duplicates `clean/phase1/main.py`.

**Recommendation:** Delete or move to `scripts/archive/`.

---

## Low Impact / Polish

### 13. Hardcoded Magic Numbers

- `28` is hardcoded throughout augmentation, image_ops, cell extraction — should use `config.INPUT_SHAPE` or `CELL_SIZE`
- `morph_size=11` in preprocessing — fixed kernel regardless of image resolution. Could be `max(11, min(img.shape[:2]) // 100)`
- `salt_and_pepper()` and `cutout()` hardcode `28` for image dimensions
- `add_crop_shift()` hardcodes shift range `(-4, 5)` — should scale with image size
- `zoom_out_digit()` hardcodes `28`
- `compile_and_train()` hardcodes `epochs = 40`, ignoring `config.EPOCHS = 20`

### 14. EXIF Handling Duplicated

Phase 1 (`main.py:549-555`) and Phase 4 (`pipeline.py:128-142`) both handle EXIF orientation independently with slightly different code. Phase 1 uses `PIL.Image.open().getexif().get(274)`, Phase 4 wraps this in `_apply_exif_orientation()`.

**Recommendation:** Extract to a shared utility in `clean/utils.py`.

### 15. `config.py` Mixes `str` and `Path` Types

Some paths are `str` (via `os.path.join`), others are `Path` objects. `RUN_NAME = "stage1_dual_branch"` references "dual_branch" but actual training uses CombinedSudokuModel directly — naming mismatch.

**Recommendation:** Standardize on `Path` everywhere. Rename `RUN_NAME` to match actual architecture.

### 16. `_Tee` Class and History Class Reimplemented

`main.py` has a `_Tee` class for logging. `fine_tuning_utils.py` and `training_utils.py` both define an identical inline `History` class. These are duplicated boilerplate.

**Recommendation:** Extract to a shared utilities module.

### 17. `tempCodeRunnerFile.py` in Root

Empty/leftover file from VS Code's Code Runner extension. Should be in `.gitignore` or deleted.

### 18. Model Parameter Count Worth Documenting

`CombinedSudokuModel` architecture:
- Two `FeatureExtractor` branches: each 3 conv layers (1→16→16→32 channels) with BN+ReLU+MaxPool
- Merge: concat(32+32=64) → 2 conv layers (64→128→128) with BN+ReLU → AdaptiveAvgPool
- Classifier: Linear(128→128) → ReLU → Dropout(0.4) → Linear(128→10)
- Estimated ~250K parameters — small enough for mobile/edge deployment
- Worth mentioning in the report alongside benchmark numbers

### 19. Test-Time Augmentation (TTA)

For difficult images, running inference on multiple augmented versions of each cell and averaging probabilities could improve robustness. Low priority since accuracy is already high, but useful for the hardest failure cases.

### 20. `requirements.txt` Missing `kagglehub` and `pandas`

Current `requirements.txt` has 11 packages but is missing:
- `kagglehub` — required by `kaggle_datasets_loader.py` for downloading datasets
- `pandas` — used by `streamlit_app.py`

### 21. `scripts/archive/` Contains 12 Experimental Phase 1 Scripts

These are different CV approaches tried during development (CLAHE, histogram matching, Sobel, Hough, various Canny parameters). They provide good evidence of experimentation for the report but should be mentioned in documentation.

### 22. `scripts/Phase1SecondAproach/` Typo and Status

Directory name has typo: `Phase1SecondAproach` → `Phase1SecondApproach`. Contains a modular Phase 1 implementation that was apparently superseded by `clean/phase1/main.py`. Status unclear — delete or document.

### 23. No Tests

No unit tests, integration tests, or test infrastructure. The `pytest_cache` directory exists but there are no test files. At minimum, the solver and model inference should have tests.

### 24. No `.gitignore` for Common Artifacts

The `.gitignore` should exclude:
- `tempCodeRunnerFile.py`
- `__pycache__/`
- `.runtime/` contents (model checkpoints, plots, logs)
- `phase4_exports/` (generated artifacts)
- `*.pyc`

---

## Architecture & Flow Observations

### Overall Pipeline Flow
```
Phase 1: Image → Preprocess → Detect Grid → Warp → Binarize → Split 81 Cells
Phase 2: Cells → CNN (CombinedSudokuModel) → Digit Labels (0-9)
Phase 3: 9×9 Board → Backtracking Solver → Solved Board
Phase 4: Image → Full Pipeline → Solved Board → Overlay on Original Image
```

### Training Strategy (What Code Actually Does)
```
Stage 1: CombinedSudokuModel trained from scratch on 5 Kaggle datasets (clean printed digits 1-9 + generated empty cells)
         → Both branches see identical inputs → Augmentation applied (Sudoku-specific)
         → 40 epochs, lr=1e-3, weighted CrossEntropy
         → Save best model by val_acc

Stage 2a: Load Stage 1 weights → Freeze feature_a and feature_b
          → Train only classifier on Phase 1 cell crops (Dataset B)
          → 40 epochs, lr=1e-3

Stage 2b: Unfreeze all → Fine-tune entire model on Dataset B
          → 40 epochs, lr=1e-5
          → Save final model
```

### Key Design Decision: Simple Inversion vs Adaptive Thresholding
The code has two binarization paths but only uses `simple_invert`. This is a significant design choice that should be explicitly discussed in the report — why simple inversion with a sharpening kernel was preferred over adaptive thresholding with morphological cleanup.

# Repository Guidelines

## Project Structure & Module Organization
This repository currently contains project documentation only:
- `README.md` for the short project note.
- `CV_Project.md` for the full Sudoku computer-vision specification.
- `CV_Project.pdf` for the report/PDF version.

When code is added, keep it in a small, explicit layout such as `src/` for pipeline code, `tests/` for automated checks, and `assets/` or `data/` for sample images. Keep trained models and large outputs out of the main source tree.

## Build, Test, and Development Commands
No build or test scripts are committed yet. When implementation starts, prefer documenting the exact commands in the repository root, for example:
- `python src/main.py <image>` to run the full Sudoku pipeline.
- `pytest` to run automated tests.
- `pip install -r requirements.txt` to install dependencies.

If you add a Makefile or task runner, keep the commands short and stable so contributors can reproduce results easily.

## Coding Style & Naming Conventions
Use clear, descriptive Python names:
- modules: `grid_extractor.py`, `digit_classifier.py`
- functions: `extract_grid`, `predict_digit`
- classes: `SudokuSolver`

Prefer 4-space indentation, `snake_case` for functions and variables, and `PascalCase` for classes. Keep OpenCV and ML code separated into focused modules rather than one large script. Add brief comments only where the image-processing logic is non-obvious.

## Testing Guidelines
No test framework is configured yet. Add tests alongside the implementation in `tests/`, with filenames like `test_grid_extraction.py`. Cover:
- grid detection and perspective correction
- cell splitting and digit recognition
- solver correctness on known Sudoku boards

If you use sample images, store a small deterministic set for regression checks.

## Commit & Pull Request Guidelines
The Git history is minimal and currently uses short, imperative commit messages such as `added README`. Follow the same style: concise, present-tense, and scoped to one change.

Pull requests should include:
- a short summary of the pipeline stage changed
- how to run or verify the change
- sample input/output images when the visual pipeline changes
- links to any related issue or report section

## Configuration & Data Notes
Do not commit large datasets, trained weights, or generated outputs unless they are required for reproduction. Document external dataset sources and any preprocessing steps directly in `CV_Project.md` or a dedicated setup file.

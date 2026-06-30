What a Project!

## Run Guide

Phase 2 trains the digit model and saves the final weights to `.runtime/sudoku_runs/stage2_finetune/<run_stamp>/stage2_final.pt`.

Phase 3 solves a 9x9 Sudoku board file:

```bash
python -m clean.phase3.main path/to/board.txt
```

Phase 4 runs the full pipeline and writes the solved overlay:

```bash
python -m clean.phase4.main path/to/sudoku_image.jpg -o solved.png
```

Streamlit UI:

```bash
streamlit run clean/phase4/streamlit_app.py
```

TorchScript / ONNX export and benchmark:

```bash
python -m clean.phase4.benchmark --out-dir phase4_exports
```

Notes:
- The benchmark exports both TorchScript and ONNX artifacts.
- ONNX CPU timing is reported automatically when `onnxruntime` is installed.

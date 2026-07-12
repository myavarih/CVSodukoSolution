<div align="center">
  <h1>🧩 CV Sudoku Solution</h1>
  <p>An End-to-End Computer Vision & Deep Learning Pipeline for Solving Printed Sudokus</p>

  [![Python](https://img.shields.io/badge/Python-3.9+-blue.svg?style=flat&logo=python&logoColor=white)]()
  [![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg?style=flat&logo=pytorch&logoColor=white)]()
  [![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8.svg?style=flat&logo=opencv&logoColor=white)]()
  [![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg?style=flat&logo=streamlit&logoColor=white)]()
</div>

---

## 🌟 Overview

**CV Sudoku Solution** is a robust, multi-stage project capable of taking a raw photograph of a Sudoku puzzle (in English or Farsi) and automatically solving it. The project spans synthetic data generation, classic computer vision processing, deep learning digit classification, and logical solving algorithms, culminating in a sleek Streamlit web application.

## 🏗️ Architecture

The project is heavily decoupled into 4 distinct phases:

### 🔹 **Phase 1: Computer Vision & Cell Extraction**
Handles the raw image processing using `OpenCV`.
- Uses a sophisticated corner detector to find the Sudoku grid in a noisy photograph.
- Performs perspective warping to flatten the board.
- Slices the board into 81 distinct cell images.

### 🔹 **Phase 2: Deep Learning Digit Recognition**
A PyTorch-based Convolutional Neural Network (CNN).
- **Stage 1 (Pre-training):** Trains on a curated collection of Kaggle printed digits datasets to learn strong baseline features.
- **Stage 2 (Fine-tuning):** Finetuned on synthetically generated noisy Sudoku cells mimicking real-world camera artifacts (Gaussian noise, grid line fragments, smudges, varied lighting).
- Handles both English and Farsi/Persian digits.

### 🔹 **Phase 3: Backtracking Solver**
A highly optimized algorithmic Sudoku solver.
- Uses Minimum Remaining Values (MRV) heuristic and constraint propagation to solve the 9x9 board matrix rapidly.

### 🔹 **Phase 4: End-to-End & Deployment**
Ties everything together.
- Provides a clean CLI for end-to-end processing.
- Hosts an interactive **Streamlit Web UI**.
- Supports exporting the PyTorch model to **ONNX** and **TorchScript** for production inference, alongside a benchmarking suite.

---

## 🚀 Quick Start & Run Guide

### 1️⃣ Generating Data
Generate a synthetic dataset of noisy printed Sudoku cells (mixed English & Farsi):
```bash
python -m sodukoGenerator.generator -n 300
```
Then, run Phase 1 to extract the cells and compile the `npz` dataset:
```bash
python -m phase1.main
python phase1/make_npz.py
```

### 2️⃣ Training the Model (Phase 2)
Train the deep learning model. The best weights are saved automatically to `.runtime/sudoku_runs/stage2_finetune/stage2_final.pt` (or inside `CV_Sudoku_Solution/.runtime/`).
```bash
python -m phase2.main
```

### 3️⃣ Testing the Solver (Phase 3)
To run the logical solver directly on a text-based 9x9 board:
```bash
python -m phase3.main path/to/board.txt
```

### 4️⃣ End-to-End Execution (Phase 4)
Run the full pipeline on a raw image. This will detect the grid, parse the digits, solve the puzzle, and write the solved digits over the original image.
```bash
python -m phase4.main path/to/sudoku_image.jpg -o solved.png
```

### 5️⃣ Streamlit Web App
Launch the interactive web interface in your browser:
```bash
streamlit run clean/phase4/streamlit_app.py
```

### 6️⃣ Benchmarking & Export
Export the trained PyTorch model to ONNX and TorchScript, and run a performance benchmark (ONNX CPU timing is reported automatically if `onnxruntime` is installed):
```bash
python -m phase4.benchmark --out-dir phase4_exports
```

---

## 🛠️ Tech Stack
- **Vision:** OpenCV, Cairo
- **AI / ML:** PyTorch, Torchvision, Scikit-Learn, ONNX
- **Frontend:** Streamlit
- **Data:** NumPy, Pandas

<div align="center">
  <i>Built with clean architecture and robust computer vision paradigms.</i>
</div>

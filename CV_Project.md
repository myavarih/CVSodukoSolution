# Intelligent Sudoku Detection and Solving System
### Computer Vision Fundamentals — Course Project

**Instructor:** Dr. Mohammad Reza Mohammadi  
**Teaching Assistant:** Mehrshad Fallah  
**Deadline:** July 10, 2025

---

## 1. Introduction and Objectives

The goal of this project is to design a computer vision system for automatically detecting and solving Sudoku puzzles from images. The system must be able to extract the Sudoku grid from an image, recognize the digits, and display the final solution.

**Main topics covered:**
- Image processing with OpenCV
- Convolutional Neural Networks (CNN)
- Digit recognition
- Designing a complete Computer Vision Pipeline

The primary focus is on the computer vision aspects: correctly extracting the grid and recognizing digits. For the Sudoku solving component, using standard Backtracking algorithm implementations is permitted. Students may use existing open-source and educational implementations.

---

## 2. Dataset and Data Sources

- Use of standard datasets such as:
  - MNIST
  - Chars74K
- Use of Persian digit datasets is permitted. Recommended example:
  - Hoda Dataset
- Synthetic data generation using:
  - Font variation
  - Rotation
  - Noise
  - Brightness changes
- Testing on real Sudoku images is **mandatory** for final evaluation.

---

## 3. Project Phases

### Phase 1 — Sudoku Grid Extraction

- Convert image to Grayscale
- Denoise and extract edges
- Detect the grid using:
  - `findContours`
  - Hough Transform
- Apply Perspective Transform
- Divide the grid into 81 cells
- Remove grid lines and identify empty cells

**Deliverables:**
- Images of each processing step
- Sample cell outputs
- Analysis of failure cases

---

### Phase 2 — Digit Recognition

- Design and train a digit recognition model
- Digits may be:
  - Persian
  - English
- Define the model as a **10-class** classifier:
  - Digits 1–9
  - Empty cell class
- Use:
  - CNN
  - Or lightweight architectures such as MobileNet
- Apply:
  - Data Augmentation
  - Normalization
  - CrossEntropy Loss
- Evaluate using:
  - Accuracy
  - Confusion Matrix

**Deliverables:**
- Training curves
- Evaluation results
- Error analysis

---

### Phase 3 — Solving the Sudoku

- Convert model output to a 9×9 matrix
- Represent empty cells with the value `0`
- Apply the Backtracking algorithm
- Validate numbers in:
  - Rows
  - Columns
  - 3×3 blocks
- Handle unsolvable or inconsistent grids

Using open-source and educational Solver implementations is permitted.

**Suggested resources:**
- https://github.com/LiorSinai/SudokuSolver-Python
- https://github.com/aimacode/aima-python

---

### Phase 4 — Final Integrated System

- Connect all pipeline stages:
  - Grid extraction
  - Digit recognition
  - Sudoku solving
- Display the final solution overlaid on the original image
- Analyze system performance:
  - Accuracy
  - Runtime
  - Error analysis
- Prepare the final report

---

## 4. Submission Standards

The project must be **runnable and reproducible**.

- Provide a `requirements.txt` or `environment.yml` file
- Provide the final trained model weights
- Provide clear instructions to run the project
- All parts of the project must be submitted as `.py` files
- Submitting the project solely as a Jupyter Notebook is **not acceptable**

---

## 5. Evaluation Criteria

- Quality of Sudoku grid extraction
- Digit recognition accuracy
- Correct overall system performance
- Error analysis and failure case examination
- Report quality and project structure

---

## 6. Bonus Options

### Option 1 — Robustness in Real-World Conditions

- Correct system performance under challenging image conditions:
  - Low light
  - Noise
  - Blurry images
  - Rotation
  - Extreme viewing angles
  - Shadows
- Performance analysis under these conditions
- Use of appropriate techniques to increase robustness

### Option 2 — Model Optimization and Deployment

- Convert the model to:
  - ONNX
  - TorchScript
- Analyze inference speed on CPU
- Compare runtime and model size before and after optimization

### Option 3 — User Interface (UI)

- Design a simple UI for running the system
- Display:
  - Input image
  - Extracted grid
  - Final solution
- Suggested tools:
  - Streamlit
  - Gradio
  - PyQt

### Option 4 — Overlay Answer on Original Image

- Display the final Sudoku solution on the input image
- Preserve the original grid perspective
- Properly align the output text with the image

---

## 7. Project Rules

- The project is to be completed **in pairs** (two students).
- Both members must be proficient in **all parts** of the project.
- Use of educational resources and open-source projects is permitted.
- During the presentation session, questions may be asked about **any part of the project** (except the Sudoku solving algorithm).

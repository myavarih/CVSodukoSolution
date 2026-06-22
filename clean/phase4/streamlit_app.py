from __future__ import annotations

import tempfile
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

if __package__ in (None, ""):
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

from clean.phase2.config import STAGE2_MODEL_PATH
from clean.phase4.pipeline import run_pipeline


st.set_page_config(page_title="Sudoku Solver", layout="wide")

st.title("Sudoku Solver")
st.write("Upload a Sudoku image to extract, solve, and overlay the answer.")

uploaded = st.file_uploader("Sudoku image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
model_path = st.text_input("Model path", value=str(STAGE2_MODEL_PATH))

if uploaded is not None:
    suffix = Path(uploaded.name).suffix or ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getbuffer())
        tmp_path = Path(tmp.name)

    if st.button("Run pipeline"):
        result = run_pipeline(tmp_path, model_path=Path(model_path))

        if result.error:
            st.error(result.error)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original")
            st.image(cv2.cvtColor(result.original, cv2.COLOR_BGR2RGB), use_container_width=True)
            st.subheader("Preprocessed")
            st.image(result.preprocessed, clamp=True, use_container_width=True)
            st.subheader("Warped")
            warped_img = result.warped
            if warped_img.ndim == 2:
                st.image(warped_img, clamp=True, use_container_width=True)
            else:
                st.image(cv2.cvtColor(warped_img, cv2.COLOR_BGR2RGB), use_container_width=True)
        with col2:
            st.subheader("Predicted board")
            st.dataframe(result.board)
            st.subheader("Solved board")
            if result.solved is not None:
                st.dataframe(result.solved)
            else:
                st.info("Solver did not produce a solution.")

        st.subheader("Model Input Batch")
        st.write("Shape:", result.batch.shape)
        st.write("Batch values are the exact 81 cell tensors sent to the model.")
        batch_grid = np.concatenate(
            [np.concatenate([result.batch[r * 9 + c, 0] for c in range(9)], axis=1) for r in range(9)],
            axis=0,
        )
        st.image(batch_grid, clamp=True, use_container_width=True)

        st.subheader("Cell Crops")
        cell_rows = []
        for r in range(9):
            cols = st.columns(9)
            for c in range(9):
                with cols[c]:
                    st.image(result.cells[r][c], clamp=True, use_container_width=True, caption=f"{r},{c}")

        st.subheader("Solved Overlay")
        if result.overlay is not None:
            overlay_img = result.overlay
            if overlay_img.ndim == 2:
                st.image(overlay_img, clamp=True, use_container_width=True)
            else:
                st.image(cv2.cvtColor(overlay_img, cv2.COLOR_BGR2RGB), use_container_width=True)
        else:
            st.info("Overlay not available because solving failed.")

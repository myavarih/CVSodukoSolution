from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

if __package__ in (None, ""):
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

from src.grid_extraction.main import CORNER_LABELS, THRESH_MODE
from src.digit_recognition.config import STAGE2_MODEL_PATH
from src.pipeline.pipeline import PipelineResult, load_digit_model, run_pipeline

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(page_title="Sudoku Solver", layout="wide")
st.title("Sudoku Solver — Full Pipeline")


# ── Model cache ───────────────────────────────────────────────────────────────


@st.cache_resource
def _load_model(model_path: str) -> torch.nn.Module | None:
    try:
        return load_digit_model(Path(model_path))
    except Exception as exc:
        st.error(f"Model load failed: {exc}")
        return None


# ── Sidebar config ────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Configuration")
    model_path = st.text_input("Model path", value=str(STAGE2_MODEL_PATH))
    st.caption(f"Binarize mode: **{THRESH_MODE}**")
    show_raw_cells = st.checkbox("Show raw cell crops (as model sees them)", value=True)
    show_confidence = st.checkbox("Show per-cell confidence heatmap", value=True)


# ── Upload ────────────────────────────────────────────────────────────────────

uploaded = st.file_uploader(
    "Upload Sudoku image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"]
)

if uploaded is None:
    st.info("Upload an image to begin.")
    st.stop()

suffix = Path(uploaded.name).suffix or ".png"
with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
    tmp.write(uploaded.getbuffer())
    tmp_path = Path(tmp.name)

if not st.button("Run pipeline"):
    st.stop()

# ── Run ───────────────────────────────────────────────────────────────────────

model = _load_model(model_path)
if model is None:
    st.stop()

with st.spinner("Running pipeline…"):
    result: PipelineResult = run_pipeline(tmp_path, model_path=Path(model_path), model=model)


# ── Helper: bgr → rgb for st.image ───────────────────────────────────────────


def _show(img: np.ndarray, **kwargs) -> None:
    if img is None or img.size == 0:
        st.caption("(not available)")
        return
    if img.ndim == 3 and img.shape[2] == 3:
        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), **kwargs)
    else:
        st.image(img, clamp=True, **kwargs)


# ── Helper: draw corners on a copy of an image ────────────────────────────────


def _draw_corners(img: np.ndarray, corners: np.ndarray) -> np.ndarray:
    vis = img.copy()
    if vis.ndim == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
    colors = [(255, 80, 80), (80, 255, 80), (80, 80, 255), (255, 255, 80)]
    for i, (pt, label) in enumerate(zip(corners, CORNER_LABELS)):
        x, y = int(pt[0]), int(pt[1])
        cv2.circle(vis, (x, y), 12, colors[i], -1)
        cv2.circle(vis, (x, y), 12, (255, 255, 255), 2)
        cv2.putText(
            vis, label, (x + 14, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colors[i], 2, cv2.LINE_AA
        )
    # Draw quadrilateral
    pts = corners.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(vis, [pts], isClosed=True, color=(0, 220, 220), thickness=2)
    return vis


# ── Status bar ────────────────────────────────────────────────────────────────


def _stage_badge(label: str, ok: bool) -> str:
    icon = "✅" if ok else "❌"
    return f"{icon} {label}"


stages = [
    ("Load", result.preprocessed is not None),
    ("Preprocess", result.preprocessed is not None),
    ("Grid detect", result.corners is not None),
    ("Warp", result.warped is not None),
    ("Binarize", result.warped_clean is not None),
    ("Predict", result.predictions is not None),
    ("Solve", result.solved is not None),
]

cols = st.columns(len(stages))
for col, (label, ok) in zip(cols, stages):
    col.markdown(_stage_badge(label, ok))

if result.error:
    st.error(result.error)


# ── Tabs ─────────────────────────────────────────────────────────────────────

tab_input, tab_detect, tab_warp, tab_cells, tab_board, tab_solution = st.tabs(
    [
        "Input",
        "Grid Detection",
        "Warp & Binarize",
        "Cell Crops",
        "Board",
        "Solution",
    ]
)


# ── Tab 1: Input ─────────────────────────────────────────────────────────────

with tab_input:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original")
        _show(result.original, use_container_width=True)
    with col2:
        st.subheader("Illumination-normalized (used for grid detection)")
        if result.preprocessed is not None:
            _show(result.preprocessed, use_container_width=True)
        else:
            st.info("Preprocessing failed.")


# ── Tab 2: Grid Detection ─────────────────────────────────────────────────────

with tab_detect:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Detected corners on original")
        if result.corners is not None:
            corner_vis = _draw_corners(result.original, result.corners)
            _show(corner_vis, use_container_width=True)
            st.caption("Corner pixel coordinates (original image space):")
            df_corners = pd.DataFrame(result.corners, columns=["x", "y"], index=CORNER_LABELS)
            st.dataframe(df_corners.style.format("{:.1f}"))
        else:
            st.info("No grid detected.")
    with col2:
        st.subheader("Grid contour overlay (on preprocessed)")
        if result.preprocessed is not None and result.corners is not None:
            _show(_draw_corners(result.preprocessed, result.corners), use_container_width=True)
        else:
            st.info("Not available.")


# ── Tab 3: Warp & Binarize ───────────────────────────────────────────────────

with tab_warp:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("Warped (color)")
        _show(result.warped, use_container_width=True)
    with col2:
        st.subheader(f"Threshold ({THRESH_MODE})")
        _show(result.warped_thresh, use_container_width=True)
    with col3:
        st.subheader("Binarized / Cleaned (model input)")
        _show(result.warped_clean, use_container_width=True)
        st.caption("This is the image cells are extracted from.")


# ── Tab 4: Cell Crops ─────────────────────────────────────────────────────────

with tab_cells:
    if result.cells is None:
        st.info("Cell extraction did not run.")
    else:
        st.caption(
            "Each cell as extracted from the binarized warp "
            f"(ink=bright, background=dark — MNIST convention). "
            f"Shape: {result.cells.shape}"
        )

        if show_raw_cells:
            for r in range(9):
                cols_ui = st.columns(9)
                for c in range(9):
                    cell = result.cells[r, c]  # (CELL_SIZE, CELL_SIZE) uint8
                    pred = int(result.predictions[r, c]) if result.predictions is not None else -1
                    conf = (
                        float(result.confidences[r, c, pred])
                        if result.confidences is not None
                        else 0.0
                    )
                    caption = f"{'_' if pred == 0 else pred} ({conf:.0%})"
                    with cols_ui[c]:
                        st.image(cell, clamp=True, use_container_width=True, caption=caption)

        st.subheader("Model input batch (81 cells tiled)")
        if result.batch is not None:
            batch_grid = np.concatenate(
                [
                    np.concatenate([result.batch[r * 9 + c, 0] for c in range(9)], axis=1)
                    for r in range(9)
                ],
                axis=0,
            )
            st.image(batch_grid, clamp=True, use_container_width=True)
            st.caption(f"Batch shape: {result.batch.shape}  dtype: {result.batch.dtype}")


# ── Tab 5: Board ─────────────────────────────────────────────────────────────

with tab_board:
    if result.predictions is None:
        st.info("Prediction did not run.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Predicted board (0 = empty)")
            st.dataframe(
                pd.DataFrame(result.predictions, columns=list(range(9))),
                use_container_width=True,
            )

        if show_confidence and result.confidences is not None:
            with col2:
                st.subheader("Prediction confidence per cell")
                conf_matrix = result.confidences[
                    np.arange(9)[:, None],
                    np.arange(9)[None, :],
                    result.predictions,
                ]  # (9, 9) confidence of winning class
                df_conf = pd.DataFrame(conf_matrix, columns=list(range(9)))
                st.dataframe(
                    df_conf.style.background_gradient(cmap="RdYlGn", vmin=0, vmax=1).format(
                        "{:.1%}"
                    ),
                    use_container_width=True,
                )
                low_conf = (conf_matrix < 0.5).sum()
                if low_conf:
                    st.warning(
                        f"{low_conf} cell(s) have confidence < 50% — predictions may be wrong."
                    )

        st.subheader("Per-class probability table")
        if result.confidences is not None:
            flat_conf = result.confidences.reshape(81, -1)
            flat_preds = result.predictions.reshape(81)
            rows_display = []
            for idx in range(81):
                r, c = divmod(idx, 9)
                pred = flat_preds[idx]
                conf = flat_conf[idx, pred]
                rows_display.append(
                    {
                        "cell": f"r{r}c{c}",
                        "pred": int(pred),
                        "conf": f"{conf:.1%}",
                        **{str(k): f"{flat_conf[idx, k]:.2f}" for k in range(flat_conf.shape[1])},
                    }
                )
            with st.expander("Show full probability table (81 cells × NUM_CLASSES)"):
                st.dataframe(pd.DataFrame(rows_display), use_container_width=True)


# ── Tab 6: Solution ───────────────────────────────────────────────────────────

with tab_solution:
    if result.solved is None:
        st.warning("No solution available. " + (result.error or ""))
    else:
        st.dataframe(
            pd.DataFrame(result.solved, columns=list(range(9))),
            use_container_width=True,
        )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Overlay on warped grid")
        if result.overlay is not None:
            _show(result.overlay, use_container_width=True)
        else:
            st.info("Not available.")

    with col2:
        st.subheader("Overlay projected onto original image")
        if result.overlay_original is not None:
            _show(result.overlay_original, use_container_width=True)
            if result.exif_orientation not in (None, 1):
                st.caption(
                    f"EXIF orientation {result.exif_orientation} un-applied before inverse warp."
                )
        else:
            st.info("Not available.")

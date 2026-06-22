# augmentation/augment_pipeline.py
# Augmentation pipeline that wraps the CV helpers from image_ops.py.
# This is the file called via tf.py_function during training.

import cv2
import numpy as np

from .image_ops import (
    add_grid_edges,
    add_crop_shift,
    add_dust,
    add_smudge,
)


# ── Low-level helpers (no dependency on image_ops) ───────────────────────────

def random_projective_transform(img):
    h, w = img.shape
    margin = np.random.uniform(1, 4)
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst = src + np.random.uniform(-margin, margin, src.shape).astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def random_morphology(img):
    kernel = np.ones((2, 2), np.uint8)
    if np.random.rand() < 0.5:
        return cv2.dilate(img, kernel, iterations=1)
    else:
        return cv2.erode(img, kernel, iterations=1)


def salt_and_pepper(img):
    mask = np.random.rand(28, 28)
    img = img.copy()
    img[mask < 0.02] = 0
    img[mask > 0.98] = 255
    return img


def cutout(img):
    img = img.copy()
    size = np.random.randint(4, 9)
    y0 = np.random.randint(0, 28 - size)
    x0 = np.random.randint(0, 28 - size)
    fill = np.random.randint(200, 240)
    img[y0:y0 + size, x0:x0 + size] = fill
    return img


# ── Main augmentation function ────────────────────────────────────────────────

def augment_numpy(img: np.ndarray) -> np.ndarray:
    """
    Full augmentation pipeline on a single (28, 28, 1) float32 image.
    Returns (28, 28, 1) float32.

    Called via tf.py_function, so img may arrive as a numpy array directly
    (after .numpy() is called on the EagerTensor by the caller).
    """
    img = img.squeeze()                           # → (28, 28)
    img_u8 = (img * 255).astype(np.uint8)

    # ── geometric ──────────────────────────────────────────
    if np.random.rand() < 0.40:
        img_u8 = add_crop_shift(img_u8)

    if np.random.rand() < 0.35:
        img_u8 = random_projective_transform(img_u8)

    if np.random.rand() < 0.30:
        angle = np.random.uniform(-15, 15)
        M = cv2.getRotationMatrix2D((14, 14), angle, 1.0)
        img_u8 = cv2.warpAffine(img_u8, M, (28, 28),
                                 borderMode=cv2.BORDER_REPLICATE)

    # ── stroke / texture ───────────────────────────────────
    if np.random.rand() < 0.30:
        img_u8 = random_morphology(img_u8)

    if np.random.rand() < 0.40:
        img_u8 = add_grid_edges(img_u8)

    if np.random.rand() < 0.25:
        img_u8 = add_dust(img_u8)

    if np.random.rand() < 0.25:
        img_u8 = add_smudge(img_u8)

    # ── noise ──────────────────────────────────────────────
    if np.random.rand() < 0.20:
        img_u8 = salt_and_pepper(img_u8)

    if np.random.rand() < 0.30:
        gaussian = np.random.normal(0, np.random.uniform(2, 8), (28, 28))
        img_u8 = np.clip(img_u8.astype(np.float32) + gaussian, 0, 255).astype(np.uint8)

    # ── occlusion ──────────────────────────────────────────
    if np.random.rand() < 0.25:
        img_u8 = cutout(img_u8)

    # ── blur ───────────────────────────────────────────────
    if np.random.rand() < 0.30:
        k = np.random.choice([3, 5])
        img_u8 = cv2.GaussianBlur(img_u8, (k, k), 0)

    # ── brightness ─────────────────────────────────────────
    if np.random.rand() < 0.40:
        delta = np.random.randint(-30, 31)
        img_u8 = np.clip(img_u8.astype(np.int16) + delta, 0, 255).astype(np.uint8)

    img_out = img_u8.astype(np.float32) / 255.0
    return img_out[..., np.newaxis]               # → (28, 28, 1)

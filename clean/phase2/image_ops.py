# image_ops.py - pure NumPy/OpenCV image helpers.

import cv2
import numpy as np


def add_grid_edges(img):
    h, w = img.shape
    color = np.random.randint(60, 180)
    thickness = np.random.choice([1, 1, 1, 2, 2, 3, 4])

    sides = []
    if np.random.rand() < 0.5:
        sides.append("left")
    if np.random.rand() < 0.5:
        sides.append("right")
    if np.random.rand() < 0.5:
        sides.append("top")
    if np.random.rand() < 0.5:
        sides.append("bottom")

    for side in sides:
        partial = np.random.rand() < 0.5
        if side in ["left", "right"]:
            y1 = np.random.randint(0, h // 2) if partial else 0
            y2 = np.random.randint(h // 2, h) if partial else h - 1
            x = 0 if side == "left" else w - 1
            cv2.line(img, (x, y1), (x, y2), color, thickness)
        else:
            x1 = np.random.randint(0, w // 2) if partial else 0
            x2 = np.random.randint(w // 2, w) if partial else w - 1
            y = 0 if side == "top" else h - 1
            cv2.line(img, (x1, y), (x2, y), color, thickness)
    return img


def zoom_out_digit(img, scale_range=(0.65, 0.95)):
    scale = np.random.uniform(*scale_range)
    new_size = int(28 * scale)
    small = cv2.resize(img, (new_size, new_size))
    canvas = np.full((28, 28), np.random.uniform(0.85, 1.0), dtype=img.dtype)
    y = (28 - new_size) // 2
    x = (28 - new_size) // 2
    canvas[y : y + new_size, x : x + new_size] = small
    return canvas


def enhance_digit(img):
    if np.random.rand() < 0.5:
        img = zoom_out_digit(img)
    img = (img * 255).astype(np.uint8)
    if np.random.rand() < 0.5:
        img = add_grid_edges(img)
    if np.random.rand() < 0.7:
        amount = np.random.randint(5, 31)
        inv = (255 - img).astype(np.int16)
        inv -= amount
        img = 255 - inv
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img.astype(np.float32) / 255.0


def create_background():
    base = np.random.randint(190, 230)
    img = np.full((28, 28), base, dtype=np.float32)
    noise = np.random.normal(0, 2.0, (28, 28))
    img += noise
    return np.clip(img, 0, 255).astype(np.uint8)


def add_dust(img):
    h, w = img.shape
    for _ in range(np.random.randint(2, 10)):
        x = np.random.randint(w)
        y = np.random.randint(h)
        img[y, x] = np.random.randint(0, 120)
    return img


def add_smudge(img):
    h, w = img.shape
    for _ in range(np.random.randint(1, 4)):
        center = (np.random.randint(w), np.random.randint(h))
        radius = np.random.randint(1, 3)
        cv2.circle(img, center, radius, np.random.randint(120, 180), -1)
    return img


def add_digit_fragment(blank, digit):
    h, w = digit.shape
    crop = digit[np.random.randint(0, h - 5) :, np.random.randint(0, w - 5) :]
    crop = cv2.resize(crop, (6, 6))
    y = np.random.choice([0, 22])
    x = np.random.choice([0, 22])
    blank[y : y + 6, x : x + 6] = np.minimum(blank[y : y + 6, x : x + 6], crop)
    return blank


def add_blur(img):
    k = np.random.choice([3, 5])
    return cv2.GaussianBlur(img, (k, k), 0)


def add_crop_shift(img):
    shift_x = np.random.randint(-4, 5)
    shift_y = np.random.randint(-4, 5)
    M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    return cv2.warpAffine(img, M, (28, 28), borderMode=cv2.BORDER_REPLICATE)


def generate_empty_cell():
    img = create_background()
    r = np.random.rand()
    if r < 0.25:
        img = add_dust(img)
        img = add_smudge(img)
    if r < 0.60:
        img = add_grid_edges(img)
    if r < 0.80:
        img = add_grid_edges(img)
    if np.random.rand() < 0.50:
        img = add_crop_shift(img)
    if np.random.rand() < 0.45:
        img = add_blur(img)
    return 255 - img


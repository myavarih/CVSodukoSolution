import cv2
import numpy as np
rng = np.random.default_rng()



def add_grid_edges(img):
    h, w = img.shape
    color = rng.integers(60, 180)
    thickness = rng.choice([1, 1, 1, 2, 2, 3, 4])

    sides = []
    if rng.random() < 0.5:
        sides.append("left")
    if rng.random() < 0.5:
        sides.append("right")
    if rng.random() < 0.5:
        sides.append("top")
    if rng.random() < 0.5:
        sides.append("bottom")

    for side in sides:
        partial = rng.random() < 0.5
        if side in ["left", "right"]:
            y1 = rng.integers(0, h // 2) if partial else 0
            y2 = rng.integers(h // 2, h) if partial else h - 1
            x = 0 if side == "left" else w - 1
            cv2.line(img, (x, y1), (x, y2), color, thickness)
        else:
            x1 = rng.integers(0, w // 2) if partial else 0
            x2 = rng.integers(w // 2, w) if partial else w - 1
            y = 0 if side == "top" else h - 1
            cv2.line(img, (x1, y), (x2, y), color, thickness)
    return img


def zoom_out_digit(img, scale_range=(0.43, 0.63)):
    scale = rng.uniform(*scale_range)
    new_size = int(28 * scale)
    small = cv2.resize(img, (new_size, new_size))
    canvas = np.full((28, 28), rng.uniform(0.0, 0.15), dtype=img.dtype)
    y = (28 - new_size) // 2
    x = (28 - new_size) // 2
    canvas[y : y + new_size, x : x + new_size] = small
    return canvas


def enhance_digit(img):
    if rng.random() < 0.5:
        img = zoom_out_digit(img)
    img = (img * 255).astype(np.uint8)
    if rng.random() < 0.5:
        img = add_grid_edges(img)
    if rng.random() < 0.7:
        amount = rng.integers(5, 31)
        inv = (255 - img).astype(np.int16)
        inv -= amount
        img = 255 - inv
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img.astype(np.float32) / 255.0


def create_background():
    base = rng.integers(190, 230)
    img = np.full((28, 28), base, dtype=np.float32)
    noise = rng.normal(0, 2.0, (28, 28))
    img += noise
    return np.clip(img, 0, 255).astype(np.uint8)


def add_dust(img):
    h, w = img.shape
    for _ in range(rng.integers(2, 10)):
        x = rng.integers(w)
        y = rng.integers(h)
        img[y, x] = rng.integers(0, 120)
    return img


def add_smudge(img):
    h, w = img.shape
    for _ in range(rng.integers(1, 4)):
        center = (rng.integers(w), rng.integers(h))
        radius = rng.integers(1, 3)
        cv2.circle(img, center, radius, rng.integers(120, 180), -1)
    return img


def add_digit_fragment(blank, digit):
    h, w = digit.shape
    crop = digit[rng.integers(0, h - 5) :, rng.integers(0, w - 5) :]
    crop = cv2.resize(crop, (6, 6))
    y = rng.choice([0, 22])
    x = rng.choice([0, 22])
    blank[y : y + 6, x : x + 6] = np.minimum(blank[y : y + 6, x : x + 6], crop)
    return blank


def add_blur(img):
    k = rng.choice([3, 5])
    return cv2.GaussianBlur(img, (k, k), 0)


def add_crop_shift(img):
    shift_x = rng.integers(-4, 5)
    shift_y = rng.integers(-4, 5)
    M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    return cv2.warpAffine(img, M, (28, 28), borderMode=cv2.BORDER_REPLICATE)


def generate_empty_cell():
    img = create_background()
    r = rng.random()
    if r < 0.25:
        img = add_dust(img)
        img = add_smudge(img)
    if r < 0.60:
        img = add_grid_edges(img)
    if r < 0.80:
        img = add_grid_edges(img)
    if rng.random() < 0.50:
        img = add_crop_shift(img)
    if rng.random() < 0.45:
        img = add_blur(img)
    return 255 - img

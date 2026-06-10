import cv2
import numpy as np
from pathlib import Path

# ==========================
# CONFIG
# ==========================

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = (
    BASE_DIR /
    "data" /
    "raw" /
    "sudoku"
)

OUTPUT_PATH = Path("phase1_outputs")
OUTPUT_PATH.mkdir(exist_ok=True)


# ==========================
# IMAGE READER (FIXED)
# ==========================

def read_image(path):
    """
    Safe image reader (fixes cv2.imread issues on Windows)
    """
    try:
        with open(path, "rb") as f:
            data = np.frombuffer(f.read(), np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except:
        return None


# ==========================
# HELPER FUNCTIONS
# ==========================

def order_points(pts):
    pts = pts.reshape(4, 2)

    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)

    top_left = pts[np.argmin(s)]
    bottom_right = pts[np.argmax(s)]
    top_right = pts[np.argmin(diff)]
    bottom_left = pts[np.argmax(diff)]

    return np.array(
        [top_left, top_right, bottom_right, bottom_left],
        dtype="float32"
    )


def find_sudoku_contour(binary):
    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    max_area = 0
    best = None

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 5000:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

        if len(approx) == 4 and area > max_area:
            best = approx
            max_area = area

    return best


def warp_board(image, contour):
    pts = order_points(contour)

    size = 450

    dst = np.array([
        [0, 0],
        [size - 1, 0],
        [size - 1, size - 1],
        [0, size - 1]
    ], dtype="float32")

    matrix = cv2.getPerspectiveTransform(pts, dst)

    warped = cv2.warpPerspective(image, matrix, (size, size))

    return warped


def split_cells(board):
    cells = []
    cell_size = board.shape[0] // 9

    for row in range(9):
        for col in range(9):

            y1 = row * cell_size
            y2 = (row + 1) * cell_size
            x1 = col * cell_size
            x2 = (col + 1) * cell_size

            cell = board[y1:y2, x1:x2]
            cells.append(cell)

    return cells


# ==========================
# LOAD IMAGES
# ==========================

image_paths = []

for ext in ["*.jpg", "*.jpeg", "*.png"]:
    image_paths.extend(DATASET_PATH.rglob(ext))

print(f"Found {len(image_paths)} images")


# ==========================
# PROCESS PIPELINE
# ==========================

for img_path in image_paths:

    print("\nProcessing:", img_path.name)

    image = read_image(str(img_path))

    if image is None:
        print("Cannot read image:", img_path)
        continue

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    thresh = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11,
        2
    )

    contour = find_sudoku_contour(thresh)

    if contour is None:
        print("Sudoku grid not found")
        continue

    warped = warp_board(gray, contour)

    warped_binary = cv2.adaptiveThreshold(
        warped,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11,
        2
    )

    cells = split_cells(warped_binary)

    image_folder = OUTPUT_PATH / img_path.stem
    image_folder.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(image_folder / "warped.png"), warped_binary)

    for idx, cell in enumerate(cells):
        cv2.imwrite(
            str(image_folder / f"cell_{idx:02d}.png"),
            cell
        )

print("\nDONE")
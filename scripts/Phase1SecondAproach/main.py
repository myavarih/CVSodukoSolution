import cv2
from config import DATASET_PATH, OUTPUT_PATH
from image_io import read_image
from preprocessing import preprocess
from contour import find_sudoku_contour
from warp import warp_board
from split import split_cells
from pathlib import Path

# load images
image_paths = []
for ext in ["*.jpg", "*.jpeg", "*.png"]:
    image_paths.extend(DATASET_PATH.rglob(ext))

print(f"Found {len(image_paths)} images")

for img_path in image_paths:

    print("\nProcessing:", img_path.name)

    image = read_image(str(img_path))

    if image is None:
        print("Cannot read image")
        continue

    # pipeline
    gray, blur, thresh = preprocess(image)

    contour = find_sudoku_contour(thresh)

    if contour is None:
        print("Sudoku grid not found")
        continue

    warped = warp_board(gray, contour)

    if warped is None:
        print("Warp failed")
        continue

    warped_binary = cv2.adaptiveThreshold(
        warped,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11,
        2
    )

    cells = split_cells(warped_binary)

    folder = OUTPUT_PATH / img_path.stem
    folder.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(folder / "warped.png"), warped_binary)

    for i, cell in enumerate(cells):
        cv2.imwrite(str(folder / f"cell_{i:02d}.png"), cell)

print("\nDONE")
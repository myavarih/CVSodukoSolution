import sys
sys.path.append("/home/emmwhy/Projects/CV_Sudoku_Solution")
from clean.phase2.hoda_loader import load_hoda
import numpy as np

images, labels = load_hoda()
mean_val = np.mean(images[0])
corners_mean = np.mean([images[0,0,0], images[0,0,-1], images[0,-1,0], images[0,-1,-1]])
print(f"Hoda mean val: {mean_val}")
print(f"Hoda corners mean (background): {corners_mean}")

from clean.phase2.kaggle_datasets_loader import load_all_kaggle_datasets
k_images, k_labels = load_all_kaggle_datasets()
k_corners_mean = np.mean([k_images[0,0,0], k_images[0,0,-1], k_images[0,-1,0], k_images[0,-1,-1]])
print(f"Kaggle corners mean (background): {k_corners_mean}")

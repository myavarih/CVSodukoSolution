import sys
import os
sys.path.append("/home/emmwhy/Projects/CV_Sudoku_Solution")

import numpy as np
import matplotlib.pyplot as plt
import cv2
from clean.phase2.image_ops import enhance_digit

# Generate some fake raw digits using OpenCV for quick visualization
raw_images = []
for i in range(25):
    img = np.zeros((28, 28), dtype=np.uint8)
    # Draw a digit
    cv2.putText(img, str(i%10), (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2)
    img = img.astype(np.float32) / 255.0
    raw_images.append(img)
raw_images = np.array(raw_images)

fig, axes = plt.subplots(5, 5, figsize=(10, 10))
fig.suptitle("Sample with New enhance_digit (Increased Zoom Out)", fontsize=16)

for i, ax in enumerate(axes.flatten()):
    if i < len(raw_images):
        # enhance_digit applies random zoom, noise, grid edges
        enhanced = enhance_digit(raw_images[i].copy())
        ax.imshow(enhanced, cmap='gray', vmin=0, vmax=1)
    ax.axis('off')

plt.tight_layout()
save_path = "/home/emmwhy/.gemini/antigravity-cli/brain/dba57d89-d6c1-417d-b496-40b805f5cf29/new_samples.png"
plt.savefig(save_path, dpi=150)
print(f"Saved to {save_path}")

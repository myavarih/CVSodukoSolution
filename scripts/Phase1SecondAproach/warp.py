import cv2
import numpy as np

def order_points(pts):
    pts = pts.reshape(4, 2)

    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)

    return np.array([
        pts[np.argmin(s)],
        pts[np.argmin(diff)],
        pts[np.argmax(s)],
        pts[np.argmax(diff)]
    ], dtype="float32")


def warp_board(image, contour):
    if contour is None:
        return None

    rect = order_points(contour)

    size = 450

    dst = np.array([
        [0, 0],
        [size - 1, 0],
        [size - 1, size - 1],
        [0, size - 1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)

    return cv2.warpPerspective(image, M, (size, size))
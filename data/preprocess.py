# data/preprocess.py
import cv2
import numpy as np

def resize_and_normalize(image, size=1024):
    """
    image: np.ndarray (H, W, 3) or (H, W)
    """
    image = cv2.resize(image, (size, size))
    image = image.astype(np.float32) / 255.0
    return image


def mask_to_bbox(mask, margin=5):
    """
    mask: (H, W), binary
    return: [x_min, y_min, x_max, y_max]
    """
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None

    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()

    x_min = max(0, x_min - margin)
    y_min = max(0, y_min - margin)
    x_max = min(mask.shape[1] - 1, x_max + margin)
    y_max = min(mask.shape[0] - 1, y_max + margin)

    return np.array([x_min, y_min, x_max, y_max], dtype=np.float32)

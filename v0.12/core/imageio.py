"""Reading images and masks."""
import os

import cv2
import numpy as np

IMAGE_TYPES = [("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("All files", "*.*")]


def _read(path: str, flags: int) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)              # works with non-ASCII paths on Windows
    img = cv2.imdecode(data, flags)
    if img is None:
        raise ValueError(f"cannot read image: {os.path.basename(path)}")
    return img


def load_image(path: str) -> np.ndarray:
    """HxWx3 uint8 RGB. Grayscale files are expanded to 3 channels; 16-bit is scaled to 8-bit."""
    img = _read(path, cv2.IMREAD_UNCHANGED)
    if img.dtype != np.uint8:
        img = img.astype(np.float32)
        lo, hi = float(img.min()), float(img.max())
        img = ((img - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_mask(path: str) -> np.ndarray:
    """HxW uint8 mask of 0/1 (any pixel > 127 in grayscale is foreground)."""
    m = _read(path, cv2.IMREAD_GRAYSCALE)
    if m.dtype != np.uint8:
        m = (m > 0).astype(np.uint8) * 255
    if m.max() == 1:                                        # masks saved as 0/1
        return m.astype(np.uint8)
    return (m > 127).astype(np.uint8)

"""Model contract. Every member's wrapper subclasses SegModel.

    load(path)                 -> None
    predict(image, clicks)     -> HxW uint8 mask of 0/1, SAME size as the input

image: HxWx3 uint8 RGB (the wrapper converts to grayscale itself if it needs to).
clicks: list of (x, y) in original image pixels. Only semi-automatic models
(needs_clicks = True) use it; fully automatic models ignore it.
"""
from typing import List, Optional, Tuple

import cv2
import numpy as np

Click = Tuple[int, int]


class SegModel:
    name: str = "model"
    framework: str = "none"        # "tensorflow" | "pytorch" | "none"
    needs_clicks: bool = False     # True -> user must click on the image before Run
    device: str = "CPU"            # shown in the status bar after load

    def load(self, path: Optional[str]) -> None:
        pass

    def predict(self, image: np.ndarray, clicks: Optional[List[Click]] = None) -> np.ndarray:
        raise NotImplementedError

    def warmup(self) -> None:
        """Called once after load (TensorFlow's first call is slow). Default: nothing."""

    # helpers for wrappers
    @staticmethod
    def to_gray(image: np.ndarray) -> np.ndarray:
        return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def check_output(mask, image: np.ndarray) -> np.ndarray:
    """Validate a model's output; returns HxW uint8 0/1 or raises ValueError."""
    m = np.asarray(mask)
    if m.ndim == 3 and m.shape[2] == 1:
        m = m[..., 0]
    if m.ndim != 2 or m.shape != image.shape[:2]:
        raise ValueError(f"expected {image.shape[1]}x{image.shape[0]} mask, got shape {m.shape}")
    return (m > 0).astype(np.uint8)

"""Dummy demo model: Otsu threshold on the grayscale image (framework "none").
Lets the GUI run end-to-end before any real model exists."""
import cv2
import numpy as np

from models.base import SegModel


class OtsuModel(SegModel):
    name = "Otsu threshold"
    framework = "none"

    def predict(self, image, clicks=None):
        g = cv2.GaussianBlur(self.to_gray(image), (5, 5), 0)
        _, m = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return m.astype(np.uint8)

"""Slot A, Task 1: semi-automatic GrowCut + rim rule (classical image processing, BRISC 2025).

The algorithm is models/brisc_growcut.py, an unchanged copy of task1_pipeline_growcut.py,
so the GUI gives the same masks as the Task 1 report. The user clicks the tumour(s) first."""
import json

import numpy as np

from models import brisc_growcut
from models.base import SegModel


class GrowCutModel(SegModel):
    name = "GrowCut + rim rule"
    framework = "none"
    needs_clicks = True

    def load(self, path):
        if path:
            with open(path, encoding="utf-8") as f:
                settings = json.load(f)
            brisc_growcut.SIZE = int(settings.get("size", brisc_growcut.SIZE))

    def predict(self, image, clicks=None):
        if not clicks:
            raise ValueError("GrowCut needs at least one click on the tumour")
        gray = self.to_gray(image)
        h, w = gray.shape
        pts = [(min(max(int(x), 0), w - 1), min(max(int(y), 0), h - 1)) for x, y in clicks]
        seg, _ = brisc_growcut.segment(gray, pts)
        return seg.astype(np.uint8)

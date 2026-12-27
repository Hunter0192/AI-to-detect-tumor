"""Segmentation metrics (slot B). Same definitions as the Task 2 report code
(Task2_Kaggle_FullSize_Check.ipynb, full_metrics / hd95), so the numbers match.

GUI difference: HD95 returns None (shown as N/A) when either mask is empty, instead of the
image diagonal / 0.0 used for averaging in the report."""
from typing import Optional

import numpy as np
from scipy import ndimage


def _as_bool(m: np.ndarray) -> np.ndarray:
    return np.asarray(m) > 0


def check_same_size(gt: np.ndarray, pred: np.ndarray) -> None:
    if gt.shape[:2] != pred.shape[:2]:
        raise ValueError(f"mask is {gt.shape[1]}x{gt.shape[0]} but prediction is {pred.shape[1]}x{pred.shape[0]}")


def dice(gt: np.ndarray, pred: np.ndarray) -> float:
    g, p = _as_bool(gt), _as_bool(pred)
    tp = (g & p).sum(); fp = (~g & p).sum(); fn = (g & ~p).sum()
    return 1.0 if 2 * tp + fp + fn == 0 else float(2 * tp / (2 * tp + fp + fn))


def iou(gt: np.ndarray, pred: np.ndarray) -> float:
    g, p = _as_bool(gt), _as_bool(pred)
    tp = (g & p).sum(); fp = (~g & p).sum(); fn = (g & ~p).sum()
    return 1.0 if tp + fp + fn == 0 else float(tp / (tp + fp + fn))


def pixel_accuracy(gt: np.ndarray, pred: np.ndarray) -> float:
    return float((_as_bool(gt) == _as_bool(pred)).mean())


def hd95(gt: np.ndarray, pred: np.ndarray) -> Optional[float]:
    """95th percentile symmetric surface distance in pixels. None if either mask is empty."""
    g, p = _as_bool(gt), _as_bool(pred)
    if not g.any() or not p.any():
        return None
    surf = lambda m: m & ~ndimage.binary_erosion(m, structure=np.ones((3, 3)), border_value=0)
    sg, sp = surf(g), surf(p)
    d = np.concatenate([ndimage.distance_transform_edt(~sg)[sp], ndimage.distance_transform_edt(~sp)[sg]])
    return float(np.percentile(d, 95))


def compute_all(gt: np.ndarray, pred: np.ndarray) -> dict:
    check_same_size(gt, pred)
    return {"dice": dice(gt, pred), "iou": iou(gt, pred),
            "pixel_acc": pixel_accuracy(gt, pred), "hd95": hd95(gt, pred)}

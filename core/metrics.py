"""Segmentation metrics (slot B). Same definitions as the Task 2 report code
(Task2_Kaggle_FullSize_Check.ipynb, full_metrics), so the numbers match."""
import numpy as np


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


def compute_all(gt: np.ndarray, pred: np.ndarray) -> dict:
    check_same_size(gt, pred)
    return {"dice": dice(gt, pred), "iou": iou(gt, pred)}

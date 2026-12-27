"""Drawing for the image panels (slot B): view cropping/zoom, boundary overlay, click markers.

Ground truth = blue #5AA9F0 solid line; prediction = orange #F5A23C dashed line.
Lines are drawn at display resolution so they stay 2 px thick at any image size or zoom."""
from dataclasses import dataclass

import cv2
import numpy as np

GT_RGB = (0x5A, 0xA9, 0xF0)
PRED_RGB = (0xF5, 0xA2, 0x3C)
CLICK_RGB = (0xFF, 0x4F, 0xD8)


@dataclass
class View:
    """Where the image sits on a canvas: display scale and top-left offset (canvas px)."""
    scale: float
    ox: float
    oy: float

    def to_image(self, cx: float, cy: float):
        return (cx - self.ox) / self.scale, (cy - self.oy) / self.scale


def fit_view(img_w: int, img_h: int, can_w: int, can_h: int, zoom: float = 1.0) -> View:
    s = min(can_w / img_w, can_h / img_h) * zoom
    return View(s, (can_w - img_w * s) / 2, (can_h - img_h * s) / 2)


def render(img: np.ndarray, view: View, can_w: int, can_h: int, interp_nearest: bool = False) -> np.ndarray:
    """The part of img visible on the canvas, resized to canvas pixels (black background)."""
    out = np.zeros((can_h, can_w, 3) if img.ndim == 3 else (can_h, can_w), np.uint8)
    h, w = img.shape[:2]
    # visible image rectangle in image coordinates
    x0, y0 = max(0.0, -view.ox / view.scale), max(0.0, -view.oy / view.scale)
    x1, y1 = min(w, (can_w - view.ox) / view.scale), min(h, (can_h - view.oy) / view.scale)
    if x1 <= x0 or y1 <= y0:
        return out
    ix0, iy0, ix1, iy1 = int(np.floor(x0)), int(np.floor(y0)), int(np.ceil(x1)), int(np.ceil(y1))
    crop = img[iy0:iy1, ix0:ix1]
    # canvas rectangle covered by the crop
    cx0, cy0 = view.ox + ix0 * view.scale, view.oy + iy0 * view.scale
    dw, dh = max(1, int(round(crop.shape[1] * view.scale))), max(1, int(round(crop.shape[0] * view.scale)))
    interp = cv2.INTER_NEAREST if interp_nearest or view.scale > 2 else (
        cv2.INTER_AREA if view.scale < 1 else cv2.INTER_LINEAR)
    disp = cv2.resize(crop, (dw, dh), interpolation=interp)
    px0, py0 = int(round(cx0)), int(round(cy0))
    sx0, sy0 = max(0, -px0), max(0, -py0)
    ex, ey = min(can_w, px0 + dw), min(can_h, py0 + dh)
    if ex > max(px0, 0) and ey > max(py0, 0):
        out[max(py0, 0):ey, max(px0, 0):ex] = disp[sy0:sy0 + ey - max(py0, 0), sx0:sx0 + ex - max(px0, 0)]
    return out


def _contours(mask_disp: np.ndarray):
    cs, _ = cv2.findContours((mask_disp > 0).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return cs


def draw_dashed(canvas: np.ndarray, contours, color, thickness=2, dash=8, gap=6) -> None:
    period = dash + gap
    for c in contours:
        pts = c[:, 0, :]
        if len(pts) < 2:
            continue
        pts = np.vstack([pts, pts[:1]])
        run = 0.0
        for a, b in zip(pts[:-1], pts[1:]):
            seg = float(np.hypot(*(b - a)))
            if run % period < dash:
                cv2.line(canvas, tuple(int(v) for v in a), tuple(int(v) for v in b), color, thickness, cv2.LINE_AA)
            run += seg


def boundary_overlay(base: np.ndarray, gt_disp=None, pred_disp=None, opacity: float = 1.0,
                     fill: bool = True) -> np.ndarray:
    """base: canvas-sized RGB. gt_disp / pred_disp: canvas-sized masks or None.
    opacity 0..1 controls lines and a light fill of each region."""
    out = base.astype(np.float32)
    layer = base.copy()
    if fill:
        for m, col in ((gt_disp, GT_RGB), (pred_disp, PRED_RGB)):
            if m is not None:
                region = m > 0
                out[region] = out[region] * (1 - 0.18 * opacity) + np.array(col, np.float32) * 0.18 * opacity
    if gt_disp is not None:
        cv2.drawContours(layer, _contours(gt_disp), -1, GT_RGB, 2, cv2.LINE_AA)
    if pred_disp is not None:
        draw_dashed(layer, _contours(pred_disp), PRED_RGB, 2)
    drawn = np.any(layer != base, axis=2)
    out[drawn] = out[drawn] * (1 - opacity) + layer[drawn].astype(np.float32) * opacity
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_clicks(canvas: np.ndarray, clicks, view: View) -> np.ndarray:
    out = canvas.copy()
    for i, (x, y) in enumerate(clicks, 1):
        cx, cy = int(round(view.ox + (x + 0.5) * view.scale)), int(round(view.oy + (y + 0.5) * view.scale))
        cv2.drawMarker(out, (cx, cy), (0, 0, 0), cv2.MARKER_CROSS, 18, 4)
        cv2.drawMarker(out, (cx, cy), CLICK_RGB, cv2.MARKER_CROSS, 16, 2)
        cv2.putText(out, str(i), (cx + 7, cy - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, str(i), (cx + 7, cy - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, CLICK_RGB, 1, cv2.LINE_AA)
    return out

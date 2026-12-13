"""Drawing for the image panels: fitting an image into a panel, click markers."""
from dataclasses import dataclass

import cv2
import numpy as np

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


def draw_clicks(canvas: np.ndarray, clicks, view: View) -> np.ndarray:
    out = canvas.copy()
    for i, (x, y) in enumerate(clicks, 1):
        cx, cy = int(round(view.ox + (x + 0.5) * view.scale)), int(round(view.oy + (y + 0.5) * view.scale))
        cv2.drawMarker(out, (cx, cy), (0, 0, 0), cv2.MARKER_CROSS, 18, 4)
        cv2.drawMarker(out, (cx, cy), CLICK_RGB, cv2.MARKER_CROSS, 16, 2)
        cv2.putText(out, str(i), (cx + 7, cy - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, str(i), (cx + 7, cy - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, CLICK_RGB, 1, cv2.LINE_AA)
    return out

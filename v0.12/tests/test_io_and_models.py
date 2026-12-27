import importlib.util

import cv2
import numpy as np
import pytest

from core.imageio import load_image, load_mask
from models.base import check_output
from models.dummy_otsu import OtsuModel
from models.member_a_task1 import GrowCutModel


def write_png(path, arr):
    ok, buf = cv2.imencode(".png", arr)
    buf.tofile(str(path))


def test_grayscale_and_colour_both_become_rgb(tmp_path):
    write_png(tmp_path / "g.png", np.full((20, 30), 100, np.uint8))
    write_png(tmp_path / "c.png", np.full((20, 30, 3), 100, np.uint8))
    write_png(tmp_path / "a.png", np.full((20, 30, 4), 100, np.uint8))
    for n in ("g.png", "c.png", "a.png"):
        img = load_image(str(tmp_path / n))
        assert img.shape == (20, 30, 3) and img.dtype == np.uint8


def test_mask_binarised(tmp_path):
    m = np.zeros((10, 10), np.uint8); m[2:5, 2:5] = 255
    write_png(tmp_path / "m.png", m)
    out = load_mask(str(tmp_path / "m.png"))
    assert set(np.unique(out)) == {0, 1} and out.sum() == 9


def phantom(h=200, w=240):
    """Dark 'head' with a bright disc 'tumour'."""
    img = np.full((h, w), 20, np.uint8)
    cv2.ellipse(img, (w // 2, h // 2), (100, 85), 0, 0, 360, 90, -1)
    cv2.circle(img, (140, 90), 18, 200, -1)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)


def test_otsu_returns_same_size_mask():
    img = phantom()
    m = OtsuModel().predict(img)
    assert m.shape == img.shape[:2] and set(np.unique(m)) <= {0, 1}


def test_growcut_needs_clicks():
    with pytest.raises(ValueError):
        GrowCutModel().predict(phantom(), [])


def test_growcut_segments_clicked_disc():
    img = phantom()
    m = GrowCutModel()
    m.load(None)
    pred = m.predict(img, [(140, 90)])
    truth = np.zeros(img.shape[:2], np.uint8); cv2.circle(truth, (140, 90), 18, 1, -1)
    assert pred.shape == truth.shape
    dice = 2 * (pred & truth).sum() / (pred.sum() + truth.sum())
    assert dice > 0.7


def test_check_output_rejects_wrong_size():
    with pytest.raises(ValueError):
        check_output(np.zeros((5, 5)), np.zeros((6, 6, 3), np.uint8))


@pytest.mark.skipif(importlib.util.find_spec("tensorflow") is None, reason="tensorflow not installed")
def test_task2_model_loads_and_predicts():
    from core.registry import Registry
    reg = Registry()
    m = reg.load(next(e for e in reg.entries if e.id == "A-t2-lka-gab-unet"))
    img = phantom()
    assert m.predict(img).shape == img.shape[:2]


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch not installed")
def test_pytorch_model_loads_and_predicts():
    from core.registry import Registry
    reg = Registry()
    m = reg.load(next(e for e in reg.entries if e.id == "D-t2-globalcontext"))
    img = phantom()
    out = m.predict(img)
    assert out.shape == img.shape[:2] and set(np.unique(out)) <= {0, 1}

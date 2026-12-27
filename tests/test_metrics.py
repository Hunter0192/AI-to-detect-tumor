import numpy as np
import pytest

from core import metrics as M


def square(h=64, w=64, y0=16, x0=16, s=20):
    m = np.zeros((h, w), np.uint8)
    m[y0:y0 + s, x0:x0 + s] = 1
    return m


def test_perfect_match():
    m = square()
    r = M.compute_all(m, m)
    assert r["dice"] == 1.0 and r["iou"] == 1.0 and r["pixel_acc"] == 1.0 and r["hd95"] == 0.0


def test_no_overlap():
    a, b = square(x0=0, y0=0, s=10), square(x0=40, y0=40, s=10)
    r = M.compute_all(a, b)
    assert r["dice"] == 0.0 and r["iou"] == 0.0 and r["hd95"] > 40


def test_known_values():
    a = np.zeros((10, 10), np.uint8); a[:, :4] = 1      # 40 px
    b = np.zeros((10, 10), np.uint8); b[:, 2:6] = 1     # 40 px, overlap 20
    assert M.dice(a, b) == pytest.approx(0.5)
    assert M.iou(a, b) == pytest.approx(20 / 60)
    assert M.pixel_accuracy(a, b) == pytest.approx(0.6)


@pytest.mark.parametrize("gt_empty,pred_empty", [(True, False), (False, True), (True, True)])
def test_hd95_na_when_a_mask_is_empty(gt_empty, pred_empty):
    e = np.zeros((32, 32), np.uint8)
    gt = e if gt_empty else square(32, 32, 5, 5, 10)
    pr = e if pred_empty else square(32, 32, 5, 5, 10)
    assert M.hd95(gt, pr) is None
    M.compute_all(gt, pr)                                 # must not crash


def test_size_mismatch_is_reported():
    with pytest.raises(ValueError):
        M.compute_all(np.zeros((10, 10)), np.zeros((12, 10)))


def test_accepts_255_masks():
    m = square() * 255
    assert M.dice(m, square()) == 1.0

# MVI Task 3 GUI · v0.13 — Dice + IoU

**Stage 2 · results — Jamal (B)** · builds on [v0.12](../v0.12)

## What it adds
- `core/metrics.py`: Dice and IoU with the same definitions as the Task 2 report code.
- Metric cards under the panels; values update after Run, and when a mask is opened after Run.
- Note line: "Load a ground-truth mask to see the metrics." / "Run segmentation to see the metrics."
- `tests/test_metrics.py`.

## How to use it
- Open an image and its mask, Run.

## Done when
Both numbers appear after Run.

## Known issues / not yet
- Metrics are computed at the original image size; the Task 2 report used 256×256, so numbers can differ slightly.

## Files changed since v0.12
- added: `core/metrics.py`
- added: `gui/metrics_panel.py`
- added: `tests/test_metrics.py`
- changed: `gui/main_window.py`

## Run
From this folder (uses the shared virtual environment in `task3_gui\.venv`):

```powershell
cd "D:\MVI Project\task3_gui\v0.13"
..\.venv\Scripts\python app.py
```

Tests:

```powershell
..\.venv\Scripts\python -m pytest -q
```

## Screenshot

![screenshot](screenshot.png)

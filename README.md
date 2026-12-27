# MVI Task 3 GUI · v0.14 — Pixel accuracy + HD95

**Stage 2 · results — Jamal (B)** · builds on [v0.13](../v0.13)

## What it adds
- Pixel accuracy and HD95 (95th percentile symmetric surface distance, in pixels, needs scipy).
- HD95 is labelled "pixels"; N/A is shown when a mask is missing or empty (HD95 is undefined then).

## How to use it
- Same as v0.13; try an empty mask to see HD95 = N/A.

## Done when
All four numbers show; HD95 is labelled in px; N/A shows when a mask is empty or missing.

## Known issues / not yet
- None known.

## Files changed since v0.13
- changed: `core/metrics.py`
- changed: `gui/metrics_panel.py`
- changed: `tests/test_metrics.py`

## Run
From this folder (uses the shared virtual environment in `task3_gui\.venv`):

```powershell
cd "D:\MVI Project\task3_gui\v0.14"
..\.venv\Scripts\python app.py
```

Tests:

```powershell
..\.venv\Scripts\python -m pytest -q
```

## Screenshot

![screenshot](screenshot.png)

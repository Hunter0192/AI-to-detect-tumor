# MVI Task 3 GUI · v0.16 — Metric tooltips

**Stage 2 · results — Jamal (B)** · builds on [v0.15](../v0.15)

## What it adds
- An (i) button on every metric card. Hover shows a plain-language explanation using the current value, e.g. "Dice 0.87 ≈ 87% overlap between the prediction and the ground truth."; click pins it.
- Before Run the tooltip explains why the value is N/A.

## How to use it
- Hover the (i) next to each metric.

## Done when
Hovering the (i) icon shows a plain explanation.

## Known issues / not yet
- None known.

## Files changed since v0.15
- changed: `gui/metrics_panel.py`
- changed: `gui/widgets.py`

## Run
From this folder (uses the shared virtual environment in `task3_gui\.venv`):

```powershell
cd "D:\MVI Project\task3_gui\v0.16"
..\.venv\Scripts\python app.py
```

Tests:

```powershell
..\.venv\Scripts\python -m pytest -q
```

## Screenshot

![screenshot](screenshot.png)

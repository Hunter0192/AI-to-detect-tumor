# MVI Task 3 GUI · v0.12 — Boundary overlay

**Stage 2 · results — Jamal (B)** · builds on [v0.11](../v0.11)

## What it adds
- The Prediction panel becomes "Prediction + boundaries": the original image with the ground-truth outline (blue #5AA9F0, solid) and prediction outline (orange #F5A23C, dashed), plus a light fill.
- Lines are drawn at display resolution, so they stay 2 px thick at any image size.
- Legend strip under the panels (colour + line style + text, never colour alone).

## How to use it
- Load a model, open an image and its mask, Run.

## Done when
Ground-truth outline (blue, solid) and prediction outline (orange, dashed) are drawn over the original image.

## Known issues / not yet
- Opening a non-image file (e.g. .txt) only prints a traceback in the console; the clear message comes in v0.23.
- If the mask size differs from the image, the ground-truth outline is not drawn.

## Files changed since v0.11
- changed: `core/overlay.py`
- changed: `gui/main_window.py`

## Run
From this folder (uses the shared virtual environment in `task3_gui\.venv`):

```powershell
cd "D:\MVI Project\task3_gui\v0.12"
..\.venv\Scripts\python app.py
```

Tests:

```powershell
..\.venv\Scripts\python -m pytest -q
```

## Screenshot

![screenshot](screenshot.png)

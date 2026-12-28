# MVI Task 3 GUI · v0.17 — Zoom

**Stage 2 · results — Jamal (B)** · builds on [v0.16](../v0.16)

## What it adds
- Zoom − / + buttons (50 % … 400 %) and the mouse wheel zoom all three panels together, centred.
- Click mapping uses the same view, so Task 1 clicks still land on the right pixel when zoomed.

## How to use it
- Zoom in, then click the tumour with GrowCut: the markers stay on the clicked pixel.

## Done when
+/− buttons zoom the image panels, and Task 1 clicks still land on the right pixels when zoomed.

## Known issues / not yet
- Zoom keeps the image centred; there is no panning.

## Files changed since v0.16
- changed: `gui/main_window.py`
- changed: `gui/panels.py`

## Run
From this folder (uses the shared virtual environment in `task3_gui\.venv`):

```powershell
cd "D:\MVI Project\task3_gui\v0.17"
..\.venv\Scripts\python app.py
```

Tests:

```powershell
..\.venv\Scripts\python -m pytest -q
```

## Screenshot

![screenshot](screenshot.png)

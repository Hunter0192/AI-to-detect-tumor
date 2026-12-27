# MVI Task 3 GUI · v0.15 — Opacity slider + contour switches

**Stage 2 · results — Jamal (B)** · builds on [v0.14](../v0.14)

## What it adds
- Overlay opacity slider (0–100 %, default 85 %) fades the outlines and fill.
- "Show ground truth" and "Show prediction" switches next to their legend entries.

## How to use it
- After Run, drag the slider and toggle the switches.

## Done when
The slider fades the overlay; each outline can be hidden separately.

## Known issues / not yet
- None known.

## Files changed since v0.14
- changed: `gui/main_window.py`

## Run
From this folder (uses the shared virtual environment in `task3_gui\.venv`):

```powershell
cd "D:\MVI Project\task3_gui\v0.15"
..\.venv\Scripts\python app.py
```

Tests:

```powershell
..\.venv\Scripts\python -m pytest -q
```

## Screenshot

![screenshot](screenshot.png)

# MVI Task 3 GUI · v0.21 — Text size

**Stage 3 · Arabic and inclusivity — Ahmed (C)** · builds on [v0.20](../v0.20)

## What it adds
- Text size A− / A+ in the top bar: 4 steps (90 %, 100 %, 115 %, 130 %). All widgets share font objects, and the window is rebuilt so long texts re-wrap.

## How to use it
- Click A+ three times, in English and in Arabic.

## Done when
A−/A+ changes font size and the layout still fits at the largest size, in both languages.

## Known issues / not yet
- Long model names are cut off in the dropdown at large text sizes (the list itself shows them in full).
- Arabic strings checked by Ahmed (native speaker), 30 Dec 2026.

## Files changed since v0.20
- changed: `gui/main_window.py`
- changed: `gui/theme.py`
- changed: `i18n/ar.json`
- changed: `i18n/en.json`

## Run
From the repository folder:

```powershell
python -m pip install -r requirements.txt
python app.py
```

Tests:

```powershell
python -m pytest -q
```

## Screenshot

![screenshot](screenshot.png)

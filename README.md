# MVI Task 3 GUI · v0.20 — Translate everything else

**Stage 3 · Arabic and inclusivity — Ahmed (C)** · builds on [v0.19](../v0.19)

## What it adds
- Arabic for every status message, error message, metric note, tooltip and panel hint.
- Numbers, file names, model names and units stay left-to-right inside Arabic text.
- Test: both languages have exactly the same keys and the same {placeholders}.

## How to use it
- Switch to Arabic, then load a model, open files, Run, hover the (i) buttons, trigger a warning.

## Done when
Status messages, errors and tooltips also switch language; numbers, file names and px stay LTR.

## Known issues / not yet
- Arabic strings checked by Ahmed (native speaker), 30 Dec 2026.

## Files changed since v0.19
- changed: `i18n/ar.json`
- changed: `tests/test_i18n.py`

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

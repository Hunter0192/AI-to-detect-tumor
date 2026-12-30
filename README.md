# MVI Task 3 GUI · v0.18 — Arabic text test

**Stage 3 · Arabic and inclusivity — Ahmed (C)** · builds on [v0.17](../v0.17)

## What it adds
- `core/i18n.py: shape_rtl()` makes Arabic display correctly in Tk. On Windows, Tk already joins and reorders Arabic, so each line is wrapped in RLE … PDF; on Linux it uses `arabic-reshaper` + `python-bidi`. Measurements in `docs/arabic_rendering.md`. Override with `MVI_ARABIC_MODE=native|reshape`.
- Test window: `tools/arabic_test.py` shows the design's Arabic strings raw and through `shape_rtl`, in Segoe UI (has Arabic glyphs).
- `arabic-reshaper` and `python-bidi` added to requirements.txt; wrapped labels shape each line after wrapping.

## How to use it
- `python tools\arabic_test.py` and compare the two columns.

## Done when
A test label shows Arabic correctly: letters joined, words in the right order, using a font with Arabic characters.

## Notes
- On Windows the reshape → get_display route reversed Arabic digits, so Windows uses the system text engine instead (see docs/arabic_rendering.md).
- The sample text still says "الورم"; the app strings were changed to "المنطقة المطلوبة" in v0.19.

## Known issues / not yet
- The app itself is still English-only; the DEV mirror switch is still there.

## Files changed since v0.17
- added: `core/i18n.py`
- added: `docs/`
- added: `tests/test_i18n.py`
- added: `tools/`
- changed: `gui/widgets.py`
- changed: `requirements.txt`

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

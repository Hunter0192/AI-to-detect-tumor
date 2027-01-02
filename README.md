# MVI Task 3 GUI · v0.19 — Language switch for buttons and labels

**Stage 3 · Arabic and inclusivity — Ahmed (C)** · builds on [v0.18](../v0.18)

## What it adds
- `i18n/en.json` + `i18n/ar.json` and `I18n.t("key")`; every button and label goes through `t()`.
- English | العربية switch in the top bar (or `app.py --lang ar`). Arabic turns on the mirrored layout from v0.3, English turns it off. The DEV switch is removed.
- The modality chip has an Arabic text too (`modality_ar` in `config/team.json`).
- Missing Arabic keys fall back to English.

## How to use it
- Click العربية, then English.

## Done when
The EN/AR switch changes every button and label, and mirrors the layout in Arabic.

## Known issues / not yet
- Status messages, error messages, tooltips and metric notes are still English in Arabic mode (v0.20).
- Arabic strings checked by Ahmed (native speaker), 30 Dec 2026.

## Files changed since v0.18
- added: `i18n/`
- changed: `app.py`
- changed: `config/team.json`
- changed: `core/i18n.py`
- changed: `core/registry.py`
- changed: `gui/main_window.py`
- changed: `gui/metrics_panel.py`
- changed: `gui/panels.py`
- changed: `tests/test_i18n.py`
- removed: `tools/`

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

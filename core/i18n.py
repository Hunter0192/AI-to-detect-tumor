"""Arabic display test (slot C). shape_rtl(text) returns display-ready right-to-left text.
The translation system (t("key"), English/Arabic string files) comes in the next version.

Arabic display depends on the OS (measured 2026-12-11, see docs/arabic_rendering.md):
- Windows: Tk draws through the system text engine, which already joins Arabic letters and
  reorders right-to-left runs, but lays out each line left-to-right. So each line is kept in
  normal (logical) order and wrapped in RLE ... PDF (U+202B ... U+202C) to make it a
  right-to-left paragraph. reshape -> get_display here reverses Arabic digits a second time.
- Other systems (Linux X11 Tk has no shaping or bidi): reshape (arabic-reshaper) and
  reorder (python-bidi get_display) before display.
"auto" picks per OS. Override with the environment variable MVI_ARABIC_MODE=native|reshape.
File names, model names and numbers inside a string stay left-to-right in both modes."""
import os
import sys

try:
    import arabic_reshaper
    try:
        from bidi import get_display              # python-bidi >= 0.5
    except ImportError:                           # older python-bidi
        from bidi.algorithm import get_display
    _SHAPER = arabic_reshaper.ArabicReshaper(configuration={"delete_harakat": False})
except ImportError:                               # app still runs; Arabic may look unjoined
    _SHAPER, get_display = None, None


def _default_mode() -> str:
    mode = os.environ.get("MVI_ARABIC_MODE", "auto").lower()
    if mode in ("native", "reshape"):
        return mode
    return "native" if sys.platform in ("win32", "darwin") else "reshape"


ARABIC_MODE = _default_mode()


def reshape_and_reorder(text: str) -> str:
    """Arabic shaping + visual reordering, line by line (for Tk builds without bidi)."""
    if _SHAPER is None or not any("؀" <= ch <= "ۿ" for ch in text):
        return text
    return "\n".join(get_display(_SHAPER.reshape(line), base_dir="R") for line in text.split("\n"))


RLE, PDF = "‫", "‬"


def embed_rtl(text: str) -> str:
    """Mark every line as a right-to-left paragraph (for engines that do their own shaping)."""
    return "\n".join(RLE + line + PDF if line else line for line in text.split("\n"))


def shape_rtl(text: str) -> str:
    """Display-ready right-to-left text for this OS. Safe to call on any text."""
    return embed_rtl(text) if ARABIC_MODE == "native" else reshape_and_reorder(text)


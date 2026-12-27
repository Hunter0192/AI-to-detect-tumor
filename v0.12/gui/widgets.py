"""Small reusable widgets: right-to-left-safe wrapping labels, chips."""
import customtkinter as ctk

from gui import theme


def _scaling(widget) -> float:
    try:
        return ctk.ScalingTracker.get_widget_scaling(widget)
    except Exception:
        return 1.0


def wrap_lines(text: str, font, width_px: int) -> list:
    """Greedy word wrap, measured with the label's font."""
    lines = []
    for para in text.split("\n"):
        cur = ""
        for word in para.split(" "):
            cand = word if not cur else cur + " " + word
            if cur and font.measure(cand) > width_px:
                lines.append(cur)
                cur = word
            else:
                cur = cand
        lines.append(cur)
    return lines


def elide_middle(text: str, font, width_px: int) -> str:
    """Shorten text with … in the middle so it fits width_px (keeps the file extension visible)."""
    if font.measure(text) <= width_px:
        return text
    keep_end = 10
    head, tail = text[:-keep_end], text[-keep_end:]
    while head and font.measure(head + "…" + tail) > width_px:
        head = head[:-1]
    return head + "…" + tail


class WrapLabel(ctk.CTkLabel):
    """Label that wraps text itself, left- or right-aligned."""

    def __init__(self, master, text="", wrap=260, rtl=False, font=None, **kw):
        self._logical, self._wrap, self._rtl, self._font_obj = text, wrap, rtl, font
        kw.setdefault("anchor", "e" if rtl else "w")
        kw.setdefault("justify", "right" if rtl else "left")
        super().__init__(master, text="", font=font, **kw)   # font must be a CTkFont (has .measure)
        self.set_text(text)

    def set_text(self, text: str, rtl: bool = None):
        if rtl is not None:
            self._rtl = rtl
        self._logical = text or ""
        self._render()

    def _render(self):
        if not self._logical:
            self.configure(text="")
            return
        # CTkFont.measure() returns unscaled (logical) pixels, same unit as self._wrap
        lines = wrap_lines(self._logical, self._font_obj, int(self._wrap))
        text = "\n".join(lines)
        self.configure(text=text)

    def rewrap(self):
        self._render()


class Chip(ctk.CTkLabel):
    def __init__(self, master, text, font, fg=theme.CHIP, **kw):
        super().__init__(master, text=text, font=font, fg_color=fg, corner_radius=10,
                         text_color=theme.TEXT, height=22, padx=8, **kw)


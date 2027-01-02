"""Small reusable widgets: right-to-left-safe wrapping labels, chips, tooltip popups."""
import customtkinter as ctk

from core.i18n import shape_rtl
from gui import theme


def _scaling(widget) -> float:
    try:
        return ctk.ScalingTracker.get_widget_scaling(widget)
    except Exception:
        return 1.0


def wrap_lines(text: str, font, width_px: int) -> list:
    """Greedy word wrap in LOGICAL order (before bidi reordering), measured on shaped text.
    Wrapping must happen before reordering, otherwise Tk wraps reversed Arabic lines in the wrong order."""
    lines = []
    for para in text.split("\n"):
        cur = ""
        for word in para.split(" "):
            cand = word if not cur else cur + " " + word
            if cur and font.measure(shape_rtl(cand)) > width_px:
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
    """Label that wraps text itself, then shapes/reorders each line for Arabic."""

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
        self.configure(text=shape_rtl(text) if self._rtl else text)

    def rewrap(self):
        self._render()


class Chip(ctk.CTkLabel):
    def __init__(self, master, text, font, fg=theme.CHIP, **kw):
        super().__init__(master, text=text, font=font, fg_color=fg, corner_radius=10,
                         text_color=theme.TEXT, height=22, padx=8, **kw)


class Tooltip:
    """Popup with plain-language text next to a widget. toggle() pins/unpins it."""

    def __init__(self, anchor_widget, get_text, font, rtl_getter):
        self.w, self.get_text, self.font, self.rtl = anchor_widget, get_text, font, rtl_getter
        self.top = None

    def show(self):
        self.hide()
        top = ctk.CTkToplevel(self.w)
        top.overrideredirect(True)
        top.attributes("-topmost", True)
        frame = ctk.CTkFrame(top, fg_color=theme.PANEL_2, border_color=theme.GT, border_width=1, corner_radius=6)
        frame.pack(fill="both", expand=True)
        lbl = WrapLabel(frame, text=self.get_text(), wrap=300, rtl=self.rtl(), font=self.font, text_color=theme.TEXT)
        lbl.pack(padx=12, pady=10)
        top.update_idletasks()
        x = self.w.winfo_rootx() - (top.winfo_reqwidth() - self.w.winfo_width() if self.rtl() else 0)
        y = self.w.winfo_rooty() - top.winfo_reqheight() - 6
        if y < 0:
            y = self.w.winfo_rooty() + self.w.winfo_height() + 6
        top.geometry(f"+{max(0, x)}+{y}")
        top.bind("<Button-1>", lambda e: self.hide())
        self.top = top

    def hide(self):
        if self.top is not None:
            try:
                self.top.destroy()
            except Exception:
                pass
            self.top = None

    def toggle(self):
        self.hide() if self.top is not None else self.show()

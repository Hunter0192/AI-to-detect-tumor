"""Image panels (slot A): title + canvas. The app gives each panel a render function;
the panel calls it with the canvas size whenever it needs redrawing."""
import tkinter as tk

import customtkinter as ctk
import numpy as np
from PIL import Image, ImageTk

from core.i18n import shape_rtl
from gui import theme
from gui.widgets import wrap_lines


def hint_text(text, font, width_px, rtl):
    """Wrap first, then shape each line. If Tk wraps shaped Arabic itself, only the first line stays
    right-to-left and the full stop of the last line jumps to the wrong side."""
    text = "\n".join(wrap_lines(text, font, width_px))
    return shape_rtl(text) if rtl else text


class ImagePanel(ctk.CTkFrame):
    """render_fn(width, height) -> (rgb array or None, View or None, hint text or "").
    The hint is plain text; the panel wraps it and makes it display-ready."""

    def __init__(self, master, title, render_fn, fonts, rtl=False, on_left=None, on_right=None, on_wheel=None):
        super().__init__(master, fg_color=theme.PANEL, corner_radius=8)
        self.render_fn, self.view = render_fn, None
        self.on_left, self.on_right, self.on_wheel = on_left, on_right, on_wheel
        self.fonts, self.rtl = fonts, rtl
        self.title = ctk.CTkLabel(self, text=title, font=fonts["section"], text_color=theme.TEXT,
                                  anchor="e" if rtl else "w")
        self.title.pack(fill="x", padx=10, pady=(6, 4))
        self.canvas = tk.Canvas(self, bg=theme.CANVAS, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        self._photo, self._pending, self._size = None, None, (0, 0)
        self.canvas.bind("<Configure>", self._on_resize)
        self.canvas.bind("<Button-1>", lambda e: self._click(e, self.on_left))
        self.canvas.bind("<Button-3>", lambda e: self._click(e, self.on_right))
        self.canvas.bind("<MouseWheel>", lambda e: self.on_wheel and self.on_wheel(1 if e.delta > 0 else -1))

    def set_cursor(self, cursor: str):
        self.canvas.configure(cursor=cursor)

    def _click(self, e, cb):
        if cb and self.view is not None:
            cb(*self.view.to_image(e.x, e.y))

    def _on_resize(self, e):
        if (e.width, e.height) != self._size:
            self._size = (e.width, e.height)
            self.refresh()

    def refresh(self):
        """Debounced redraw."""
        if self._pending is None:
            self._pending = self.after(15, self._redraw)

    def _redraw(self):
        self._pending = None
        w, h = max(self.canvas.winfo_width(), 2), max(self.canvas.winfo_height(), 2)
        rgb, self.view, hint = self.render_fn(w, h)
        self.canvas.delete("all")
        if rgb is not None:
            self._photo = ImageTk.PhotoImage(Image.fromarray(np.ascontiguousarray(rgb)))
            self.canvas.create_image(0, 0, image=self._photo, anchor="nw")
        if hint:
            on_image = rgb is not None
            text = self.canvas.create_text(w // 2, h - 8 if on_image else h // 2, anchor="s" if on_image else "center",
                                           text=hint_text(hint, self.fonts["small"], max(w - 20, 50), self.rtl),
                                           fill=theme.TEXT_2, font=self.fonts["small"], justify="center")
            if on_image:                            # dark strip behind the text, as high as its one or two lines
                top = self.canvas.bbox(text)[1]
                strip = self.canvas.create_rectangle(0, top - 4, w, h - 4, fill="#000000", stipple="gray50", outline="")
                self.canvas.tag_lower(strip, text)

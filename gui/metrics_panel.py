"""Metric cards (slot B): Dice, IoU, Pixel accuracy, HD95 (pixels), each with an (i) tooltip."""
import customtkinter as ctk

from gui import theme
from gui.widgets import WrapLabel

METRICS = ("dice", "iou", "pixel_acc", "hd95")
NAMES = {"dice": "Dice", "iou": "IoU", "pixel_acc": "Pixel accuracy", "hd95": "HD95"}


class MetricCard(ctk.CTkFrame):
    def __init__(self, master, app, key):
        super().__init__(master, fg_color=theme.PANEL, corner_radius=8)
        self.app, self.key = app, key
        f, rtl = app.fonts, app.rtl
        side_a = "right" if rtl else "left"
        top = ctk.CTkFrame(self, fg_color="transparent")
        top.pack(fill="x", padx=10, pady=(8, 0))
        ctk.CTkLabel(top, text=NAMES[key], font=f["metric_name"], text_color=theme.TEXT_2).pack(side=side_a)
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(fill="x", padx=10, pady=(0, 8))
        self.value = ctk.CTkLabel(row, text="N/A", font=f["metric"], text_color=theme.TEXT)
        self.value.pack(side=side_a)
        self.unit = ctk.CTkLabel(row, text="pixels" if key == "hd95" else "", font=f["small"],
                                 text_color=theme.TEXT_2)
        self.unit.pack(side=side_a, padx=6, pady=(10, 0))

    def raw_value(self):
        m = self.app.metrics
        return None if m is None else m.get(self.key)

    def update_value(self):
        v = self.raw_value()
        if v is None:
            self.value.configure(text="N/A", text_color=theme.TEXT_2)
        else:
            self.value.configure(text=f"{v:.2f}" if self.key == "hd95" else f"{v:.3f}", text_color=theme.TEXT)


class MetricsRow(ctk.CTkFrame):
    def __init__(self, master, app):
        super().__init__(master, fg_color="transparent")
        self.app = app
        cards = ctk.CTkFrame(self, fg_color="transparent")
        cards.pack(fill="x")
        keys = list(reversed(METRICS)) if app.rtl else list(METRICS)
        self.cards = {}
        for i, k in enumerate(keys):
            cards.grid_columnconfigure(i, weight=1, uniform="m")
            c = MetricCard(cards, app, k)
            c.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 4, 0 if i == len(keys) - 1 else 4))
            self.cards[k] = c
        self.note = WrapLabel(self, text="", wrap=900, rtl=app.rtl, font=app.fonts["small"],
                              text_color=theme.TEXT_2)
        self.note.pack(fill="x", pady=(4, 0))

    def update_values(self):
        for c in self.cards.values():
            c.update_value()
        self.note.set_text(self.app.metrics_note())

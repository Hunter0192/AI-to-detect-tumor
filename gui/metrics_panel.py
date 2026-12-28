"""Metric cards (slot B): Dice, IoU, Pixel accuracy, HD95 (pixels), each with an (i) tooltip."""
import customtkinter as ctk

from gui import theme
from gui.widgets import Tooltip, WrapLabel

METRICS = ("dice", "iou", "pixel_acc", "hd95")
NAMES = {"dice": "Dice", "iou": "IoU", "pixel_acc": "Pixel accuracy", "hd95": "HD95"}
TIPS = {
    "dice": "Dice {v} ≈ {p}% overlap between the prediction and the ground truth. 1 = perfect, 0 = no overlap.",
    "iou": "IoU {v}: the shared area divided by the combined area of prediction and ground truth. 1 = perfect. "
           "It is always lower than or equal to Dice.",
    "pixel_acc": "Pixel accuracy {v}: {p}% of all pixels got the right label. It can look high even when the "
                 "tumour is missed, because most pixels are background.",
    "hd95": "HD95 {v} pixels: 95% of the boundary points of one mask are within this distance of the other mask's "
            "boundary. Lower is better; 0 = boundaries match.",
}


class MetricCard(ctk.CTkFrame):
    def __init__(self, master, app, key):
        super().__init__(master, fg_color=theme.PANEL, corner_radius=8)
        self.app, self.key = app, key
        f, rtl = app.fonts, app.rtl
        side_a, side_b = ("right", "left") if rtl else ("left", "right")
        top = ctk.CTkFrame(self, fg_color="transparent")
        top.pack(fill="x", padx=10, pady=(8, 0))
        ctk.CTkLabel(top, text=NAMES[key], font=f["metric_name"], text_color=theme.TEXT_2).pack(side=side_a)
        self.info_btn = ctk.CTkButton(top, text="i", width=24, height=24, corner_radius=12, font=f["small"],
                                      fg_color=theme.CHIP, hover_color=theme.BUTTON, command=self._toggle)
        self.info_btn.pack(side=side_b)
        self.tooltip = Tooltip(self.info_btn, self.tip_text, f["small"], lambda: self.app.rtl)
        self.info_btn.bind("<Enter>", lambda e: self.tooltip.show())
        self.info_btn.bind("<Leave>", lambda e: self.tooltip.hide())
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(fill="x", padx=10, pady=(0, 8))
        self.value = ctk.CTkLabel(row, text="N/A", font=f["metric"], text_color=theme.TEXT)
        self.value.pack(side=side_a)
        self.unit = ctk.CTkLabel(row, text="pixels" if key == "hd95" else "", font=f["small"],
                                 text_color=theme.TEXT_2)
        self.unit.pack(side=side_a, padx=6, pady=(10, 0))

    def _toggle(self):
        self.tooltip.toggle()

    def raw_value(self):
        m = self.app.metrics
        return None if m is None else m.get(self.key)

    def tip_text(self) -> str:
        v = self.raw_value()
        if v is None:
            if self.key == "hd95" and self.app.metrics is not None:
                return "HD95 needs both masks to contain some foreground."
            return "This value is not available yet. " + self.app.metrics_note()
        return TIPS[self.key].format(v=f"{v:.2f}", p=f"{v * 100:.0f}")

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

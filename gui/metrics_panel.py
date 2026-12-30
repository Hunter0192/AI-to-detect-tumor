"""Metric cards (slot B): Dice, IoU, Pixel accuracy, HD95 (pixels), each with an (i) tooltip."""
import customtkinter as ctk

from gui import theme
from gui.widgets import Tooltip, WrapLabel

METRICS = ("dice", "iou", "pixel_acc", "hd95")


class MetricCard(ctk.CTkFrame):
    def __init__(self, master, app, key):
        super().__init__(master, fg_color=theme.PANEL, corner_radius=8)
        self.app, self.key = app, key
        t, f, rtl = app.i18n.t, app.fonts, app.i18n.rtl
        side_a, side_b = ("right", "left") if rtl else ("left", "right")
        top = ctk.CTkFrame(self, fg_color="transparent")
        top.pack(fill="x", padx=10, pady=(8, 0))
        ctk.CTkLabel(top, text=t(key), font=f["metric_name"], text_color=theme.TEXT_2).pack(side=side_a)
        self.info_btn = ctk.CTkButton(top, text="i", width=24, height=24, corner_radius=12, font=f["small"],
                                      fg_color=theme.CHIP, hover_color=theme.BUTTON, command=self._toggle)
        self.info_btn.pack(side=side_b)
        self.tooltip = Tooltip(self.info_btn, self.tip_text, f["small"], lambda: self.app.i18n.rtl)
        self.info_btn.bind("<Enter>", lambda e: self.tooltip.show())
        self.info_btn.bind("<Leave>", lambda e: self.tooltip.hide())
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(fill="x", padx=10, pady=(0, 8))
        self.value = ctk.CTkLabel(row, text=t("na"), font=f["metric"], text_color=theme.TEXT)
        self.value.pack(side=side_a)
        self.unit = ctk.CTkLabel(row, text=t("pixels") if key == "hd95" else "", font=f["small"],
                                 text_color=theme.TEXT_2)
        self.unit.pack(side=side_a, padx=6, pady=(10, 0))

    def _toggle(self):
        self.tooltip.toggle()

    def raw_value(self):
        m = self.app.metrics
        return None if m is None else m.get(self.key)

    def tip_text(self) -> str:
        v, raw = self.raw_value(), self.app.i18n.raw
        if v is None:
            if self.key == "hd95" and self.app.metrics is not None:
                return raw("hd95_empty")
            return raw("tip_na") + " " + raw(self.app.metrics_note_key(), **self.app.metrics_note_params())
        if self.key == "hd95":
            return raw("tip_hd95", v=f"{v:.2f}")
        return raw(f"tip_{self.key}", v=f"{v:.2f}", p=f"{v * 100:.0f}")

    def update_value(self):
        v = self.raw_value()
        if v is None:
            self.value.configure(text=self.app.i18n.t("na"), text_color=theme.TEXT_2)
        else:
            self.value.configure(text=f"{v:.2f}" if self.key == "hd95" else f"{v:.3f}", text_color=theme.TEXT)


class MetricsRow(ctk.CTkFrame):
    def __init__(self, master, app):
        super().__init__(master, fg_color="transparent")
        self.app = app
        cards = ctk.CTkFrame(self, fg_color="transparent")
        cards.pack(fill="x")
        keys = list(reversed(METRICS)) if app.i18n.rtl else list(METRICS)
        self.cards = {}
        for i, k in enumerate(keys):
            cards.grid_columnconfigure(i, weight=1, uniform="m")
            c = MetricCard(cards, app, k)
            c.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 4, 0 if i == len(keys) - 1 else 4))
            self.cards[k] = c
        self.note = WrapLabel(self, text="", wrap=900, rtl=app.i18n.rtl, font=app.fonts["small"],
                              text_color=theme.TEXT_2)
        self.note.pack(fill="x", pady=(4, 0))

    def update_values(self):
        for c in self.cards.values():
            c.update_value()
        key = self.app.metrics_note_key()
        self.note.set_text(self.app.i18n.raw(key, **self.app.metrics_note_params()) if key else "")

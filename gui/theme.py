"""Approved design colours and fonts (CustomTkinter dark theme)."""
import customtkinter as ctk

WINDOW = "#242424"
PANEL = "#2B2B2B"
PANEL_2 = "#333333"
CANVAS = "#1B1B1B"
BUTTON = "#1F6AA5"
BUTTON_HOVER = "#185A8D"
TEXT = "#DCE4EE"
TEXT_2 = "#9AA4AE"
SUCCESS = "#B8E0C2"
WARNING = "#F5A23C"          # orange: error border + warning icon
CHIP = "#3A4047"
GT = "#5AA9F0"               # ground truth: blue solid line
PRED = "#F5A23C"             # prediction: orange dashed line
BORDER = "#3A3A3A"

FAMILY = "Segoe UI"          # has Latin and Arabic glyphs on Windows

_BASE = {"title": (18, "bold"), "section": (13, "bold"), "body": (13, "normal"), "small": (12, "normal"),
         "button": (13, "normal"), "run": (15, "bold"), "metric": (26, "bold"), "metric_name": (13, "bold"),
         "icon": (30, "bold"), "chip": (11, "normal")}


class Fonts:
    """Shared CTkFont objects, one per text style."""

    def __init__(self):
        self.f = {name: ctk.CTkFont(family=FAMILY, size=size, weight=w) for name, (size, w) in _BASE.items()}

    def __getitem__(self, name):
        return self.f[name]

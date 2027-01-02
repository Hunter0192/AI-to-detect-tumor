"""Arabic text test window (v0.18): shows Arabic strings from the design through core.i18n.shape_rtl,
next to the raw string, so you can check that letters are joined and words are in the right order.

    python tools/arabic_test.py            (MVI_ARABIC_MODE=native|reshape to compare the two methods)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import customtkinter as ctk  # noqa: E402

from core import i18n  # noqa: E402
from gui import theme  # noqa: E402

SAMPLES = [
    "تجزئة الصور الطبية",
    "١ · النموذج",
    "الحالة: تم التحميل وجاهز",
    "تم فتح الصورة: brain_01.png",
    "اكتمل في 0.41 ثانية",
    "Dice 0.87 ≈ تداخل بنسبة 87% بين التنبؤ",
    "انقر على الورم في الصورة الأصلية. النقر الأيسر = إضافة نقطة، النقر الأيمن = تراجع.",
]


def main():
    ctk.set_appearance_mode("dark")
    win = ctk.CTk(fg_color=theme.WINDOW)
    win.title("Arabic text test")
    font = ctk.CTkFont(family=theme.FAMILY, size=15)
    ctk.CTkLabel(win, text=f"Font: {theme.FAMILY}   ·   mode: {i18n.ARABIC_MODE}", text_color=theme.TEXT_2,
                 font=font).pack(anchor="w", padx=16, pady=(12, 6))
    grid = ctk.CTkFrame(win, fg_color=theme.PANEL)
    grid.pack(fill="both", expand=True, padx=12, pady=(0, 12))
    for c, head in enumerate(("raw string (no fix)", "shape_rtl(string)")):
        grid.grid_columnconfigure(c, weight=1, uniform="c")
        ctk.CTkLabel(grid, text=head, text_color=theme.TEXT_2, font=font).grid(row=0, column=c, padx=10, pady=6)
    for r, s in enumerate(SAMPLES, 1):
        for c, text in enumerate((s, i18n.shape_rtl(s))):
            ctk.CTkLabel(grid, text=text, font=font, text_color=theme.TEXT, anchor="e", justify="right",
                         wraplength=420).grid(row=r, column=c, sticky="e", padx=10, pady=4)
    win.mainloop()


if __name__ == "__main__":
    main()

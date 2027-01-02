"""Main window (slot A): approved layout, wired to the registry, metrics, overlay, i18n and sound.

All app state lives on App; widgets are rebuilt from that state when the language changes
(so every label is re-translated and the whole layout mirrors for Arabic).
Long work (model load, prediction) runs in a background thread; results come back through
a queue that the Tk main loop polls with .after(), so widgets are only touched on the main thread."""
import logging
import os
import queue
import threading
import time
import tkinter as tk
import traceback
from tkinter import filedialog, messagebox

import customtkinter as ctk
import numpy as np

from core import metrics as M
from core import overlay
from core.i18n import I18n
from core.imageio import IMAGE_TYPES, load_image, load_mask
from core.registry import Registry
from gui import theme
from gui.metrics_panel import MetricsRow
from gui.panels import ImagePanel
from gui.widgets import Chip, WrapLabel, elide_middle
from models.base import check_output

log = logging.getLogger(__name__)
ZOOM_STEPS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)
SIDEBAR_W = 300


class App(ctk.CTk):
    def __init__(self, lang: str = "en"):
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        super().__init__(fg_color=theme.WINDOW)
        self._fit_to_screen(1280, 800)
        self.i18n, self.fonts = I18n(lang), theme.Fonts()

        # ---- state (survives language switches) ----
        self.registry = Registry()
        self.selected = None            # ModelEntry chosen in the dropdown
        self.model = None               # loaded SegModel
        self.model_entry = None         # entry of the loaded model
        self.image = self.image_name = None
        self.mask = self.mask_name = None
        self.pred = None
        self.metrics = None
        self.clicks = []
        self.elapsed = None
        self.busy = self._loading = False
        self.opacity, self.show_gt, self.show_pred, self.zoom = 0.85, True, True, 1.0
        self.text_scale_i = 1
        self.status = ("status_ready", {}, "info")
        self.device = None

        self._q = queue.Queue()
        self.after(40, self._poll)
        self.ui = None
        if self.registry and self.registry.entries:
            self.selected = self.registry.entries[0]
        self.build_ui()

    # ================================================================ layout
    def _fit_to_screen(self, w, h):
        """Design size is 1280x800; on smaller work areas (e.g. 1920x1080 at 125 %) maximise instead."""
        scale = ctk.ScalingTracker.get_window_scaling(self)
        aw, ah = self.winfo_screenwidth(), self.winfo_screenheight() - 60     # minus a typical taskbar
        try:
            import ctypes
            from ctypes import wintypes
            r = wintypes.RECT()
            if ctypes.windll.user32.SystemParametersInfoW(48, 0, ctypes.byref(r), 0):   # SPI_GETWORKAREA
                aw, ah = (r.right - r.left) / scale, (r.bottom - r.top) / scale
        except Exception:
            pass
        ah -= 40                                                                    # window title bar
        fw, fh = int(min(w, aw)), int(min(h, ah))
        self.geometry(f"{fw}x{fh}+{max(0, int((aw - fw) / 2))}+0")
        self.minsize(min(1000, fw), min(640, fh))
        if fw < w or fh < h:
            self.after(10, lambda: self.state("zoomed") if os.name == "nt" else None)

    def build_ui(self):
        if self.ui is not None:
            self.ui.destroy()
        rtl, t, f = self.i18n.rtl, self.i18n.t, self.fonts
        self.A, self.B = ("right", "left") if rtl else ("left", "right")
        self.anchor = "e" if rtl else "w"
        self.title(self.i18n.raw("app_title"))
        self.ui = ctk.CTkFrame(self, fg_color=theme.WINDOW, corner_radius=0)
        self.ui.pack(fill="both", expand=True)
        self.ui.grid_rowconfigure(1, weight=1)
        self.ui.grid_columnconfigure(0, weight=1)

        self._build_topbar()
        main = ctk.CTkFrame(self.ui, fg_color="transparent")
        main.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 6))
        main.grid_rowconfigure(0, weight=1)
        side_col, centre_col = (1, 0) if rtl else (0, 1)
        main.grid_columnconfigure(centre_col, weight=1)
        main.grid_columnconfigure(side_col, weight=0, minsize=SIDEBAR_W)
        self._build_sidebar(main).grid(row=0, column=side_col, sticky="nsew",
                                       padx=(8, 0) if rtl else (0, 8))
        self._build_centre(main).grid(row=0, column=centre_col, sticky="nsew")
        self._build_statusbar()
        self.refresh_all()

    def _build_topbar(self):
        t, f = self.i18n.t, self.fonts
        bar = ctk.CTkFrame(self.ui, height=56, fg_color=theme.PANEL, corner_radius=0)
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        bar.pack_propagate(False)
        ctk.CTkLabel(bar, text=t("app_title"), font=f["title"], text_color=theme.TEXT).pack(side=self.A, padx=16)
        right = ctk.CTkFrame(bar, fg_color="transparent")
        right.pack(side=self.B, padx=12)
        items = []
        self.lang_switch = ctk.CTkSegmentedButton(
            right, values=[t("lang_en"), t("lang_ar")], font=f["body"], command=self._on_lang,
            selected_color=theme.BUTTON, selected_hover_color=theme.BUTTON_HOVER)
        self.lang_switch.set(t("lang_ar") if self.i18n.rtl else t("lang_en"))
        items.append(self.lang_switch)
        size = ctk.CTkFrame(right, fg_color="transparent")
        ctk.CTkLabel(size, text=t("text_size"), font=f["body"], text_color=theme.TEXT).pack(side=self.A, padx=(0, 6) if not self.i18n.rtl else (6, 0))
        for label, d in (("A−", -1), ("A+", +1)):
            ctk.CTkButton(size, text=label, width=38, font=f["body"], fg_color=theme.CHIP,
                          hover_color=theme.BUTTON, command=lambda d=d: self._on_text_size(d)).pack(side=self.A, padx=2)
        items.append(size)
        for w in items:
            w.pack(side=self.A, padx=8)

    def _section_title(self, parent, key):
        ctk.CTkLabel(parent, text=self.i18n.t(key), font=self.fonts["section"], text_color=theme.TEXT_2,
                     anchor=self.anchor).pack(fill="x", padx=14, pady=(12, 6))

    def _button(self, parent, key, command, height=34, font="button", color=theme.BUTTON):
        return ctk.CTkButton(parent, text=self.i18n.t(key), command=command, height=height,
                             font=self.fonts[font], fg_color=color, hover_color=theme.BUTTON_HOVER)

    def _build_sidebar(self, parent):
        t, f, rtl = self.i18n.t, self.fonts, self.i18n.rtl
        sb = ctk.CTkScrollableFrame(parent, width=SIDEBAR_W - 20, fg_color=theme.PANEL, corner_radius=8)
        wrap = SIDEBAR_W - 48

        # 1 MODEL
        self._section_title(sb, "sec_model")
        names = [self.registry.display_name(e) for e in self.registry.entries] if self.registry else []
        self.model_menu = ctk.CTkOptionMenu(sb, values=names or [t("choose_model")], command=self._on_select,
                                            font=f["small"], dropdown_font=f["small"], dynamic_resizing=False,
                                            fg_color=theme.PANEL_2, button_color=theme.BUTTON,
                                            button_hover_color=theme.BUTTON_HOVER, anchor="w")  # model names are LTR
        self.model_menu.set(self.registry.display_name(self.selected) if self.selected else t("choose_model"))
        self.model_menu.pack(fill="x", padx=14)
        self.chips = ctk.CTkFrame(sb, fg_color="transparent")
        self.chips.pack(fill="x", padx=14, pady=6)
        self.load_btn = self._button(sb, "load_model", self.on_load_model)
        self.load_btn.pack(fill="x", padx=14, pady=(2, 4))
        status = ctk.CTkFrame(sb, fg_color="transparent")      # icon and text are two labels, so the icon mirrors too
        status.pack(fill="x", padx=14)
        self.model_icon = ctk.CTkLabel(status, text="", font=f["small"])
        self.model_icon.pack(side=self.A)
        self.model_status = ctk.CTkLabel(status, text="", font=f["small"])
        self.model_status.pack(side=self.A, padx=4)

        # 2 INPUT
        self._section_title(sb, "sec_input")
        self._button(sb, "open_image", self.on_open_image).pack(fill="x", padx=14)
        self.image_info = ctk.CTkLabel(sb, text="", font=f["small"], text_color=theme.TEXT_2, anchor=self.anchor)
        self.image_info.pack(fill="x", padx=14, pady=(2, 8))
        self._button(sb, "open_mask", self.on_open_mask).pack(fill="x", padx=14)
        self.mask_info = ctk.CTkLabel(sb, text="", font=f["small"], text_color=theme.TEXT_2, anchor=self.anchor)
        self.mask_info.pack(fill="x", padx=14, pady=(2, 4))
        self.click_box = ctk.CTkFrame(sb, fg_color=theme.PANEL_2, corner_radius=6)
        WrapLabel(self.click_box, text=self.i18n.raw("click_hint"), wrap=wrap - 40, rtl=rtl, font=f["small"],
                  text_color=theme.TEXT).pack(fill="x", padx=8, pady=(6, 2))
        row = ctk.CTkFrame(self.click_box, fg_color="transparent")
        row.pack(fill="x", padx=8, pady=(0, 6))
        self.clicks_label = ctk.CTkLabel(row, text="", font=f["small"], text_color=theme.TEXT_2)
        self.clicks_label.pack(side=self.A)
        ctk.CTkButton(row, text=t("clear_clicks"), height=26, width=100, font=f["small"], fg_color=theme.CHIP,
                      hover_color=theme.BUTTON, command=self.on_clear_clicks).pack(side=self.B)

        # 3 RUN
        self.run_title_anchor = ctk.CTkFrame(sb, fg_color="transparent", height=0)
        self.run_title_anchor.pack(fill="x")
        self._section_title(sb, "sec_run")
        self.run_btn = self._button(sb, "run", self.on_run, height=46, font="run")
        self.run_btn.pack(fill="x", padx=14)
        self.progress = ctk.CTkProgressBar(sb, mode="determinate", progress_color=theme.BUTTON, height=8)
        self.progress.pack(fill="x", padx=14, pady=(10, 4))
        self.progress.set(1 if self.pred is not None else 0)
        self.done_label = ctk.CTkLabel(sb, text="", font=f["small"], text_color=theme.SUCCESS, anchor=self.anchor)
        self.done_label.pack(fill="x", padx=14, pady=(0, 10))
        return sb

    def _build_centre(self, parent):
        t, f, rtl = self.i18n.t, self.fonts, self.i18n.rtl
        c = ctk.CTkFrame(parent, fg_color="transparent")
        c.grid_rowconfigure(0, weight=1)
        c.grid_columnconfigure(0, weight=1)

        panels = ctk.CTkFrame(c, fg_color="transparent")
        panels.grid(row=0, column=0, sticky="nsew")
        panels.grid_rowconfigure(0, weight=1)
        specs = [("original", self._render_original), ("ground_truth", self._render_gt),
                 ("prediction", self._render_pred)]
        self.panels = {}
        for i, (key, fn) in enumerate(specs):
            col = 2 - i if rtl else i
            panels.grid_columnconfigure(col, weight=1, uniform="p")
            p = ImagePanel(panels, t(key), fn, f, rtl=rtl, on_wheel=self._on_wheel,
                           on_left=self.on_image_click if key == "original" else None,
                           on_right=self.on_image_undo if key == "original" else None)
            p.grid(row=0, column=col, sticky="nsew", padx=4)
            self.panels[key] = p

        # control strip: legend paired with its switch; opacity and zoom
        strip = ctk.CTkFrame(c, fg_color=theme.PANEL, corner_radius=8)
        strip.grid(row=1, column=0, sticky="ew", padx=4, pady=(8, 8))
        self.gt_var = tk.BooleanVar(value=self.show_gt)
        self.pred_var = tk.BooleanVar(value=self.show_pred)
        for r, (color, dashed, leg, sw_key, var, cmd) in enumerate((
                (theme.GT, False, "legend_gt", "show_gt", self.gt_var, self._on_show_gt),
                (theme.PRED, True, "legend_pred", "show_pred", self.pred_var, self._on_show_pred))):
            row = ctk.CTkFrame(strip, fg_color="transparent")
            row.pack(fill="x", padx=12, pady=(8 if r == 0 else 2, 2 if r == 0 else 8))
            sample = tk.Canvas(row, width=36, height=14, bg=theme.PANEL, highlightthickness=0)
            sample.create_line(2, 7, 34, 7, fill=color, width=3, dash=(6, 4) if dashed else None)
            sample.pack(side=self.A)
            ctk.CTkLabel(row, text=t(leg), font=f["small"], text_color=theme.TEXT, width=190,
                         anchor=self.anchor).pack(side=self.A, padx=6)
            ctk.CTkSwitch(row, text=t(sw_key), variable=var, command=cmd, font=f["small"],
                          progress_color=color, text_color=theme.TEXT).pack(side=self.A, padx=10)
            right = ctk.CTkFrame(row, fg_color="transparent")
            right.pack(side=self.B)
            if r == 0:
                self.opacity_value = ctk.CTkLabel(right, text="", font=f["small"], text_color=theme.TEXT, width=44)
                self.opacity_slider = ctk.CTkSlider(right, from_=0, to=100, number_of_steps=20, width=150,
                                                    command=self._on_opacity, progress_color=theme.BUTTON,
                                                    button_color=theme.TEXT, button_hover_color=theme.TEXT_2)
                self.opacity_slider.set(round(self.opacity * 100))
                for w in (ctk.CTkLabel(right, text=t("opacity"), font=f["small"], text_color=theme.TEXT),
                          self.opacity_slider, self.opacity_value):
                    w.pack(side=self.A, padx=4)
            else:
                self.zoom_label = ctk.CTkLabel(right, text="", font=f["small"], text_color=theme.TEXT, width=50)
                for w in (ctk.CTkLabel(right, text=t("zoom"), font=f["small"], text_color=theme.TEXT),
                          ctk.CTkButton(right, text="−", width=30, height=26, font=f["body"], fg_color=theme.CHIP,
                                        hover_color=theme.BUTTON, command=lambda: self._zoom_step(-1)),
                          self.zoom_label,
                          ctk.CTkButton(right, text="+", width=30, height=26, font=f["body"], fg_color=theme.CHIP,
                                        hover_color=theme.BUTTON, command=lambda: self._zoom_step(+1))):
                    w.pack(side=self.A, padx=3)

        self.metrics_row = MetricsRow(c, self)
        self.metrics_row.grid(row=2, column=0, sticky="ew", padx=4)
        return c

    def _build_statusbar(self):
        f = self.fonts
        bar = ctk.CTkFrame(self.ui, height=32, fg_color=theme.PANEL, corner_radius=0)
        bar.grid(row=2, column=0, sticky="ew")
        bar.pack_propagate(False)
        self.device_label = ctk.CTkLabel(bar, text="", font=f["small"], text_color=theme.TEXT_2)
        self.device_label.pack(side=self.B, padx=12)
        self.status_label = ctk.CTkLabel(bar, text="", font=f["small"], text_color=theme.TEXT, anchor=self.anchor)
        self.status_label.pack(side=self.A, fill="x", expand=True, padx=12)

    # ================================================================ refresh
    def refresh_all(self):
        self.refresh_sidebar()
        self.refresh_panels()
        self.refresh_metrics()
        self.refresh_status()
        self.opacity_value.configure(text=f"{round(self.opacity * 100)}%")
        self.zoom_label.configure(text=f"{round(self.zoom * 100)}%")

    def refresh_sidebar(self):
        t = self.i18n.t
        for w in self.chips.winfo_children():
            w.destroy()
        e = self.selected
        if e is not None:
            loaded = self.model is not None and self.model_entry is e
            chips = [t("chip_task", n=e.task), t(f"fw_{e.framework}"),
                     self.i18n.shape(self.registry.modality(e, self.i18n.lang))]
            if loaded:
                chips.append(t("chip_clicks") if self.model.needs_clicks else t("chip_auto"))
            rtl = self.i18n.rtl
            self.chips.grid_columnconfigure(0, weight=1 if rtl else 0)       # Arabic: chips start at the right edge
            # (row, column, columnspan); the Arabic modality is long, so it gets a row of its own
            cells = [(0, 1, 1), (0, 0, 1), (1, 0, 2), (2, 1, 1)] if rtl else [(0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, 1)]
            for text, (row, col, span) in zip(chips, cells):
                Chip(self.chips, text, self.fonts["chip"]).grid(row=row, column=col, columnspan=span,
                                                                padx=2, pady=2, sticky="e" if rtl else "w")
        if self._loading:
            icon, key, color = "…", "status_loading", theme.TEXT_2
        elif self.model is not None and self.model_entry is self.selected:
            icon, key, color = "✔", "status_loaded", theme.SUCCESS
        else:
            icon, key, color = "○", "status_none", theme.TEXT_2
        self.model_icon.configure(text=icon, text_color=color)
        self.model_status.configure(text=t(key), text_color=color)
        self.image_info.configure(text=self._file_info(self.image_name, self.image))
        self.mask_info.configure(text=self._file_info(self.mask_name, self.mask))
        if self.model is not None and self.model.needs_clicks:
            if not self.click_box.winfo_ismapped():
                self.click_box.pack(fill="x", padx=14, pady=(8, 0), before=self.run_title_anchor)
            self.clicks_label.configure(text=t("clicks_count", n=len(self.clicks)))
        else:
            self.click_box.pack_forget()
        self.panels["original"].set_cursor("crosshair" if self.model is not None and self.model.needs_clicks else "")
        state = "disabled" if self.busy else "normal"
        self.run_btn.configure(state=state, text=t("running") if self.busy and not self._loading else t("run"))
        self.load_btn.configure(state=state)
        self.done_label.configure(text=t("done_in", s=f"{self.elapsed:.2f}") if self.elapsed is not None else "")

    def _file_info(self, name, arr):
        if name is None or arr is None:
            return self.i18n.t("no_file")
        size = f" · {arr.shape[1]}×{arr.shape[0]}"            # file names and numbers stay LTR
        font = self.fonts["small"]
        return elide_middle(name, font, SIDEBAR_W - 60 - font.measure(size)) + size

    def refresh_panels(self):
        for p in self.panels.values():
            p.refresh()

    def refresh_metrics(self):
        self.metrics_row.update_values()

    def refresh_status(self):
        key, params, kind = self.status
        self.status_label.configure(text=self.i18n.t(key, **params),
                                    text_color=theme.TEXT if kind != "success" else theme.SUCCESS)
        self.device_label.configure(text=self.i18n.t("device", d=self.device) if self.device else self.i18n.t("device_none"))

    def set_status(self, key, kind="info", **params):
        self.status = (key, params, kind)
        if self.ui is not None:
            self.refresh_status()

    # ================================================================ metrics state
    def mask_matches(self) -> bool:
        return self.mask is not None and self.image is not None and self.mask.shape[:2] == self.image.shape[:2]

    def metrics_note_key(self):
        if self.mask is None:
            return "metrics_need_mask"
        if self.image is not None and not self.mask_matches():
            return "metrics_size_mismatch"
        if self.pred is None:
            return "metrics_need_run"
        return ""

    def metrics_note_params(self):
        if self.metrics_note_key() == "metrics_size_mismatch":
            return dict(mw=self.mask.shape[1], mh=self.mask.shape[0], iw=self.image.shape[1], ih=self.image.shape[0])
        return {}

    def recompute_metrics(self):
        self.metrics = None
        if self.pred is not None and self.mask_matches():
            self.metrics = M.compute_all(self.mask, self.pred)

    # ================================================================ panel rendering
    def _view_for(self, arr, w, h):
        return overlay.fit_view(arr.shape[1], arr.shape[0], w, h, self.zoom)

    def _render_original(self, w, h):
        if self.image is None:
            return None, None, self.i18n.raw("panel_empty_image")
        v = self._view_for(self.image, w, h)
        rgb = overlay.render(self.image, v, w, h)
        if self.clicks:
            rgb = overlay.draw_clicks(rgb, self.clicks, v)
        hint = ""
        if self.model is not None and self.model.needs_clicks and not self.clicks:
            hint = self.i18n.raw("status_prompt_clicks")
        return rgb, v, hint

    def _render_gt(self, w, h):
        if self.mask is None:
            return None, None, self.i18n.raw("panel_empty_mask")
        v = self._view_for(self.mask, w, h)
        m = overlay.render(self.mask * 255, v, w, h, interp_nearest=True)
        return np.dstack([m] * 3), v, ""

    def _render_pred(self, w, h):
        if self.image is None:
            return None, None, self.i18n.raw("panel_empty_pred")
        v = self._view_for(self.image, w, h)
        rgb = overlay.render(self.image, v, w, h)
        gt = overlay.render(self.mask * 255, v, w, h, True) if (self.show_gt and self.mask_matches()) else None
        pr = overlay.render(self.pred * 255, v, w, h, True) if (self.show_pred and self.pred is not None) else None
        rgb = overlay.boundary_overlay(rgb, gt, pr, self.opacity)
        return rgb, v, "" if self.pred is not None else self.i18n.raw("panel_empty_pred")

    # ================================================================ events: top bar
    def _on_lang(self, value):
        lang = "ar" if value == self.i18n.t("lang_ar") else "en"
        if lang != self.i18n.lang:
            self.i18n.set_lang(lang)
            self.build_ui()

    def _on_text_size(self, d):
        self.text_scale_i = min(max(self.text_scale_i + d, 0), len(theme.TEXT_SCALES) - 1)
        self.fonts.set_scale(theme.TEXT_SCALES[self.text_scale_i])
        self.build_ui()                       # re-wrap long texts for the new size

    # ================================================================ events: model
    def _on_select(self, name):
        e = self.registry.by_display_name(name) if self.registry else None
        if e is not None:
            self.selected = e
            self.refresh_sidebar()

    def on_load_model(self):
        e = self.selected
        if self.busy or e is None:
            return
        self._loading = True
        self.set_status("loading_model")
        self._start_busy()

        def work():
            model = self.registry.load(e)
            if not model.needs_clicks:
                model.warmup()
            return model

        def done(model):
            self._loading = False
            self.model, self.model_entry, self.device = model, e, model.device
            self.pred, self.metrics, self.elapsed, self.clicks = None, None, None, []
            self._stop_busy()
            self.set_status("status_model_loaded", "success", name=self.registry.display_name(e))
            self.refresh_all()
            self.after(700, self._prompt_next)

        def fail(err):
            self._loading = False
            self._stop_busy()
            self.show_exception(err)
        self.run_in_thread(work, done, fail)

    def _prompt_next(self):
        if self.image is None:
            self.set_status("status_prompt_image")
        elif self.model is not None and self.model.needs_clicks and not self.clicks:
            self.set_status("status_prompt_clicks")

    # ================================================================ events: input
    def _ask_file(self, title_key):
        return filedialog.askopenfilename(parent=self, title=self.i18n.raw(title_key), filetypes=IMAGE_TYPES)

    def on_open_image(self):
        if self.busy:
            return
        path = self._ask_file("open_image")
        if not path:
            return
        img = load_image(path)
        self.image, self.image_name = img, os.path.basename(path)
        self.mask = self.mask_name = None          # a mask belongs to one image
        self.pred, self.metrics, self.elapsed, self.clicks = None, None, None, []
        self.set_status("status_image_loaded", file=self.image_name)
        self.refresh_all()
        if self.model is not None and self.model.needs_clicks:
            self.after(400, self._prompt_next)

    def on_open_mask(self):
        if self.busy:
            return
        path = self._ask_file("open_mask")
        if not path:
            return
        m = load_mask(path)
        self.mask, self.mask_name = m, os.path.basename(path)
        self.recompute_metrics()
        self.set_status("status_mask_loaded", file=self.mask_name)
        self.refresh_all()
        if self.image is not None and not self.mask_matches():
            self.warn("err_mask_size_title", "err_mask_size", mw=m.shape[1], mh=m.shape[0],
                      iw=self.image.shape[1], ih=self.image.shape[0])

    def on_image_click(self, x, y):
        if self.image is None or self.model is None or not self.model.needs_clicks or self.busy:
            return
        h, w = self.image.shape[:2]
        if 0 <= x < w and 0 <= y < h:
            self.clicks.append((int(x), int(y)))
            self.refresh_sidebar()
            self.panels["original"].refresh()

    def on_image_undo(self, x=None, y=None):
        if self.clicks and not self.busy:
            self.clicks.pop()
            self.refresh_sidebar()
            self.panels["original"].refresh()

    def on_clear_clicks(self):
        if not self.busy:
            self.clicks = []
            self.refresh_sidebar()
            self.panels["original"].refresh()

    # ================================================================ events: run
    def on_run(self):
        if self.busy:
            return
        if self.model is None:
            return self.warn("err_no_model_title", "err_no_model")
        if self.image is None:
            return self.warn("err_no_image_title", "err_no_image")
        if self.model.needs_clicks and not self.clicks:
            return self.warn("err_no_clicks_title", "err_no_clicks")
        image, clicks, model, mask = self.image.copy(), list(self.clicks), self.model, self.mask
        self._start_busy()

        def work():
            t0 = time.perf_counter()
            pred = check_output(model.predict(image, clicks), image)
            elapsed = time.perf_counter() - t0
            met = M.compute_all(mask, pred) if (mask is not None and mask.shape == pred.shape) else None
            return pred, elapsed, met

        def done(res):
            self.pred, self.elapsed, self.metrics = res
            self._stop_busy()
            self.set_status("status_finished", "success", s=f"{self.elapsed:.2f}")
            self.refresh_all()

        def fail(err):
            self._stop_busy()
            self.show_exception(err)
        self.run_in_thread(work, done, fail)

    # ================================================================ events: view
    def _on_opacity(self, v):
        self.opacity = float(v) / 100
        self.opacity_value.configure(text=f"{round(float(v))}%")
        self.panels["prediction"].refresh()

    def _on_show_gt(self):
        self.show_gt = self.gt_var.get()
        self.panels["prediction"].refresh()

    def _on_show_pred(self):
        self.show_pred = self.pred_var.get()
        self.panels["prediction"].refresh()

    def _zoom_step(self, d):
        i = min(range(len(ZOOM_STEPS)), key=lambda k: abs(ZOOM_STEPS[k] - self.zoom))
        self.zoom = ZOOM_STEPS[min(max(i + d, 0), len(ZOOM_STEPS) - 1)]
        self.zoom_label.configure(text=f"{round(self.zoom * 100)}%")
        self.refresh_panels()

    def _on_wheel(self, d):
        self._zoom_step(d)

    # ================================================================ threading + errors
    def _start_busy(self):
        self.busy = True
        self.progress.configure(mode="indeterminate")
        self.progress.start()
        self.refresh_sidebar()

    def _stop_busy(self):
        self.busy = False
        try:
            self.progress.stop()
            self.progress.configure(mode="determinate")
            self.progress.set(1 if self.pred is not None else 0)
        except Exception:
            pass
        self.refresh_sidebar()

    def run_in_thread(self, work, on_done, on_fail):
        def runner():
            try:
                res = work()
                self._q.put(lambda: on_done(res))
            except Exception as e:
                log.error("worker failed:\n%s", traceback.format_exc())
                self._q.put(lambda err=e: on_fail(err))       # bind now: Python clears `e` after except
        threading.Thread(target=runner, daemon=True).start()

    def _poll(self):
        try:
            while True:
                self._q.get_nowait()()
        except queue.Empty:
            pass
        except Exception:
            log.error("callback failed:\n%s", traceback.format_exc())
        self.after(40, self._poll)

    def warn(self, title_key, key, **params):
        """Simple warning box. The designed error dialog comes in v0.23."""
        self.set_status(key, "error", **params)
        messagebox.showwarning(self.i18n.raw(title_key), self.i18n.raw(key, **params), parent=self)

    def show_exception(self, exc):
        self.set_status("err_title", "error")
        messagebox.showerror(self.i18n.raw("err_title"), f"{type(exc).__name__}: {exc}", parent=self)

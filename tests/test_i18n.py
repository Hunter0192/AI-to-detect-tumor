import re

import pytest

from core import i18n
from core.i18n import I18n, load_strings

PLACEHOLDER = re.compile(r"\{(\w+)\}")


def test_same_keys_in_both_languages():
    en, ar = load_strings("en"), load_strings("ar")
    assert set(en) == set(ar), f"missing in ar: {set(en) - set(ar)}, missing in en: {set(ar) - set(en)}"


def test_same_placeholders():
    en, ar = load_strings("en"), load_strings("ar")
    for k in en:
        assert set(PLACEHOLDER.findall(en[k])) == set(PLACEHOLDER.findall(ar[k])), k


def test_design_strings_present():
    ar = load_strings("ar")
    assert ar["app_title"] == "تجزئة الصور الطبية"
    assert ar["load_model"] == "تحميل النموذج"
    assert ar["run"] == "تشغيل التجزئة"


def test_t_formats_and_falls_back():
    t = I18n("en")
    assert t.t("done_in", s="0.41") == "Done in 0.41 s"
    assert t.t("no_such_key") == "no_such_key"
    assert not t.rtl
    t.set_lang("ar")
    assert t.rtl


def test_rtl_display_modes(monkeypatch):
    s = "حجم الخط 12"
    monkeypatch.setattr(i18n, "ARABIC_MODE", "native")
    assert i18n.shape_rtl(s) == "‫" + s + "‬"
    monkeypatch.setattr(i18n, "ARABIC_MODE", "reshape")
    out = i18n.shape_rtl(s)
    assert out != s and "12" in out
    assert i18n.shape_rtl("plain English") == "plain English"


def test_multiline_is_marked_per_line(monkeypatch):
    monkeypatch.setattr(i18n, "ARABIC_MODE", "native")
    assert i18n.shape_rtl("أ\nب") == "‫أ‬\n‫ب‬"


def test_every_member_has_an_arabic_modality():
    from core.registry import Registry
    reg = Registry()
    assert all(m.modality_ar for m in reg.team.values())
    e = reg.entries[0]
    assert reg.modality(e) == reg.member(e.owner).modality
    assert reg.modality(e, "ar") == reg.member(e.owner).modality_ar
    reg.member(e.owner).modality_ar = ""                      # not translated yet: English is shown
    assert reg.modality(e, "ar") == reg.member(e.owner).modality


def test_every_line_of_a_wrapped_hint_is_right_to_left(monkeypatch):
    from gui.panels import hint_text

    class Font:
        measure = staticmethod(lambda s: 10 * len(s))
    monkeypatch.setattr(i18n, "ARABIC_MODE", "native")
    text = "انقر على الصورة الأصلية، ثم شغّل التجزئة."
    lines = hint_text(text, Font, 200, rtl=True).split("\n")
    assert len(lines) > 1
    assert all(line.startswith("\u202b") and line.endswith("\u202c") for line in lines)
    assert hint_text("Open an image", Font, 200, rtl=False) == "Open an image"

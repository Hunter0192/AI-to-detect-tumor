from core import i18n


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

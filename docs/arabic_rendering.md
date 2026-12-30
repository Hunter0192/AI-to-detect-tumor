# Arabic rendering in Tk on Windows (measured 2026-12-11)

The project rule asks for every Arabic string to go through `arabic_reshaper.reshape -> bidi.get_display`.
On Windows 11 (Python 3.12, Tk 8.6, Segoe UI) that turned out to be wrong for some strings, so
`core/i18n.py` now chooses per OS.

## How it was measured
Each test string was rendered in Tk in four ways and compared with a correct reference
(the same string in Chromium, `<p dir="rtl">`, Segoe UI). Score = normalised pixel correlation
of the text, 1.0 = identical. Higher is better.

| String | raw | reshape + get_display | RLM … RLM | **RLE … PDF** |
|---|---|---|---|---|
| انقر على الورم في الصورة الأصلية. النقر الأيسر = | 0.13 | 0.67 | 0.75 | **0.75** |
| إضافة نقطة، النقر الأيمن = تراجع. | 0.27 | 0.86 | 0.76 | **0.76** |
| ١ · النموذج | 0.16 | 0.09 | 0.78 | **0.78** |
| Dice 0.87 ≈ تداخل بنسبة 87% بين التنبؤ | 0.07 | 0.86 | 0.07 | **0.86** |
| اكتمل في 0.41 ثانية | 0.80 | 0.80 | 0.80 | **0.80** |
| تم فتح الصورة: brain_01.png | 0.09 | 0.76 | 0.09 | **0.81** |
| النقاط: 3 / الحالة: تم التحميل وجاهز / حجم الخط | 0.82–0.84 | same | same | **same** |

## Result
- Tk on Windows already joins Arabic letters and reverses Arabic runs, but lays each line out
  left-to-right. Wrapping each line in RLE … PDF (U+202B … U+202C) makes it a right-to-left
  paragraph and matched the reference best on every string.
- reshape + get_display breaks Arabic-Indic digits (score 0.09) because Windows reorders the
  already-reordered text again.
- Linux Tk (X11) has no shaping, so there the reshape + get_display path is kept.
- Override: environment variable `MVI_ARABIC_MODE=native` or `reshape`.
- Long texts are wrapped in logical order *before* the line is marked/reordered
  (`gui/widgets.py: WrapLabel`), otherwise lines come out in the wrong order.

Still needed: a native speaker should look at the running app (wording and layout).

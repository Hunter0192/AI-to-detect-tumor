"""MVI Task 3 - segmentation GUI. Run:  python app.py  [--lang ar]"""
import argparse
import logging
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser(description="Medical image segmentation GUI")
    ap.add_argument("--lang", choices=["en", "ar"], default="en")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        import tkinter  # noqa: F401
    except ImportError:
        sys.exit("This Python has no tkinter (Tcl/Tk). Install Python from python.org or "
                 "'py install 3.12' and recreate the virtual environment.")
    from gui.main_window import App
    App(lang=args.lang).mainloop()


if __name__ == "__main__":
    main()

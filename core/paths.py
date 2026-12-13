"""Project paths (everything is relative to the project root, so the app runs from any folder)."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def project_path(*parts: str) -> str:
    return os.path.join(ROOT, *parts)


def resolve(path: str) -> str:
    """Absolute path; relative paths are taken from the project root."""
    return os.path.normpath(path if os.path.isabs(path) else os.path.join(ROOT, path))

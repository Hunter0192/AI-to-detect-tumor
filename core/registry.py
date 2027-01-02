"""Model registry (slot A): reads config/models.json + config/team.json and loads models.

Frameworks are imported lazily: TensorFlow / PyTorch are only imported when a model of
that framework is loaded, so the app starts and runs Task 1 models with neither installed."""
import importlib
import importlib.util
import json
from dataclasses import dataclass, field
from typing import Optional

from core.paths import project_path, resolve

FRAMEWORKS = {
    "none": None,
    "tensorflow": ("tensorflow", "requirements-tf.txt"),
    "pytorch": ("torch", "requirements-torch.txt"),
}


@dataclass
class Member:
    slot: str
    name: str
    dataset: str
    modality: str
    modality_ar: str = ""


@dataclass
class ModelEntry:
    id: str
    owner: str
    task: int
    framework: str
    label: str
    dataset: str
    module: str
    cls: str
    path: Optional[str]
    options: dict = field(default_factory=dict)


def load_team(path: str = None) -> dict:
    with open(path or project_path("config", "team.json"), encoding="utf-8") as f:
        return {m["slot"]: Member(m["slot"], m["name"], m.get("dataset", ""), m.get("modality", ""),
                                  m.get("modality_ar", ""))
                for m in json.load(f)["members"]}


def load_entries(path: str = None) -> list:
    with open(path or project_path("config", "models.json"), encoding="utf-8") as f:
        raw = json.load(f)
    entries = []
    for r in raw:
        fw = r.get("framework", "none")
        if fw not in FRAMEWORKS:
            raise ValueError(f"models.json: unknown framework '{fw}' in {r.get('id')}")
        entries.append(ModelEntry(id=r["id"], owner=r["owner"], task=int(r["task"]), framework=fw,
                                  label=r.get("label", r["class"]), dataset=r.get("dataset", ""),
                                  module=r["module"], cls=r["class"], path=r.get("path"),
                                  options=r.get("options", {})))
    return entries


class Registry:
    def __init__(self, team_path: str = None, models_path: str = None):
        self.team = load_team(team_path)
        self.entries = load_entries(models_path)

    def member(self, slot: str) -> Optional[Member]:
        return self.team.get(slot)

    def display_name(self, e: ModelEntry) -> str:
        m = self.member(e.owner)
        owner = m.name if m else e.owner
        return f"{owner} · Task {e.task} · {e.label} · {e.dataset}"

    def modality(self, e: ModelEntry, lang: str = "en") -> str:
        m = self.member(e.owner)
        if m is None:
            return ""
        return (m.modality_ar if lang == "ar" else "") or m.modality

    def by_display_name(self, name: str) -> Optional[ModelEntry]:
        return next((e for e in self.entries if self.display_name(e) == name), None)

    def load(self, e: ModelEntry):
        """Import, construct and load one model."""
        fw = FRAMEWORKS[e.framework]
        if fw is not None and importlib.util.find_spec(fw[0]) is None:
            raise ModuleNotFoundError(f'This model needs the package "{fw[0]}". Install it with: pip install -r {fw[1]}')
        path = resolve(e.path) if e.path else None
        cls = getattr(importlib.import_module(e.module), e.cls)
        model = cls(**{k: (resolve(v) if isinstance(v, str) and k in ("config", "builder_path") else v)
                       for k, v in e.options.items()})
        model.load(path)
        return model

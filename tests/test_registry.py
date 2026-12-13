import glob
import json
import os

import pytest

from core import registry as R
from core.paths import ROOT, project_path


@pytest.fixture
def reg():
    return R.Registry()


def test_entries_load_and_use_team_names(reg):
    team = json.load(open(project_path("config", "team.json"), encoding="utf-8"))
    names = {m["slot"]: m["name"] for m in team["members"]}
    assert reg.entries
    for e in reg.entries:
        assert reg.display_name(e).startswith(names[e.owner] + " · Task ")


def test_renaming_a_member_changes_display_name(tmp_path):
    team = json.load(open(project_path("config", "team.json"), encoding="utf-8"))
    team["members"][0]["name"] = "Renamed"
    p = tmp_path / "team.json"
    p.write_text(json.dumps(team), encoding="utf-8")
    reg = R.Registry(team_path=str(p))
    a = next(e for e in reg.entries if e.owner == "A")
    assert reg.display_name(a).startswith("Renamed · ")


def test_no_member_name_hardcoded_outside_config():
    """Names may only live in config/team.json (CLAUDE.md rule)."""
    team = json.load(open(project_path("config", "team.json"), encoding="utf-8"))
    names = [m["name"] for m in team["members"]]
    files = [f for pat in ("*.py", "core/*.py", "gui/*.py", "models/*.py", "i18n/*.json", "config/models.json") for f in glob.glob(os.path.join(ROOT, pat))]
    for f in files:
        text = open(f, encoding="utf-8").read()
        for n in names:
            assert n not in text, f"member name '{n}' hardcoded in {os.path.relpath(f, ROOT)}"


def test_dummy_model_loads_without_frameworks(reg):
    m = reg.load(next(e for e in reg.entries if e.id == "dummy-otsu"))
    assert m.framework == "none"


@pytest.mark.parametrize("fw,pkg", [("tensorflow", "tensorflow"), ("pytorch", "torch")])
def test_framework_not_installed_names_package(reg, monkeypatch, fw, pkg):
    real = R.importlib.util.find_spec
    monkeypatch.setattr(R.importlib.util, "find_spec", lambda n, *a: None if n == pkg else real(n, *a))
    e = R.ModelEntry("x", "A", 2, fw, "x", "", "models.dummy_otsu", "OtsuModel", None)
    with pytest.raises(ModuleNotFoundError, match=pkg):
        reg.load(e)

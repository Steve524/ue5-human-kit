"""Portability checks for the optional standalone workshop."""
import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1] / "skills/ue5-human/fitting"
fit = runpy.run_path(str(ROOT / "fit.py"))


def test_new_workshop(tmp_path, monkeypatch):
    source = tmp_path / "drawings"
    source.mkdir()
    model = tmp_path / "landmarker.task"
    model.touch()
    monkeypatch.chdir(source)
    work = tmp_path / "private work"
    fit["initialize"](work, "test7", source, model)
    if fit["PROGRAMS"] or sys.platform == "win32":    # the programs for this computer come along, and start
        subprocess.run([str(work / ("hd/edges.exe" if sys.platform == "win32" else "hd/edges"))], cwd=work, capture_output=True, timeout=60)
    with pytest.raises(FileExistsError):
        fit["initialize"](work, "other", source, model)
    assert json.loads((work / "fit.json").read_text())["who"] == "test7"
    assert not list((work / "roster").iterdir())
    for step in fit["STEPS"].values():
        assert (work / "steps" / (step + ".py")).is_file()
    (work / "roster/test7.py").write_text("{'hair_colour': (20, 40, 50)}")
    table = runpy.run_path(str(work / "roster.py"))["table"]
    assert table("hair_colour")["test7"] == (20, 40, 50)
    assert table("asset")["test7"] == "Test7"
    with pytest.raises(LookupError, match="ear_heads"):
        table("ear_heads")["test7"]
    with pytest.raises(ValueError, match="segmenter"):
        fit["run"](work, "masks")
    assert not list(source.iterdir())


@pytest.mark.parametrize("who", ["../example", "", "a/b", "a_b", "a b"])
def test_id_is_a_filename_component(tmp_path, who):
    with pytest.raises(ValueError):
        fit["initialize"](tmp_path / "unused", who, tmp_path, Path(__file__))


def test_unreal_gets_the_whole_command():
    """Seen in 5.9: a double quote inside it, and the editor opened with nothing to do and never closed."""
    blood = (ROOT / "cli/fit.blood").read_text(encoding="utf8")
    assert '"' not in fit["LIVE"] and "," not in fit["LIVE"] and f'"{fit["LIVE"]}"' in blood


def test_a_new_character_can_be_posed(tmp_path):
    """init writes only `fwd`; the pose step asked for more and broke on everybody new."""
    import ast
    source = (ROOT / "tools/final.py").read_text(encoding="utf8")
    posture = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "posture")
    (tmp_path / "posture.json").write_text('{"new": {"fwd": 1.5}}')
    space = {"R": str(tmp_path)}
    exec(compile(ast.Module([posture], []), "final", "exec"), space)
    got = space["posture"]("new")
    assert got["fwd"] == 1.5 and all(got[k] == 0 for k in ("trap", "clav", "shoulder"))


def test_topology_disable_blood(tmp_path, monkeypatch):
    (tmp_path / "fit.json").write_text(json.dumps(dict(who="test", model="model", segmenter="")))
    (tmp_path / "topology.exe").touch()
    (tmp_path / "topology").touch()
    (tmp_path / "topology.py").write_text("print('fallback')")
    monkeypatch.setenv("UE5_DISABLE_BLOOD", "1")
    fit["run"](tmp_path, "topology")


def test_topology():
    pytest.importorskip("scipy")
    import numpy as np
    remap = runpy.run_path(str(ROOT / "tools/topology.py"))["remap"]
    vertices = np.eye(3)
    triangles = np.array([[0, 1, 2]])
    assert remap(vertices, vertices[::-1], triangles).tolist() == [[2, 1, 0]]
    with pytest.raises(ValueError, match="same pose"):
        remap(vertices, vertices + 5, triangles)


def test_workshop_sources():
    for script in ROOT.rglob("*.py"):
        source = script.read_text(encoding="utf8")
        compile(source, str(script), "exec")
        assert ":/Users/" not in source and ":/Projects/" not in source

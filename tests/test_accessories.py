"""The accessories a person file may name, without Blender."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "skills", "ue5-human", "scripts", "engine"))
import accessories


def ask(tmp_path, text):
    f = tmp_path / "ann.py"
    f.write_text(text)
    return accessories.chosen(str(f))


def test_names(tmp_path):
    assert ask(tmp_path, 'accessories = ["glasses", "beanie", "shoulder_bag"]') == ["glasses", "beanie", "shoulder_bag"]
    assert ask(tmp_path, "shoes = None") == []


@pytest.mark.parametrize("text, says", [('["monocle"]', "not in the wardrobe"), ('["cap", "beanie"]', "one hat"), ('["glasses", "sunglasses"]', "one pair"), ('["cap", "cap"]', "twice")])
def test_wrong(tmp_path, text, says):
    with pytest.raises(SystemExit, match=says):
        ask(tmp_path, "accessories = " + text)


def test_every_piece_is_whole():
    for name, what in accessories.WARDROBE.items():
        assert {"pack", "piece", "where", "tris", "kind", "colour"} <= set(what), name
        assert what["tris"] <= (8000 if what["where"] == "hip" else 4000), name
        assert ("hair" in what) == (what["where"] == "skull"), name
        assert "split" not in what or "other" in what, name

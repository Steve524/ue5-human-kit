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
        assert {"where", "tris", "kind", "colour"} <= set(what) and ("pack" in what) == ("piece" in what), name
        assert what["tris"] <= (8000 if what["where"] == "hip" else 4000), name
        assert ("hair" in what) == (what["where"] == "skull"), name
        assert "split" not in what or "other" in what, name


def opened(tmp_path, more):
    import person
    f = tmp_path / "ada.py"
    f.write_text("skin = 'young_caucasian_female'\nface = dict(seed=1)\nbody = dict(gender=0)\n" + more, encoding="utf-8")
    return person.load(str(f))[1]


def test_open_people_wear_them_too(tmp_path):
    import person
    spec = opened(tmp_path, 'hair = dict(style="bob")\naccessories = ["round_glasses", "cap", "shoulder_bag"]')
    assert spec["accessories"] == ["round_glasses", "cap", "shoulder_bag"]
    assert ("glasses02", "punkduck_glasses_modern_form") in person.packs(spec) and not any("hat" in piece for _, piece in person.packs(spec))    # the cap is made here: nobody to credit
    assert opened(tmp_path, "")["accessories"] == []


@pytest.mark.parametrize("more, why", [('hair = dict(style="afro")\naccessories = ["cap"]', "does not go under"), ('accessories = ["monocle"]', "wardrobe"),
                                       ('hair = dict(style="bob")\nheadress = True', "headress"), ('hair = dict(style="bob")\nheaddress = True\naccessories = ["beanie"]', "one head")])
def test_what_an_open_head_cannot_wear(tmp_path, more, why):
    import person
    with pytest.raises(person.Wrong, match=why):
        opened(tmp_path, more)


def test_every_style_a_hat_presses_down_is_one():
    import hair
    assert set(hair.UNDER) < set(hair.STYLES) and all(hair.STYLES[s]["way"] not in ("curl", "out", "drawn") for s in hair.UNDER)

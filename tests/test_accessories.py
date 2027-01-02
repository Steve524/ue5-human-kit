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
        if what["where"] == "hair":
            continue
        assert {"where", "tris", "kind", "colour"} <= set(what) and ("pack" in what) == ("piece" in what), name
        assert what["tris"] <= (8000 if what["where"] == "hip" else 4000), name
        assert ("hair" in what) == (what["where"] == "skull"), name
        assert "split" not in what or "other" in what, name


def test_what_lies_on_hair_is_in_the_kit():
    np = pytest.importorskip("numpy")
    drawn = {n: w for n, w in accessories.WARDROBE.items() if w["where"] == "hair"}
    assert set(drawn) == {"lace_headdress", "side_bows"}
    for name, what in drawn.items():
        folder = os.path.join(os.path.dirname(accessories.__file__), "clothes", name)
        with np.load(os.path.join(folder, "piece.npz")) as d:
            assert d["slots"].tolist() == list(what["slots"]) and d["slot"].max() == len(what["slots"]) - 1
            assert d["faces"].max() == len(d["points"]) - 1 and d["uv"].shape == (*d["faces"].shape, 2) and 2 * len(d["faces"]) <= what["tris"]
            assert len(d["turn"]) == len(d["on"]) and np.isfinite(d["points"]).all()
        for slot, (kind, _) in what["slots"].items():
            assert kind != "lace" or os.path.exists(os.path.join(folder, slot + "_colour.png")), name    # its holes are in there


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


@pytest.mark.parametrize("more, why", [('hair = dict()', "lies on hair"), ('hair = dict(style="bob")', "one head"), ('hair = dict(style="bob")\nheaddress = True', "both a headdress")])
def test_a_headdress_needs_hair_and_room(tmp_path, more, why):
    import person
    worn = '["lace_headdress", "cap"]' if why == "one head" else '["lace_headdress", "side_bows"]'
    with pytest.raises(person.Wrong, match=why):
        opened(tmp_path, more + "\naccessories = " + worn)


def test_hair_under_a_headdress_does_not_swing(tmp_path):
    assert opened(tmp_path, 'hair = dict(style="bob")')["swings"]
    assert not opened(tmp_path, 'hair = dict(style="bob")\naccessories = ["side_bows"]')["swings"]


def test_every_style_a_hat_presses_down_is_one():
    import hair
    assert set(hair.UNDER) < set(hair.STYLES) and all(hair.STYLES[s]["way"] not in ("curl", "out", "drawn") for s in hair.UNDER)

"""What a person file may say of hair, without Blender; and, where numpy is all it takes, the rules of the hairline."""
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "..", "skills", "ue5-human", "scripts", "engine")
sys.path.insert(0, ENGINE)
import hair


def test_filled():
    w = hair.wanted(dict(style="bob", melanin=.4))
    assert w["hair"]["style"] == "bob" and w["hair"]["melanin"] == .4 and w["hair"]["recede"] == 0
    assert w["beard"] is None and w["brows"]["style"] == "arched"


def test_beard_has_the_colour_of_the_hair_unless_it_says_otherwise():
    w = hair.wanted(dict(style="side", melanin=.9, white=.3, beard=dict(style="full", white=.8)), man=True)
    assert w["beard"]["melanin"] == .9 and w["beard"]["white"] == .8
    assert w["hair"]["recede"] > 0 and w["brows"]["style"] == "straight"


def test_bald_with_a_beard():
    w = hair.wanted(dict(beard="stubble", brows=None))
    assert w["hair"] is None and w["brows"] is None and w["beard"]["style"] == "stubble"


@pytest.mark.parametrize("said, says", [(dict(style="mullet"), "no style here"), (dict(style="bob", melanin=2), "between 0 and 1"), (dict(style="bob", colour=1), "does not know colour"),
                                        (dict(style="side", beard="bob"), "no style here"), (dict(style="bob", length=5), "between .3 and 2"), ("bob", "has to be a dict"), (dict(style="side", beard=4), "name of a style"), (dict(style="side", brows=["full"]), "name of a style"), (dict(part=2), "no style"),
                                        (dict(style="shag", part=1), "no part"), (dict(style="bob", tips="red"), "has to be a colour"), (dict(style="bob", tips=(1, 2, 0)), "has to be a colour")])
def test_wrong(said, says):
    with pytest.raises(ValueError, match=says):
        hair.wanted(said)


def test_dyed_ends_and_a_drawn_haircut():
    w = hair.wanted(dict(style="shag", tips=(.35, .03, .035), brows="arched"), man=True)
    assert w["hair"]["tips"] == (.35, .03, .035) and "tips" not in w["brows"]
    assert hair.wanted(dict(style="bob"))["hair"]["tips"] is None


def test_every_drawn_haircut_has_its_strands():
    np = pytest.importorskip("numpy")
    for name in (k for k, s in hair.STYLES.items() if s["way"] == "drawn"):
        with np.load(os.path.join(ENGINE, name + ".npz")) as d:
            n, m, _ = d["strands"].shape
            assert d["dyed"].shape == (n, m) and d["lock"].shape == (n,)
            assert set(d["lock"].tolist()) == set(range(len(d["many"]))) and (d["many"] > 0).all()
            assert np.bincount(d["lock"]).min() > 0 and np.abs(d["strands"]).max() < 30000    # a third of a metre, in hundredths of a millimetre


def test_marks_come_in_pairs():
    for name, (left, right) in hair.MARKS.items():
        assert len(left) == len(right), name
        assert max(left + right) < 11248, name
    for name in ("hairline", "cheek", "jaw", "mouth"):    # these end in the middle of the face, at one point for both sides
        assert any(hair.MARKS[name][0][i] == hair.MARKS[name][1][i] for i in (0, -1)), name


def test_reads_without_numpy_and_blender():
    r = subprocess.run([sys.executable, "-c", "import sys; sys.modules['numpy'] = sys.modules['bpy'] = None; import hair; print(len(hair.STYLES))"], cwd=ENGINE, capture_output=True, text=True)
    assert r.stdout.strip() == str(len(hair.STYLES)), r.stderr

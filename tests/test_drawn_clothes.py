"""The garments that were drawn for this kit: whether their files hold together, without Blender."""
import os
import sys

import pytest

np = pytest.importorskip("numpy")
ENGINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "skills", "ue5-human", "scripts", "engine")
sys.path.insert(0, ENGINE)
sys.path.insert(0, os.path.join(ENGINE, ".."))
import human
import person

DRAWN = {n: g for table in (person.SHIRTS, person.TROUSERS) for n, g in table.items() if str(g[0]).startswith("made/clothes/")}
SHOES = {n: (path,) for n, path in person.SHOES.items() if path.startswith("made/clothes/")}


@pytest.mark.parametrize("name", [*DRAWN, *SHOES])
def test_its_files_fit_each_other(name):
    made = {**DRAWN, **SHOES}[name]
    folder = os.path.join(ENGINE, made[0][len("made/"):])
    piece = os.path.basename(folder)
    with open(os.path.join(folder, piece + ".obj"), encoding="utf-8") as f:
        lines = f.read().splitlines()
    points = sum(x.startswith("v ") for x in lines)
    uv = np.array([x.split()[1:3] for x in lines if x.startswith("vt ")], float)
    used = {int(c.split("/")[0]) for x in lines if x.startswith("f ") for c in x.split()[1:]}
    assert used == set(range(1, points + 1)) and uv.min() >= 0 and uv.max() <= 1
    with open(os.path.join(folder, piece + ".mhclo"), encoding="utf-8") as f:
        bound = np.array([x.split() for x in f.read().split("verts 0\n")[1].splitlines()], float)
    assert len(bound) == points and bound[:, :3].max() < 13380    # MakeHuman's body has as many points
    assert np.allclose(bound[:, 3:6].sum(1), 1, atol=1e-3) and np.abs(bound[:, 6:]).max() < (.30 if name in SHOES else .15)    # a shaft is held by the foot
    with open(os.path.join(folder, piece + ".mhmat"), encoding="utf-8") as f:
        pictures = [x.split()[1] for x in f if "Texture " in x]
    assert pictures and all(os.path.exists(os.path.join(folder, x)) for x in pictures)
    if len(made) > 4 and made[4].get("frills"):
        with np.load(os.path.join(folder, "frills.npz")) as d:
            for k in d.files:
                assert d[k].shape[-1] == 3 and d[k][..., :2].min() >= 0 and d[k][..., :2].max() <= 1, k
                assert k == "buttons" or d[k].shape[1] % 6 == 1, k    # whole tiles of lace


@pytest.mark.parametrize("name", SHOES)
def test_a_pair_is_the_same_on_both_feet_and_stands_on_the_floor(name):
    folder = os.path.join(ENGINE, SHOES[name][0][len("made/"):])
    with open(os.path.join(folder, os.path.basename(folder) + ".obj"), encoding="utf-8") as f:
        p = np.array([x.split()[1:] for x in f if x.startswith("v ")], float)
    left, right = np.split(p, 2)
    assert np.allclose(left, right * (-1, 1, 1)) and left[:, 0].min() > 0 and abs(p[:, 1].min()) < .002


def test_a_change_to_a_drawn_garment_makes_its_wearers_anew():
    made = human.made_here(dict(shirt="made/clothes/puff_blouse", frills=True, trousers=None))
    assert "trims.py" in made and any(f.endswith(".mhclo") for f in made) and all(os.path.exists(os.path.join(ENGINE, f)) for f in made)
    assert human.made_here(dict(shirt="shirts01/clothes/x", trousers="pants01/clothes/y")) == []


def test_it_is_neither_fetched_nor_credited():
    spec = dict(shirt="made/clothes/puff_blouse", trousers=None, shoes="shoes01/clothes/z", skin="system/skins/w")
    assert person.packs(spec) == [("shoes01", "z"), ("system", "w")]

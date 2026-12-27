"""Rules that must hold for any input. Needs no Blender: python -m pytest tests  (pip install numpy hypothesis pytest)"""
import importlib.util
import json
import os
import sys
import zipfile

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from hypothesis.extra.numpy import arrays

SKILL = os.path.join(os.path.dirname(__file__), "..", "skills", "ue5-human")
sys.path[:0] = [os.path.join(SKILL, "scripts"), os.path.join(SKILL, "scripts", "engine")]
import bake
import human
import person
import raster

sheets = st.tuples(st.integers(1, 24), st.integers(1, 24)).flatmap(lambda s: st.tuples(arrays(np.float32, (*s, 3), elements=st.floats(0, 1, width=32)), arrays(bool, s)))


@given(sheets, st.integers(0, 8))
def test_spread_keeps_what_is_known_and_invents_no_colour(sheet, steps):
    image, seen = sheet
    out = raster.spread(image, seen, steps)
    assert np.array_equal(out[seen], image[seen])
    if seen.any() and steps:
        reached = (out != image).any(2)
        assert (out[reached] >= image[seen].min(0) - 1e-5).all() and (out[reached] <= image[seen].max(0) + 1e-5).all()


def slowly(image, seen, steps):
    """What spread means, one pixel at a time."""
    h, w = seen.shape
    image, seen = image.copy(), seen.copy()
    for _ in range(steps):
        was, known = image.copy(), seen.copy()
        for y, x in np.argwhere(~known):
            near = [n for n in (((y - 1) % h, x), ((y + 1) % h, x), (y, (x - 1) % w), (y, (x + 1) % w)) if known[n]]
            if near:
                image[y, x], seen[y, x] = sum(was[n] for n in near) / len(near), True
    return image


@settings(max_examples=40, deadline=None)
@given(sheets, st.integers(0, 5))
def test_spread_is_the_slow_one(sheet, steps):
    assert np.allclose(raster.spread(*sheet, steps), slowly(*sheet, steps), atol=1e-5)


@given(st.integers(0, 99), st.integers(1, 4))
def test_noise_does_not_depend_on_the_company_a_place_keeps(seed, octaves):
    q = np.random.default_rng(seed).random((60001, 3), np.float32)[:: 1 if seed < 3 else 500]
    whole = raster.noise(q, .01, seed, octaves)
    assert np.array_equal(whole[5:12], raster.noise(q[5:12], .01, seed, octaves)) and whole.min() >= 0 and whole.max() <= 1


# --- What Blood does ----------------------------------------------------------------------------------------------------------------------
sums = pytest.mark.skipif(not bake.LIB, reason="bake.dll does not load here")


def both(what):
    """The same call with Blood and with numpy."""
    lib, fast = bake.LIB, what()
    try:
        bake.LIB = None
        return fast, what()
    finally:
        bake.LIB = lib


@sums
@settings(deadline=None)
@given(st.integers(0, 10 ** 6), st.integers(3, 70), st.integers(3, 70), st.integers(1, 4))
def test_blood_paints_what_numpy_does(seed, w, h, deep):
    rng = np.random.default_rng(seed)
    image, xy = rng.random((h, w, deep), np.float32), rng.uniform(-9, 80, (90, 2)).astype(np.float32)
    corners, values, high = np.arange(90).reshape(-1, 3), rng.random((90, deep), np.float32), np.repeat(rng.random(30, np.float32), 3)
    uv, q = rng.uniform(-.1, 1.1, (50, 2)), rng.normal(0, .3, (50, 3))
    for what in (lambda: raster.draw(xy, corners, (w, h), values), lambda: raster.draw(xy, corners, (w, h), values, high), lambda: (raster.spread(image, image[..., 0] > .8, 5),), lambda: (raster.blur(image, 2.2),),
                 lambda: (raster.sample(image, uv), raster.sample(image, uv.astype(np.float32))), lambda: (raster.noise(q, (.01, .02, .3), seed % 99, 3),)):
        for a, b in zip(*both(what)):
            assert np.array_equal(a, b)


@sums
def test_nearest_place_and_cloth():
    rng = np.random.default_rng(1)
    p, corners, spots = rng.random((60, 3), np.float32), rng.integers(0, 60, (200, 3)).astype(np.int32), rng.uniform(-.5, 1.5, (300, 3)).astype(np.float32)
    out = np.empty((300, 4), np.float32)
    bake.call("bake_nearest", p, corners, spots, out)
    shares = rng.dirichlet((.4, .4, .4), 4000)    # no place on any triangle is nearer
    on = (p[corners][:, None] * shares[None, :, :, None]).sum(2).reshape(-1, 3)
    least = np.array([np.linalg.norm(on - s, axis=1).min() for s in spots])
    assert (out[:, 3] <= least + 1e-5).all() and (least - out[:, 3]).max() < .02
    at = (p[corners[out[:, 0].astype(int)]] * np.stack([1 - out[:, 1] - out[:, 2], out[:, 1], out[:, 2]], 1)[..., None]).sum(1)
    assert np.allclose(np.linalg.norm(at - spots, axis=1), out[:, 3], atol=1e-5)
    with pytest.raises(RuntimeError, match="bake_nearest"):    # a fault inside is an error here, not a crash or a wrong answer
        bake.call("bake_nearest", p, corners + 60, spots, out)


# --- Person files -------------------------------------------------------------------------------------------------------------------------
GOOD = dict(source="'" + "a1" * 16 + "'", head="dict(eyes=((1, 2), (3, 4)), cut=((1, 2), (3, 4)), hairy=lambda c, sat, X, Y, Z: c < .3, hair=((.1,) * 3, (.2,) * 3, .1))", body="dict(gender=0)")


def written(folder, name="ann", **more):
    path = os.path.join(folder, name + ".py")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(f"{k} = {v}" for k, v in {**GOOD, **more}.items() if v is not None))
    return path


def test_every_garment_is_complete(tmp_path):
    for table, slot in ((person.SHIRTS, "shirt"), (person.TROUSERS, "trousers"), (person.SHOES, "shoes")):
        for name in table:
            _, spec = person.load(written(tmp_path, **{slot: repr(name)}))
            assert all(set(spec[k]) == {"shirt", "trousers"} for k in ("cloth", "slack", "hem"))
            assert {p for p, _ in person.packs(spec)} <= {"system", *human.KINDS}


@pytest.mark.parametrize("change", (dict(source="'abc'"), dict(body="dict()"), dict(body="dict(gender=0, wieght=1)"), dict(shirt="'cape'"), dict(sirt="'tee'"), dict(head="dict()"), dict(head=None), dict(skin="'fair'"), dict(head=GOOD["head"][:-1] + ", tail=True)"), dict(head=GOOD["head"][:-1] + ", gloss=True)"), dict(head=GOOD["head"][:-1] + ", comb=.5)"),
                                    dict(head=GOOD["head"][:-1] + ", waste=3)"), dict(mud="'lots'"), dict(shirt_colour="'red'"), dict(shirt_colour="(1, 2)"), dict(body="dict(gender=0, race='asian')"), dict(body="dict(gender='woman')"), dict(body="None"), dict(slack="dict(shirt='loose')"), dict(shape="{'x': 'big'}"),
                                    dict(shirt_colour="('r', 'g', 'b')"), dict(head=GOOD["head"][:-1] + ", moves=[1, 2])"), dict(head=GOOD["head"][:-1] + ", moves=[((0, 0), (0, 0, 0), (1, 1, 1))])")))
def test_a_wrong_file_is_refused_in_one_sentence(tmp_path, change):
    with pytest.raises(person.Wrong) as e:
        person.load(written(tmp_path, **change))
    assert "\n" not in str(e.value) and len(str(e.value)) > 15


def test_the_template_and_the_example_are_understood(tmp_path):
    path = tmp_path / "ann.py"
    path.write_text(human.TEMPLATE.format(who="ann", uid="a1" * 16, name="n", author="a", licence="CC0"), encoding="utf-8")
    person.load(str(path))
    for f in os.listdir(os.path.join(SKILL, "people")):
        person.load(os.path.join(SKILL, "people", f))


# --- What comes from outside --------------------------------------------------------------------------------------------------------------
@given(st.text("0123456789abcdef", min_size=32, max_size=32), st.sampled_from(("", "https://sketchfab.com/3d-models/", "https://sketchfab.com/3d-models/some-name-")), st.sampled_from(("", "/", "?utm=1", "#x")))
def test_a_model_is_known_by_address_or_id(uid, before, after):
    assert human.model_id(before + uid + after) == uid


@given(st.text(max_size=31))
def test_nothing_else_is_a_model(said):
    with pytest.raises(SystemExit):
        human.model_id(said)


@pytest.mark.parametrize("name", ("../out.txt", "a/../../out.txt", "/out.txt"))
def test_an_archive_cannot_write_outside_its_folder(tmp_path, name):
    z = tmp_path / "z.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr(name, "x")
    with pytest.raises(SystemExit):
        human.unpack(str(z), str(tmp_path / "to"))
    assert not (tmp_path / "out.txt").exists() and not (tmp_path / "to").exists()


@pytest.mark.parametrize("licence", ("CC Attribution-NonCommercial", "CC Attribution-NoDerivs", "Free Standard", "none"))
def test_a_licence_that_forbids_a_changed_copy_is_refused(tmp_path, monkeypatch, licence):
    monkeypatch.setattr(human, "ask", lambda *a: dict(name="n", license=dict(label=licence), viewerUrl="u", user=dict(displayName="d")))
    with pytest.raises(SystemExit, match="licence"):
        human.fetch(dict(assets=str(tmp_path)), "a1" * 16, "x.zip")


@pytest.mark.parametrize("licence, author, fine", (("CC-BY", "Ann", True), ("CC BY 4.0", "Ann", True), ("CC_by", "Ann", True), ("CC0", "", True), ("CC-BY", "", False), ("CC-BY", "unknown", False), ("CC-BY-NC", "Ann", False), ("CC BY-ND", "Ann", False), ("AGPL3", "Ann", False), ("", "Ann", False)))
def test_credits_pass_only_free_pieces_with_a_maker(tmp_path, licence, author, fine):
    os.makedirs(tmp_path / "sources" / "s"), os.makedirs(tmp_path / "packs" / "p" / "packs")
    (tmp_path / "sources" / "s" / "source.json").write_text(json.dumps(dict(name="N", author="Head Maker", licence="CC Attribution", url="http://u")))
    (tmp_path / "packs" / "p" / "packs" / "p.json").write_text(json.dumps(dict(x_shirt=dict(author=author, license=licence, source="http://s"))))
    lines, lacking = human.credits(dict(assets=str(tmp_path)), "s", [("p", "x_shirt"), ("p", "y_shoes")])
    assert "Head Maker" in "".join(lines) and "p/y_shoes" in lacking and ("p/x_shirt" not in lacking) == fine and (author in "".join(lines) or not fine)

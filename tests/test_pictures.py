"""People made from pictures: the parts that need neither Blender nor the face finder."""
import argparse
import contextlib
import json
import os
import sys

import numpy as np
import pytest

SKILL = os.path.join(os.path.dirname(__file__), "..", "skills", "ue5-human")
sys.path[:0] = [os.path.join(SKILL, "scripts"), os.path.join(SKILL, "scripts", "engine")]
import figure
import likeness
import person

OPEN = '''skin = "young_asian_female"
body = dict(gender=0)
'''


def written(tmp_path, more, *pictures):
    for p in pictures:
        (tmp_path / p).write_bytes(b"x")
    path = tmp_path / "ada.py"
    path.write_text(OPEN + more, encoding="utf-8")
    return str(path)


def test_a_picture_stands_in_for_the_face(tmp_path):
    _, spec = person.load(written(tmp_path, 'pictures = dict(front="a.png", body="b.png")\n', "a.png", "b.png"))
    assert set(spec["pictures"]) == {"front", "body"} and all(os.path.isfile(p) for p in spec["pictures"].values())


def test_people_without_pictures_have_none(tmp_path):
    assert person.load(written(tmp_path, "face = dict(seed=2)\n"))[1]["pictures"] == {}


@pytest.mark.parametrize("more, why", [
    ('pictures = dict(front="gone.png")', "there is no"), ('pictures = dict(side="a.png")\nface = dict(seed=1)', "beside a front"), ('pictures = dict(face="a.png")', "does not know face"),
    ('pictures = dict(front="a.png", body_side="a.png")', "beside body"), ('pictures = "a.png"', "has to be a dict"), ('pictures = dict(front="a.png")\nface = dict(seed=1)', "comes from pictures")])
def test_wrong_pictures_are_refused_in_one_sentence(tmp_path, more, why):
    with pytest.raises(person.Wrong, match=why):
        person.load(written(tmp_path, more, "a.png"))


def test_a_cameras_slopes_are_how_its_pixels_change():
    rng = np.random.default_rng(3)
    p, moves = rng.normal(0, .07, (9, 3)), rng.normal(0, .01, (2, 9, 3))
    view = likeness.View(likeness.spin(np.array((.2, -.1, .5))), 2000, (400, 500), .8)
    J, e = view.slope(p, moves), 1e-5
    for i in range(2):
        assert np.allclose((view(p + e * moves[i])[0] - view(p)[0]) / e, J[i], rtol=1e-3, atol=.05)
    for i in range(6):
        step = e * (np.arange(6) == i)
        assert np.allclose((view.moved(step)(p)[0] - view(p)[0]) / e, J[2 + i], rtol=1e-3, atol=.5)


def test_a_camera_is_found_again():
    p = np.random.default_rng(4).normal(0, .07, (60, 3))
    true = likeness.View(likeness.spin(np.array((.1, .05, .6))), 1800, (300, 420), 50)
    got = likeness.start(true(p)[0], p, np.ones(60), 50)
    assert np.allclose(got.R, true.R, atol=.01) and abs(got.scale / 1800 - 1) < .01 and np.allclose(got.at, (300, 420), atol=2)


def test_the_outline_is_met_straight_out_of_each_point():
    goal, ok = likeness.across(np.array(((10., 0.), (10., 20.))), np.array(((7., 5.), (12., 9.), (7., 40.))), np.array(((1., 0.),) * 3), 6)
    assert ok.tolist() == [True, True, False] and np.allclose(goal[:2], ((10, 5), (10, 9)))


def body(hips):
    """Rows of a paper doll: trunk, two arms held off, two legs."""
    out = []
    for i in range(figure.ROWS):
        q = i / figure.ROWS
        trunk = .05 if q < .14 else .10 if q < .30 else .07 + (hips - .07) * np.clip((q - .36) / .10, 0, 1)
        out.append([(-.09, -.02), (.02, .09)] if q > .50 else [(-.25, -.2), (-trunk, trunk), (.2, .25)] if q > .2 else [(-trunk, trunk)])
    return out


def test_girths_are_read_where_a_body_has_them():
    m = figure.measures(body(.11))
    assert m["bust"] == pytest.approx(20) and m["waist"] == pytest.approx(14, abs=.2) and m["hips"] == pytest.approx(22, abs=.2) and m["thigh"] == pytest.approx(7)
    assert np.isnan(m["hips_deep"])


def test_thighs_that_touch_are_measured_too():
    rows = body(.11)
    for i in range(figure.ROWS // 2, int(figure.ROWS * .64)):
        rows[i] = [(-.09, .09)]
    m = figure.measures(rows)
    assert m["hips"] == pytest.approx(22, abs=.2) and m["thigh"] == pytest.approx(9)


def test_a_body_that_cannot_be_measured_is_never_the_best(monkeypatch):
    whole = figure.measures(body(.10))
    monkeypatch.setattr(figure, "rows", lambda p, t, side=False: float(p[0]))
    monkeypatch.setattr(figure, "measures", lambda f, s=None: None if f < .5 else {**whole, "hips": 20.5})
    weight, _, _ = figure.like(whole, lambda w: (np.array([w]), [np.zeros(1)] * 5, [np.zeros(1)] * 5), None, .1)
    assert weight >= .5


def test_a_skirt_hides_the_legs_and_says_so():
    assert figure.measures([[(-.1, .1)]] * figure.ROWS) is None


def test_the_reader_finds_the_nose_and_the_person():
    cv2 = pytest.importorskip("cv2")
    import pictures
    im = np.full((900, 700, 3), 235, np.uint8)
    cv2.ellipse(im, (330, 420), (190, 270), 0, 0, 360, (90, 110, 160), -1)
    cv2.fillPoly(im, [np.array(((500, 380), (575, 470), (500, 490)))], (90, 110, 160))
    line, side = pictures.side_line(im, "side")
    assert side == 1 and abs(line[:, 0].max() - 575) < 12
    line, side = pictures.side_line(im[:, ::-1].copy(), "side")
    assert side == -1 and abs(line[:, 0].min() - 124) < 12


def test_a_fringe_is_not_taken_for_skin():
    pytest.importorskip("cv2")
    import pictures
    skin, hair = (144, 156, 223), (36, 35, 47)    # blue first
    im, at = np.full((600, 600, 3), skin, np.uint8), np.zeros((478, 2))
    at[pictures.TOP], at[pictures.CHIN] = (300, 100), (300, 500)
    for i, k in enumerate(pictures.BARE):
        at[k] = 60 + 120 * (i % 5), 150 + 100 * (i // 5)
    want = pictures.colours(im, at)["skin"]
    for k in pictures.BARE[-6:-1]:    # over the forehead
        x, y = at[k].astype(int)
        im[y - 20:y + 21, x - 20:x + 21] = hair
    for k in pictures.BARE[2:6]:    # a cheek in shade is still skin, and is not what the fringe tips it to
        x, y = at[k].astype(int)
        im[y - 20:y + 21, x - 20:x + 21] = (118, 128, 183)
    assert np.allclose(pictures.colours(im, at)["skin"], want, atol=.02)


def eyed(line, iris=1.):
    """A drawn pair of eyes, blue first, and the finder's points for it. line: how thick the line along the upper lids is, in pixels."""
    cv2 = pytest.importorskip("cv2")
    import pictures
    im, at = np.full((600, 600, 3), (150, 170, 225), np.uint8), np.full((478, 2), 300.)
    at[pictures.TOP], at[pictures.CHIN] = (300, 60), (300, 560)
    at[[50, 280, 205, 425]] = (200, 400), (400, 400), (210, 420), (390, 420)
    for way, x, middle, lid in ((-1, 180, 468, (133, 173, 157, 158, 159, 160, 161, 246, 33)), (1, 420, 473, (362, 398, 384, 385, 386, 387, 388, 466, 263))):
        t = np.linspace(-1, 1, 9)
        edge = np.stack([x + way * t * 50, 300 - 26 * np.cos(t * np.pi / 2)], 1)
        low = np.stack([x + way * t[::-1] * 50, 300 + 18 * np.cos(t * np.pi / 2)], 1)
        cv2.fillPoly(im, [np.concatenate([edge, low]).astype(np.int32)], (235, 235, 235))
        r = int(24 * iris)
        inside = np.zeros(im.shape[:2], np.uint8)
        cv2.fillPoly(inside, [np.concatenate([edge, low]).astype(np.int32)], 1)
        disc = cv2.circle(np.zeros_like(inside), (x, 300), r, 1, -1) & inside
        im[disc > 0] = (60, 110, 90)
        if line:
            cv2.fillPoly(im, [np.concatenate([edge, edge[::-1] - (0, line)]).astype(np.int32)], (12, 10, 12))
            end = edge[-1] - (way * 12, 8 + line / 2)
            cv2.line(im, tuple(end.astype(int).tolist()), (int(end[0] + way * 34), int(end[1] + 4)), (12, 10, 12), max(2, line // 2))
        at[list(lid)], at[middle] = edge, (x, 300)
        at[middle + 1:middle + 5] = np.array((x, 300)) + 23 * np.array(((1, 0), (0, 1), (-1, 0), (0, -1)))
    return pictures, im, at


def test_a_line_drawn_along_the_lids_is_measured():
    pictures, im, at = eyed(line=12)
    im[230:290, 172:182] = (30, 25, 30)    # a strand of hair across one of them
    found = pictures.liner(im, at)
    assert found and len(found) == 2
    for top, low in found:
        thick = np.array(low)[10:45, 1] - np.array(top)[10:45, 1]
        assert 9 < np.median(thick) < 18 and thick.max() < 22


def test_bare_lids_have_no_line():
    pictures, im, at = eyed(line=0)
    assert pictures.liner(im, at) is None
    pictures, im, at = eyed(line=2)    # lashes
    assert pictures.liner(im, at) is None


@pytest.mark.parametrize("iris", (1., 1.25))
def test_an_iris_is_as_large_as_it_is_drawn(iris):
    pictures, im, at = eyed(line=0, iris=iris)
    got = pictures.irises(im, at)
    assert abs(got["size"] - 24 * iris / 240) < .008
    assert got["colour"][1] > got["colour"][0]    # green stays green


def test_eyes_take_the_pictures_colour_unless_told(tmp_path):
    _, spec = person.load(written(tmp_path, 'pictures = dict(front="a.png")\n', "a.png"))
    assert spec["eyes"]["seen"]
    _, spec = person.load(written(tmp_path, 'pictures = dict(front="a.png")\neyes = dict(colour=(.1, .1, .1))\n', "a.png"))
    assert not spec["eyes"]["seen"]
    assert not person.load(written(tmp_path, "face = dict(seed=2)\n"))[1]["eyes"]["seen"]


def test_gnms_shape_goes_with_a_front_picture_on_the_open_route(tmp_path):
    _, spec = person.load(written(tmp_path, 'pictures = dict(front="a.png", gnm="a.npz")\n', "a.png", "a.npz"))
    assert spec["pictures"]["gnm"].endswith("a.npz")
    with pytest.raises(person.Wrong, match="front"):
        person.load(written(tmp_path, 'pictures = dict(body="a.png", gnm="a.npz")\nface = dict(seed=1)\n', "a.png", "a.npz"))


def test_every_point_of_the_kits_head_has_a_place_on_gnms():
    np = pytest.importorskip("numpy")
    with np.load(os.path.join(os.path.dirname(person.HEADS), "..", "..", "fitting", "gnm_places.npz")) as d:
        assert d["at"].shape == d["share"].shape == (11248, 3) and len(d["near"]) == 11248
        assert np.allclose(d["share"].sum(1), 1, atol=.01) and d["near"].mean() > .6


def test_a_busy_ground_is_refused():
    pytest.importorskip("cv2")
    import pictures
    with pytest.raises(SystemExit, match="not plain"):
        pictures.person(np.random.default_rng(1).integers(0, 255, (400, 300, 3), np.uint8).repeat(4, 0).repeat(4, 1), "body")


META = '''preset = "Sunita"
body = dict(gender=0, height=168)
hair = dict(style="Hair_M_BobSlick")
'''


def meta(tmp_path, more):
    (tmp_path / "a.png").write_bytes(b"x")
    path = tmp_path / "ada.py"
    path.write_text(META + more, encoding="utf-8")
    return person.load(str(path))[1]


def test_a_metahuman_takes_pictures_too(tmp_path):
    spec = meta(tmp_path, 'pictures = dict(front="a.png", body="a.png")\nface = dict(mix=dict(Vivian=.3), ears=2.)\n')
    assert set(spec["pictures"]) == {"front", "body"} and "pictures" not in spec["person"]
    assert meta(tmp_path, "")["pictures"] == {}


def test_uneven_and_pictures_are_not_mixed_on_a_metahuman(tmp_path):
    with pytest.raises(person.Wrong, match="uneven"):
        meta(tmp_path, 'pictures = dict(front="a.png")\nface = dict(uneven=.5)\n')


def test_new_pictures_make_a_new_body_and_new_hair_does_not(tmp_path, monkeypatch):
    import human
    monkeypatch.setattr(human, "version", lambda h: "5.9")
    monkeypatch.setattr(human, "person_file", lambda who: os.path.abspath(__file__))
    picture = tmp_path / "a.png"
    picture.write_bytes(b"one")
    person_ = dict(preset="Sunita", face={}, skin={}, eyes={}, body={}, hair={}, accessories=[])
    stamps = lambda hair, **more: human.stamps_meta({}, "ada", dict(person=dict(person_, hair=hair), body_is=dict(shirt=None), grooms=dict(Hair="a"), **more))
    plain, first, dyed = stamps({}), stamps({}, pictures=dict(front=str(picture))), stamps(dict(melanin=1), pictures=dict(front=str(picture)))
    picture.write_bytes(b"two")
    assert first["body"] != plain["body"] and first["body"] == dyed["body"] != stamps({}, pictures=dict(front=str(picture)))["body"]


def test_points_on_a_metahumans_head_go_where_they_are_drawn():
    import meta_like
    rng = np.random.default_rng(2)
    p = rng.uniform(-.05, .05, (400, 3))
    here, sure = p[:60], np.full(60, 800.)
    goal = here * 1.05 + (.002, 0, -.001)
    out = meta_like.drawn(np.r_[p, [[0, .4, 0]]], here, goal, sure)
    assert np.abs(out[:60] - goal).max() < 2e-4 and np.allclose(out[-1], (0, .4, 0), atol=1e-6)    # the back of the head stays
    turn, size, shift = meta_like.laid(here, goal, sure)
    assert abs(size - 1.05) < 1e-6 and np.allclose(here @ turn * size + shift, goal)


def test_a_place_on_the_skins_picture_is_found_in_its_triangle():
    import meta_like
    uv = np.array((((0, 0), (1, 0), (0, 1)), ((1, 0), (1, 1), (0, 1))), float)
    which, share = meta_like.spots(uv, np.array(((0, 1, 2), (1, 3, 2))), np.array(((.25, .25), (.9, .8))))
    assert which.tolist() == [[0, 1, 2], [1, 3, 2]] and np.allclose((share[1][:, None] * uv[1]).sum(0), (.9, .8))


def test_girths_grow_by_what_the_picture_shows():
    import meta_like
    k = meta_like.wider(dict(waist=11., waist_deep=np.nan, hips=9., bust=30.), dict(waist=10., waist_deep=8., hips=10., bust=10.))
    assert k == dict(Chest=1.18, Waist=pytest.approx(1.1), Hip=pytest.approx(.9))


def test_heavy_legs_are_measured_one_by_one():
    import figure
    body = [[[-.13, .13]]] * 108 + [[[-.128, -.01], [.01, .128]]] * 92
    assert figure.measures(body)["thigh"] == pytest.approx(11.8)


def test_a_shadow_that_joins_the_feet_does_not_close_the_legs():
    pytest.importorskip("cv2")
    import figure
    import pictures
    im = np.full((1100, 700, 3), 230, np.uint8)
    im[50:550, 250:450] = 60    # head and trunk
    im[520:1050, 250:335] = im[520:1050, 365:450] = 60
    im[300:320, 340:352] = 230    # a pale button
    im[1035:1055, 230:470] = 150    # the shadow
    on = pictures.person(im, "body")
    assert not on[800, 350] and on[310, 345] and on[800, 300]
    legs = pictures.rows(im, "body")[150]
    assert len(legs) == 2 and figure.stretches(on[800]) == [(250, 335), (365, 450)]


@pytest.mark.parametrize("lacking", ([], ["shoes02/x"]))
def test_a_check_of_an_open_person_runs_to_its_end_and_tells_the_likeness(tmp_path, monkeypatch, lacking):
    """Everything heavy is left out: what is tried is that check_open() still has all it calls, and that no finding gets lost."""
    import human
    out = tmp_path / "ada"
    out.mkdir()
    fine = [dict(what="maps", ok=True, says="all there")]
    (out / "measured.json").write_text(json.dumps(fine))
    (out / "ada_unreal.json").write_text("{}")
    for name in ("need_packs", "need_face", "staged", "write_credits", "twice"):
        monkeypatch.setattr(human, name, lambda *a, **k: None)
    monkeypatch.setattr(human, "photographed", lambda *a: [])
    monkeypatch.setattr(human, "HUMANS", str(tmp_path))
    monkeypatch.setattr(human, "stamps_open", lambda *a: dict(checked="x"))
    monkeypatch.setattr(human, "workshop", lambda *a: contextlib.nullcontext("p"))
    monkeypatch.setattr(human, "open_credits", lambda *a: ([], lacking))
    monkeypatch.setattr(human, "judged_open", lambda *a: [])
    monkeypatch.setattr(human, "in_one", lambda have: False)
    monkeypatch.setattr(human, "alike", lambda *a: dict(what="likeness", ok=True, says="near"))
    human.check_open(argparse.Namespace(who="ada"), dict(assets=""), "ada.py", dict(packs=[], pictures=dict(front="a.png")))
    assert [f["what"] for f in json.loads((out / "measured.json").read_text())] == ["maps", "likeness"]


@pytest.mark.parametrize("seen, tone, red", (((.565, .389, .340), .20, .72), ((.518, .314, .262), .42, .62)))
def test_the_skin_of_a_picture_is_found_among_epics(seen, tone, red):
    """Two MetaHumans of known settings, as their pictures show them."""
    import meta_like
    got = meta_like.skin_of(seen)
    assert abs(got["tone"] - tone) < .1 and abs(got["red"] - red) < .16


def test_pink_paint_is_not_taken_for_a_tan():
    import meta_like
    assert meta_like.skin_of((.621, .309, .273))["tone"] < .22    # a pale drawn face: as light in red as a MetaHuman of .16


def standing(waist, thigh=.14):
    """A body of boxes as rows see it: trunk, two legs, arms held off. Points, triangles, how much each is of an arm."""
    quads, arm = [], []
    def tube(x, wide, deep, low, high, of):
        z = np.linspace(low, high, 60)
        for a, b in zip(z, z[1:]):
            w0, w1 = (wide(k) if callable(wide) else wide for k in (a, b))
            for y in (-deep / 2, deep / 2):
                quads.append([(x - w0 / 2, y, a), (x + w0 / 2, y, a), (x + w1 / 2, y, b), (x - w1 / 2, y, b)])
            for s in (-1, 1):
                quads.append([(x + s * w0 / 2, -deep / 2, a), (x + s * w0 / 2, deep / 2, a), (x + s * w1 / 2, deep / 2, b), (x + s * w1 / 2, -deep / 2, b)])
            arm.extend([of] * 4)
    tube(0, lambda z: .34 - (.34 - waist) * np.exp(-((z - 1.10) / .08) ** 2), .20, .82, 1.42, 0)
    tube(0, .15, .18, 1.42, 1.72, 0)
    for s in (-1, 1):
        tube(s * .10, thigh, .15, 0, .84, 0), tube(s * .30, .08, .08, .80, 1.36, 1)
    n = np.arange(len(quads) * 4).reshape(-1, 4)
    return np.array(quads, float).reshape(-1, 3), np.concatenate([n[:, :3], n[:, [0, 2, 3]]]), np.repeat(arm, 4).astype(float)


def test_a_waist_is_drawn_in_as_the_picture_has_it_and_the_rest_stays():
    import figure
    p, tris, arm = standing(.29)
    like, t, _ = standing(.23)
    q = figure.reshaped(p, arm, tris, figure.rows(like, t), figure.rows(like, t, True))
    want, was, now = (figure.measures(figure.rows(a, tris))["waist"] for a in (like, p, q))
    assert abs(now - want) < .35 * abs(was - want)
    still = (arm > .5) | (p[:, 2] > 1.40) | (p[:, 2] < .05)
    assert np.abs(q - p)[still].max() < .002 and np.abs(q - p).max() < .06


def test_a_picture_without_legs_apart_reshapes_nobody():
    import figure
    p, tris, arm = standing(.29)
    assert figure.reshaped(p, arm, tris, [[[-.1, .1]]] * 200) is None


def test_hips_that_narrow_and_thighs_that_do_not_leave_no_step():
    """Every number was right once, and each hip had a notch."""
    import figure
    p, tris, arm = standing(.29)
    like, t, _ = standing(.23, .17)
    q = figure.reshaped(p, arm, tris, figure.rows(like, t))
    outer = (abs(p[:, 0]) > .15) & (arm < .5) & (p[:, 2] < 1.2)
    moved, high = (abs(q[:, 0]) - abs(p[:, 0]))[outer], p[outer, 2]
    line = np.array([moved[abs(high - z) < .012].mean() for z in np.arange(.15, 1.15, .02) if (abs(high - z) < .012).any()])
    assert np.abs(np.diff(line)).max() < .006    # metres, from one hand's breadth to the next


def test_a_straight_back_has_no_waist_to_lay_on_another():
    import figure
    p, tris, _ = standing(.34)
    assert not figure.ladder(figure.rows(p, tris))["slim"] and figure.ladder(figure.rows(*standing(.23)[:2]))["slim"]

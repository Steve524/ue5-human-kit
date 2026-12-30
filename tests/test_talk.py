"""Speech: what a face does while a sound is heard. Needs no Blender and no Rhubarb."""
import ast
import os
import sys

import numpy as np
import pytest

SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "skills", "ue5-human", "scripts")
sys.path[:0] = [SCRIPTS, os.path.join(SCRIPTS, "engine")]
import bake
import human
import talk

lib = pytest.mark.skipif(not bake.LIB, reason="Blood's library does not load here")
RATE = 16000
CUES = [(0, "X"), (.4, "C"), (.62, "A"), (.70, "D"), (.95, "F"), (1.2, "A"), (1.26, "B"), (1.5, "G"), (1.6, "C"), (1.8, "X"), (2.6, "E"), (3.1, "X")]


def said(cues=CUES, seed=3, lasts=4.):
    t = np.arange(int(RATE * lasts)) / RATE
    return talk.face(np.sin(t * 900) * (.2 + .2 * np.sin(t * 9) ** 2), RATE, cues, seed)


def move(rows, name, t):
    return rows[round(t * talk.FPS), talk.MOVES.index(name)]


@lib
def test_lips_meet_for_every_m_b_and_p_however_short():
    rows = said()
    for a, b in ((.62, .70), (1.2, 1.26)):
        row = (a + b) / 2 - .035    # a mouth is there a little before the sound
        assert move(rows, "jaw", row) < .06 and move(rows, "press", row) > .2, a
    assert move(rows, "jaw", .82) > .2 and move(rows, "pucker", 1.05) > .25 and move(rows, "roll_lower", 1.52) > .3


@lib
def test_a_face_begins_and_ends_at_rest_and_never_goes_too_far():
    rows = said()
    assert not rows[0].any() and not rows[-1].any() and rows.min() >= 0 and rows.max() <= 1
    assert np.abs(np.diff(rows, axis=0)).max() < .75    # it blinks fast, but nothing jumps from one frame to the next
    assert rows[:, talk.MOVES.index("blink")].max() > .9
    assert np.array_equal(rows, said()) and not np.array_equal(rows, said(seed=4))


@lib
@pytest.mark.parametrize("cues, lasts", [([(0, "X")], .3), ([(0, "A")], 1.), ([(0, "D"), (9, "X")], 1.), ([(i * .05, "ABCDEFGHX"[i % 9]) for i in range(80)], 4.)])
def test_odd_recordings_do_not_break_it(cues, lasts):
    rows = said(cues, lasts=lasts)
    assert np.isfinite(rows).all() and rows.min() >= 0 and rows.max() <= 1


def tables():
    with open(os.path.join(SCRIPTS, "unreal", "speech.py"), encoding="utf-8") as f:
        body = [n for n in ast.parse(f.read()).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("BOTH", "FOUR", "OPEN", "EPIC", "FURTHER")]
    out = {}
    exec(compile(ast.Module(body, []), "speech", "exec"), out)
    return out


def test_every_move_is_known_on_both_routes():
    t = tables()
    assert tuple(t["OPEN"]) == talk.MOVES == tuple(t["EPIC"]) and set(t["FURTHER"]) < set(talk.MOVES)
    for route in ("OPEN", "EPIC"):
        names = [n for x in t[route].values() for n in x]
        assert len(set(names)) == len(names), route    # two moves on one curve: the second would wipe the first


def test_blood_counts_as_many_moves():
    with open(os.path.join(os.path.dirname(__file__), "..", "native", "talk.blood"), encoding="utf-8") as f:
        assert f"const MOVES: u64 = {len(talk.MOVES)}" in f.read()


def test_the_listener_is_pinned_for_every_system():
    assert set(human.LISTENERS) == {"Windows", "macOS", "Linux"} and all(len(h) == 64 for h in human.LISTENERS.values())

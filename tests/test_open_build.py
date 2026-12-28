"""What the open route's scripts for Unreal work out by themselves, without an Unreal."""
import ast
import math
import os
import random
import sys

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "skills", "ue5-human", "scripts")
sys.path.insert(0, SCRIPTS)
import human


def some(file, *names):
    """A few functions and tables of a script that needs Unreal for the rest."""
    with open(os.path.join(SCRIPTS, "unreal", file), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    named = lambda x: [x.name] if isinstance(x, ast.FunctionDef) else [t.id for t in x.targets if isinstance(t, ast.Name)] if isinstance(x, ast.Assign) else []
    tree.body = [x for x in tree.body if set(named(x)) & set(names)]
    out = dict(math=math, random=random)
    exec(compile(tree, file, "exec"), out)
    return [out[n] for n in names]


def test_the_face_ends_as_it_began():
    eased, face, _ = some("meta_picture.py", "eased", "FACE", "BLINK")
    for name, keys in face.items():
        times = [t for t, _ in keys]
        assert times == sorted(times) and times[-1] < 6, name
        assert eased(keys, 0) == eased(keys, 9) == 0, name
        assert all(0 <= eased(keys, t / 50) <= 1 for t in range(300)), name
    assert eased(((0, 0), (1, 1)), .5) == .5


def test_pores_repeat_without_a_seam():
    pores, = some("open_build.py", "pores")
    size = 64
    p = pores(size, 6)
    assert len(p) == size * size * 3
    row = lambda y: [p[(y * size + x) * 3 + 2] for x in range(size)]
    step = lambda a, b: sum(abs(x - y) for x, y in zip(a, b)) / size
    inside = max(step(row(y), row(y + 1)) for y in range(size - 1))
    assert step(row(size - 1), row(0)) <= inside


def test_hair_is_darker_with_more_melanin_and_paler_when_white():
    tones, dye, _ = some("open_build.py", "tones", "dye", "THROUGH")
    fair, dark, white = (sum(dye(dict(melanin=m, redness=.5, white=w))) for m, w in ((.2, 0), (.9, 0), (.9, 1)))
    assert dark < fair and dark < white
    assert tones(dict(melanin=1))["Melanin"] < 1.0001 and tones(dict(melanin=.6))["Melanin"] < tones(dict(melanin=.6), "cards")["Melanin"]


def test_each_route_asks_for_what_it_needs():
    plugins, lines = human.needs("open")
    assert not any("MetaHuman" in p for p in plugins) and "HairStrands" in plugins
    assert human.needs("metahuman") == (human.PLUGINS, human.RENDERING)
    assert human.with_lines("", lines)[1] == lines

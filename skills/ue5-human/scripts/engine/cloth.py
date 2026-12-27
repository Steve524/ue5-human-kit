"""Cloth as points and springs, let down on a body by bake_hang (native/cloth.blood)."""
import numpy as np

import bake
from mesh import places, triangles

# Set so that hems drop as far and folds come out as deep and as wide as with Blender's own cloth at the settings in body.in_blender, over three pairs
# of trousers and three shirts, tight and loose.
STEPS, TURNS, TICK = 155, 40, 1 / 125    # the time it gets, how often each step is gone over, seconds
SHARE = .6    # how much of its way a point goes each time: they all move at once, so with 1 they overshoot
MASS = .25    # kg a point
PULL, SHEAR, BEND, HELD = 5000, 500, 50, 1e5    # how stiff: along the threads, across them, folded, and where it is held
SQUEEZE = .02    # and how much of that is left when pushed together: cloth gives way
DAMP, AIR, THICK, RUB = .01, .5, .0045, .25


def across(quads):
    """The points that face each other across an edge between two quads: springs between them keep the cloth from folding sharply."""
    rows = []
    for a in range(4):
        u, v, over, before = (quads[:, (a + k) % 4] for k in range(4))
        low, high = np.minimum(u, v), np.maximum(u, v)
        rows += [np.stack([low, high, u, before], 1), np.stack([low, high, v, over], 1)]
    x = np.concatenate(rows)
    x = x[np.lexsort(x.T[::-1])]
    same = (x[1:, :3] == x[:-1, :3]).all(1)
    pairs = np.unique(np.sort(np.stack([x[:-1, 3][same], x[1:, 3][same]], 1), 1), axis=0)
    return pairs[pairs[:, 0] != pairs[:, 1]]


def settle(o, colliders, hold, more, slack, trousers):
    """Where o's points come to rest. hold: 0 free to 1 fixed. The cloth is cut too big by `slack`, and by more where `more` is 1."""
    r = places(o)
    edges = np.array([e.vertices for e in o.data.edges])
    quads = np.array([f.vertices for f in o.data.polygons if len(f.vertices) == 4], int).reshape(-1, 4)
    kinds = (edges, PULL), (np.concatenate([quads[:, [0, 2]], quads[:, [1, 3]]]), SHEAR), (across(quads), BEND)
    pairs = np.concatenate([p for p, _ in kinds])
    size = lambda p: np.linalg.norm(r[p[:, 0]] - r[p[:, 1]], axis=1)
    stiff = np.concatenate([np.full(len(p), k) for p, k in kinds]) / size(edges).mean()
    long = size(pairs) * (1 + slack + more[pairs].mean(1) * (slack * .6 + .02))
    order = np.argsort(pairs.T.ravel(), kind="stable")    # each spring twice, once for each of its ends
    first = np.concatenate([[0], np.cumsum(np.bincount(pairs.ravel(), minlength=len(r)))])
    body, faces, base = [], [], 0
    for c in colliders:
        body.append(places(c))
        faces.append(triangles(c)[0] + base)
        base += len(body[-1])
    body, faces = np.concatenate(body), np.concatenate(faces)
    n = np.cross(body[faces[:, 1]] - body[faces[:, 0]], body[faces[:, 2]] - body[faces[:, 0]])
    out = np.stack([np.bincount(faces.ravel(), np.repeat(n[:, j], 3), len(body)) for j in range(3)], 1)
    q = np.empty_like(r)
    bake.call("bake_hang", r, bake.of(hold), bake.of(first, np.int32), bake.of(pairs[:, ::-1].T.ravel()[order], np.int32), bake.of(np.tile(stiff, 2)[order]), bake.of(np.tile(long, 2)[order]),
              bake.of(body), bake.of(faces, np.int32), bake.of(out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-20)), bake.of((STEPS, TURNS, TICK, MASS, DAMP, AIR, HELD, THICK, RUB, SQUEEZE, SHARE)), q)
    return q

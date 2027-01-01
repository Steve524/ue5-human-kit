"""Grows what hair.py describes. All strands of a part are led at once, step by step, through a map of how far every place is from the skin and the clothes."""
import json
import os
import time
import zlib

import bpy
import numpy as np

import bake
import person
from hair import BEARDS, BROWS, MARKS, PRESSED, STYLES, wanted
from mesh import nearest, places, triangles
from paint import load
from raster import noise, sample

CELL = .004    # metres between two places of the map
CHIN, CROWN = 966, 14.5    # the point of the chin; how high the skull is in the middling head's own centimetres, whose ears are at 3.5 and chin at -7.6
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
ramp = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))    # 0 at a, 1 at b, and soft between


def split(F):
    """Triangles, and which corners of which face they are."""
    four = np.nonzero(F[:, 3] >= 0)[0]
    face = np.concatenate([np.arange(len(F)), four])
    corner = np.concatenate([np.tile((0, 1, 2), (len(F), 1)), np.tile((0, 2, 3), (len(four), 1))])
    return F[face[:, None], corner], face, corner


def turns(P, T):
    n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    out = np.stack([np.bincount(T.ravel(), np.repeat(n[:, j], 3), len(P)) for j in range(3)], 1)
    return unit(out), np.linalg.norm(n, axis=1) / 2


class Head:
    def __init__(s, path):
        d = np.load(path, allow_pickle=True)
        F, part, s.UV, s.tile = d["F"], d["part"], d["UV"], d["tile"]
        s.P = d["P"].astype(float)
        skin = (F[:, :3] < 11248).all(1) & ((F[:, 3] < 11248) | (F[:, 3] < 0))
        s.face = np.nonzero(skin)[0]
        s.T, at, corner = split(F[skin])
        s.face = s.face[at]
        s.uv = s.UV[s.face[:, None], corner]
        s.N, s.area = turns(s.P, s.T)
        line = lambda k: [s.P[m] for m in MARKS[k]]
        s.marks = {k: line(k) for k in MARKS}
        ear, hair = s.marks["ear"], s.marks["hairline"]
        top, lobe, s.mid = (ear[0][0] + ear[1][0]) / 2, (ear[0][1] + ear[1][1]) / 2, (ear[0][0][0] + ear[1][0][0]) / 2
        s.ear_y, crown = top[1], s.P[s.T].reshape(-1, 3)[:, 2].max()
        s.cm = (crown - s.P[CHIN][2]) / (CROWN + 7.6)    # how long a centimetre of the middling head is on this one, in metres
        s.up = np.array((s.P[CHIN][2], lobe[2], top[2], s.marks["brow"][0][3][2], hair[0][0][2], crown))
        s.of = np.array((-7.6, -2.1, 3.5, 6.15, 10.6, CROWN))

        u = s.own(s.P[:11248])
        flap = (np.abs(u[:, 1]) < 2.6) & (np.abs(u[:, 2] - .8) < 3.6)
        eye = np.unique(F[np.isin(part, [i for i, n in enumerate(d["names"]) if str(n) == "eye"]), :3])
        s.eyes = [s.P[eye[(s.P[eye, 0] > s.mid) == left]].mean(0) for left in (True, False)] if len(eye) else []
        s.ears = [np.abs(u[flap & (u[:, 0] * side > 0), 0]).max() for side in (1, -1)]    # how far the left and the right one stand off

    def own(s, q):
        """Places in the middling head's centimetres: x from the middle to their left, y back from the ears, z by the head's own heights."""
        z = np.interp(q[..., 2], s.up, s.of)
        z = np.where(q[..., 2] < s.up[0], s.of[0] + (q[..., 2] - s.up[0]) / s.cm, z) + np.maximum(q[..., 2] - s.up[-1], 0) / s.cm
        return np.stack([(q[..., 0] - s.mid) / s.cm, (q[..., 1] - s.ear_y) / s.cm, z], -1)

    def back(s, u):
        """From there to its place: own() the other way."""
        z = np.interp(u[..., 2], s.of, s.up) + np.minimum(u[..., 2] - s.of[0], 0) * s.cm + np.maximum(u[..., 2] - s.of[-1], 0) * s.cm
        return np.stack([u[..., 0] * s.cm + s.mid, u[..., 1] * s.cm + s.ear_y, z], -1)

    def round(s, q):
        """The way round the head, 0 in front to pi behind, and the height."""
        return np.stack([np.arctan2(np.abs(q[..., 0] - s.mid), -(q[..., 1] - s.ear_y + .01)), q[..., 2]], -1)

    def edge(s, line, shared):
        """The same for the edge of an area. An end that both sides share lies in the middle of the face, wherever that is on an uneven one:
        it goes a little past the middle, or a bare seam would be left between the two sides."""
        a = s.round(line)
        for i in (0, -1):
            if shared[i]:
                a[i, 0] = -.01 if a[i, 0] < np.pi / 2 else np.pi + .01
        return a

    def off(s, q, lines, close):
        """Metres from the edge of an area, inside above 0. lines: its edge for each side; close: how it shuts, as (way round, height) after the edge's end."""
        out = np.empty(len(q))
        shared = [np.allclose(lines[0][i], lines[1][i]) for i in (0, -1)]
        for side, line in enumerate(lines):
            me = (q[:, 0] >= s.mid) == (side == 0)
            line = smooth(np.asarray(line), 3)
            out[me] = np.where(inside(s.round(q[me]), np.concatenate([s.edge(line, shared), close])), 1, -1) * along(q[me], line)
        return out

    def scalp(s, q):
        return s.off(q, s.marks["hairline"], [(np.pi + .01, 9), (-.01, 9)])

    def beard(s, q, only=None):
        m = s.marks
        if only:
            lines = [np.concatenate([m["moustache"][i][1::-1], m["cheek"][i][7:], m["mouth"][i][:4]]) for i in (0, 1)]
            return s.off(q, lines, np.zeros((0, 2)))
        lips = s.off(q, m["mouth"], np.zeros((0, 2)))
        lines = [np.concatenate([m["jaw"][i][::-1], m["cheek"][i]]) for i in (0, 1)]
        return np.minimum(s.off(q, lines, np.zeros((0, 2))), -lips - .0015)


def smooth(line, n=6):
    """The same line with n times the points, rounded."""
    p = np.concatenate([2 * line[:1] - line[1:2], line, 2 * line[-1:] - line[-2:-1]])
    t = np.arange(n)[None, :, None] / n
    a, b, c, d = (p[i:len(p) - 3 + i, None] for i in range(4))
    return np.concatenate([(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3)).reshape(-1, line.shape[1]), line[-1:]])


def inside(q, poly):
    a, b = poly, np.roll(poly, -1, 0)
    out = np.zeros(len(q), bool)
    for (x0, y0), (x1, y1) in zip(a, b):
        if y0 != y1:
            out ^= ((y0 > q[:, 1]) != (y1 > q[:, 1])) & (q[:, 0] < (x1 - x0) * (q[:, 1] - y0) / (y1 - y0) + x0)
    return out


def along(q, line):
    """How far every place is from a line."""
    q, line = (q - line[0]).astype(np.float32), (line - line[0]).astype(np.float32)
    own, out = np.einsum("ij,ij->i", q, q), np.full(len(q), 81., np.float32)
    for a, way in zip(line[:-1], np.diff(line, axis=0)):    # squares, multiplied out: no lists of differences
        far = max(float(way @ way), 1e-12)
        on = q @ way - a @ way
        t = np.clip(on / far, 0, 1)
        out = np.minimum(out, own - 2 * (q @ a) + a @ a - 2 * t * on + t * t * far)
    return np.sqrt(np.maximum(out, 0)).astype(float)


class Room:
    """How far every place near the head is from what hair rests on, below 0 inside it, and which way leads out."""
    def __init__(s, head, worn, floor, over_ears=False):
        P_ = head.P
        if over_ears:    # hair lays them flat, and is not held off by them
            u = head.own(head.P)
            flap = ramp(np.abs(u[:, 0]), 7.2, 7.7) * (np.abs(u[:, 1]) < 3.4) * (np.abs(u[:, 2] - .8) < 4)
            P_ = head.P.copy()
            P_[:, 0] -= flap * np.sign(u[:, 0]) * np.maximum(np.abs(u[:, 0]) - 7.6, 0) * .85 * head.cm
        s.lo = np.array((head.mid - .27, head.ear_y - .27, floor - .02))
        s.n = np.ceil((np.array((head.mid + .27, head.ear_y + .27, head.up[-1] + .09)) - s.lo) / CELL).astype(int) + 1
        at = np.stack(np.meshgrid(*(np.arange(k) for k in s.n), indexing="ij"), -1).reshape(-1, 3) * CELL + s.lo
        d, s.skin = np.full(len(at), 9.), None
        for P, T, cloth in [(P_, head.T, False)] + sorted(worn, key=lambda w: w[2]):
            if cloth and s.skin is None:
                s.skin = s.sheet(d)
            N, _ = turns(P, T)
            tri, w, far = nearest(P.astype(np.float32), T, at.astype(np.float32))
            e = np.sort(T[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
            e, many = np.unique(e[:, 0].astype(np.int64) * len(P) + e[:, 1], return_counts=True)
            rim = np.zeros(len(P))
            rim[np.concatenate([e[many == 1] // len(P), e[many == 1] % len(P)])] = 1
            spot = (P[T[tri]] * w[..., None]).sum(1)
            out = ((at - spot) * (N[T[tri]] * w[..., None]).sum(1)).sum(1) > 0
            out |= (rim[T[tri]] * w).sum(1) > .995    # beside an open edge, a hem or the end of the neck, there is no inside
            # nor is there one far behind an open sheet
            d = np.minimum(d, np.where(out, far, np.where(far < .05, -far, 9)))
        s.map = s.all = s.sheet(d)
        s.skin = s.all if s.skin is None else s.skin
        # how far back the clothes stand off the neck: hair that goes down the back has to clear them
        back = [P[T].reshape(-1, 3) for P, T, cloth in worn if cloth]
        back = np.concatenate(back) if back else np.zeros((0, 3))
        back = back[(np.abs(back[:, 0] - head.mid) < .06) & (back[:, 1] > head.ear_y)]
        back = back[back[:, 2] > back[:, 2].max() - .03] if len(back) else back
        s.collar = float(head.own(back)[:, 1].max()) if len(back) else 7.

    def sheet(s, d):
        d = d.reshape(s.n)
        return np.concatenate([d[..., None], np.stack(np.gradient(d, CELL), -1)], -1).astype(np.float32).reshape(-1, 4)

    def trimmed(s, X):
        """Cuts strands where they would go into the clothes. A collar stands off the neck, so what is grown there must not be pushed through it."""
        s.map = s.all
        d, _ = s.at(X)
        into = (d < .0006) & (np.arange(X.shape[1]) > 1)
        return even(X, first=np.where(into.any(1), np.maximum(np.argmax(into, 1) - 1, 1), X.shape[1] - 1) / (X.shape[1] - 1))

    def at(s, q):
        """(distance, way out) at every place."""
        if bake.LIB:
            got = np.empty((q.size // 3, 4), np.float32)
            bake.call("bake_room", s.map, s.n.astype(np.int64), s.lo, CELL, bake.of(q, float), got)
            return got[:, 0].reshape(q.shape[:-1]), got[:, 1:].reshape(q.shape)
        x = np.clip((q.reshape(-1, 3) - s.lo) / CELL, 0, s.n - 1.001)
        i = x.astype(np.int64)
        f = (x - i).astype(np.float32)
        k = (i[:, 0] * s.n[1] + i[:, 1]) * s.n[2] + i[:, 2]
        got = 0
        for a in (0, 1):
            for b in (0, 1):
                w = (f[:, 0] if a else 1 - f[:, 0]) * (f[:, 1] if b else 1 - f[:, 1])
                j = k + (a * s.n[1] + b) * s.n[2]
                got = got + s.map[j] * (w * (1 - f[:, 2]))[:, None] + s.map[j + 1] * (w * f[:, 2])[:, None]
        return got[:, 0].reshape(q.shape[:-1]), unit(got[:, 1:]).reshape(q.shape)

    def out(s, X, least, times=2):
        """Lifts points that lie deeper than `least` out to it."""
        for _ in range(times):
            d, n = s.at(X)
            X = X + n * np.maximum(least - d, 0)[..., None]
        return X


def roots(head, area, count, g, soft=.012, rough=.004, crowd=None):
    """Places on the skin where hairs start, the triangle of each, how far inside the area they are, and the way out. Near the edge they grow thin."""
    c = head.P[head.T].mean(1)
    on = np.nonzero(area(c) > -.012)[0]
    share = head.area[on] / head.area[on].sum()
    got, have = [], 0
    while have < count:
        t = on[g.choice(len(on), int(count * 1.3), p=share)]
        a, b = g.random((2, len(t)))
        a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
        w = np.stack([1 - a - b, a, b], 1)
        q = (head.P[head.T[t]] * w[..., None]).sum(1)
        d = area(q) + (noise(q, .012, 5, 3) - .5) * 2 * rough
        keep = g.random(len(q)) < ramp(d, -.001, soft) * (crowd(q) if crowd else 1)
        n = unit((head.N[head.T[t]] * w[..., None]).sum(1))
        got.append((q[keep], t[keep], d[keep], n[keep], w[keep]))
        have += keep.sum()
        if not keep.any():
            raise SystemExit("STOP: found no skin for hair to grow on")
    return [np.concatenate(k)[:count] for k in zip(*got)]


def even(X, L=None, first=None):
    """The same strands with their points evenly along them; first: only so much of each, from 0 to 1."""
    n, m, _ = X.shape
    s = np.concatenate([np.zeros((n, 1)), np.cumsum(np.linalg.norm(np.diff(X, axis=1), axis=2), 1)], 1)
    want = np.linspace(0, 1, L or m)[None] * (s[:, -1:] * (1 if first is None else first[:, None]))
    j = np.clip((s[:, None, :] <= want[:, :, None]).sum(2) - 1, 0, m - 2) if m < 30 else np.stack([np.searchsorted(a, b, "right") - 1 for a, b in zip(s, want)]).clip(0, m - 2)
    i = np.arange(n)[:, None]
    f = ((want - s[i, j]) / np.maximum(s[i, j + 1] - s[i, j], 1e-9)).clip(0, 1)[..., None]
    return X[i, j] * (1 - f) + X[i, j + 1] * f


def locks(p, many, side, g):
    """Which strand leads each: `many` leaders spread by chance, and the nearest one on the same side of the parting."""
    lead = g.choice(len(p), min(many, len(p)), replace=False)
    q = np.concatenate([p - p.mean(0), side[:, None]], 1).astype(np.float32)    # the side counts as a place a metre off
    c, out = q[lead], np.empty(len(p), int)
    cc = (c * c).sum(1)
    for i in range(0, len(p), 4000):
        out[i:i + 4000] = lead[np.argmin(cc - 2 * (q[i:i + 4000] @ c.T), 1)]
    return out


class Flow:
    """Which way hair wants to go, for each way of wearing it. Told where a point is (u, in the head's own centimetres), how far it has grown and which way is out."""
    def __init__(s, st, p, side):
        s.st, s.p, s.side, s.keen, s.inner, s.ear = st, p, side, 0, 0, 9.1    # p: the roots, in the head's own centimetres
        s.front = np.arctan2(np.abs(p[:, 0]), -(p[:, 1] + 1)) < 1.62    # of falling hair, what comes down before the shoulder

    def across(s, u, n, far):
        flat, back = np.clip(n[:, 2], 0, 1), ramp(s.p[:, 1], 0, 5)
        return np.stack([s.side * (1.1 * flat + .05), .35 + .55 * back + .25 * (1 - flat), -.15 - 1.1 * (1 - flat)], 1)

    def back(s, u, n, far):
        flat, low = np.clip(n[:, 2], 0, 1), ramp(u[:, 2], 3, -1)
        return np.stack([-u[:, 0] * .03, 1 - .8 * low, -.12 - .5 * (1 - flat) - low], 1)

    def fall(s, u, n, far):
        flat = np.clip(n[:, 2], 0, 1)
        o = np.stack([s.side * 1.25 * flat, .22 * flat, -1.1 + .3 * flat], 1)
        low = ramp(u[:, 2], 12.5, 9) * ramp(u[:, 2], -10, -7)
        face = np.maximum(ramp(u[:, 1], -6.4, -8.6), ramp(u[:, 1], -4.5, -6) * ramp(np.abs(u[:, 0]), 6.6, 5.4)) * low    # beside the face, not over the eyes
        o[:, 1] += 1.5 * face
        o[:, 0] += s.side * .9 * face
        beside = ramp(u[:, 2], 11, 8.5) * ramp(u[:, 2], -4, -1) * ramp(u[:, 1], -6.5, -4) * ramp(u[:, 1], 7, 4)    # one smooth line past temple and ear, so that it does not wrap round either
        line = s.ear - s.inner + np.interp(u[:, 2], (-4, 0, 4, 10), (-.6, .15, .4, -.1))
        o[:, 0] += s.side * np.clip((line - np.abs(u[:, 0])) * .35, -.35, .45) * beside
        neck = ramp(u[:, 2], 1.5, -6)    # a little in, under the ears
        o[:, 0] += np.clip((s.side * (6.9 + s.keen) - u[:, 0]) * .16, -.42, .42) * neck * (np.abs(u[:, 0]) > 5) * s.st["hug"] * 1.6
        if s.st["cut"] > 8:    # then in two streams: before the shoulders, and down the back
            below = ramp(u[:, 2], 2.5, -6)
            x = np.where(s.front, 6.6 + s.keen, np.minimum(np.abs(s.p[:, 0]) * .75, 5) + s.keen) * s.side
            y = np.where(s.front, -6.6, max(8.5, s.collar + 1.2))
            o[:, 0] += np.clip((x - u[:, 0]) * np.where(s.front, .2, .6), -.9, .9) * below    # the neck is round: without this it would part there
            o[:, 1] += np.clip((y - u[:, 1]) * .2, -.9, .9) * below * ramp(u[:, 2], -24, -16)
        else:
            o[:, 1] += np.clip((6.2 - u[:, 1]) * .1, -.35, 0) * neck
            under = s.st["tuck"] * ramp(u[:, 2], -2.5, -7)    # the ends turn in
            o[:, 0] -= s.side * .55 * under * ramp(np.abs(u[:, 0]), 5, 6.5)
            o[:, 1] -= .5 * under * ramp(u[:, 1], 4.5, 6.5)
        return o

    def curl(s, u, n, far):
        away = unit(s.p - np.array((0, 3.5, 8.)))
        return away * .6 + n * np.exp(-far / 2.5)[:, None] + np.array((0, -.1, -.35))

    def out(s, u, n, far):
        return unit(s.p - np.array((0, -.5, 5.5))) + n * .5

    def stand(s, u, n, far):
        away = s.p - np.array((0, 4.5, 14.))
        return n * .75 + unit(away - (away * n).sum(1, keepdims=True) * n) * .75

    def beard(s, u, n, far):
        lip = (np.abs(s.p[:, 0]) < 3.2) * ramp(s.p[:, 2], -4.2, -3.2) * (s.p[:, 1] < -9)
        chin = ramp(np.abs(s.p[:, 0]), 5, 1.5) * (1 - lip)
        return np.stack([s.side * (.9 * lip + .1) - u[:, 0] * .06 * chin, -.3 - .15 * chin, -.9 + .25 * lip], 1) + n * .30


def led(head, room, st, p, nr, L, side, g):
    """The strands: (count, points, 3)."""
    n, m, cm = len(p), st["points"], head.cm
    own = head.own(p)
    flow = Flow(st, own, side)
    flow.collar = room.collar
    room.map = room.all if st.get("cut", 0) > 8 else room.skin    # long hair lies on the shoulders; a bob hangs free and is cut where it would touch them, or its ends slide outward
    way = getattr(flow, st["way"])
    flow.keen = g.normal(0, .9, n)
    top = ramp(own[:, 2], 5, 10.5)
    deep = g.random(n) ** .6
    flow.inner = 1.1 * (1 - deep)
    flow.ear = np.where(side > 0, *(head.ears[i].clip(8.7, 10.2) for i in (0, 1)))    # how far theirs stand off, left and right
    lift = st["lift"] * cm * (1 if st["way"] in ("fall", "curl", "out", "beard") else .25 + .75 * top) * np.minimum(1, L / cm / 2.5) * (.12 + .88 * deep)
    lead = locks(p, max(150, n // 90), side, g)
    flow.front = flow.front[lead]
    flow.keen = flow.keen * .4 + flow.keen[lead]
    lean = unit(g.normal(0, 1, (n, 3)))[lead] * (.07 if st["way"] == "fall" else .16) + g.normal(0, .05, (n, 3))
    steps = max(m, int(np.ceil(np.percentile(L, 98) / .006))) if L.max() > .1 else m
    ds = L / (steps - 1)
    stiff = np.exp(-ds / (.018 if L.max() > .1 else .012))[:, None]
    q, X, gone = p + nr * .0002, [p], np.zeros(n)
    dist, out = np.zeros(n), nr.copy()
    d = unit(nr * (1.5 if st["way"] == "fall" else .8) + unit(way(own, nr, gone)))
    hug = st.get("hug", .6)
    loose = st["way"] in ("curl", "out", "stand", "beard")
    for _ in range(steps - 1):
        o = unit(way(head.own(q), out, gone / cm)) + lean
        if st["way"] == "fall":    # a narrow parting, and from there up so slowly that both sides make one round head
            want = .0004 + lift * (1 - .25 * np.exp(-gone / (.4 * cm)) - .75 * np.exp(-gone / (4.5 * cm)))
        else:
            want = .0004 + lift * (1 - .3 * np.exp(-gone / (.8 * cm)) - .7 * np.exp(-gone / ((3.4 if st.get("part") else 2.4) * cm)))
        if st["way"] == "fall":
            u = head.own(q)    # round, not square: highest over the crown, flat before it and over the ears
            over = np.clip(1 - ((u[:, 0] - st["part"]) / 7) ** 2, 0, 1)
            want = want * (.62 + over * (.10 + .30 * np.exp(-((u[:, 1] - 1.5) / 5) ** 2)) * ramp(u[:, 2], 9, 13))
        if st["way"] in ("across", "back"):
            want = want * (.38 + .62 * np.clip(out[:, 2], 0, 1))    # flatter on the sides than on top
        if not loose:
            near = ramp(dist, .06, .03) * (ramp(head.own(q)[:, 2], 3.5, 7) if st["way"] == "fall" else 1)    # falling hair lets go of the skull above the ears
            o -= out * np.maximum((o * out).sum(1), 0)[:, None] * near[:, None]    # along the skin, not off it
            o += out * (np.clip((want - dist) / .008, -hug, 1.1) * near)[:, None]
            touch = ramp(dist, .012, .004) * (1 - near)    # on neck and shoulders it slides, and does not pile up
            o -= out * np.minimum((o * out).sum(1), 0)[:, None] * touch[:, None]
        d = unit(d * stiff + unit(o) * (1 - stiff))
        q = q + d * ds[:, None]
        gone = gone + ds
        dist, out = room.at(q)
        least = np.minimum(np.where(head.own(q)[:, 2] > 4, want * .6, .001 + want * .25) if st["way"] == "fall" else want * (.6 if not loose else .25), gone * .7)
        q = q + out * np.maximum(least - dist, 0)[:, None]
        X.append(q)
    X = np.stack(X, 1)
    return (even(X, m) if steps != m else X), lead, deep


def tied(head, room, st, p, nr, side, g):
    """All to one knot at the back of the head, and down from it in a tail. The strand that does not get there is left out."""
    cm, room.map = head.cm, room.all
    y = np.linspace(.05, .16, 200)
    line = np.stack([np.full(200, head.mid), head.ear_y + y, np.full(200, np.interp(4.6, head.of, head.up))], 1)
    knot = line[np.argmax(room.at(line)[0] > .7 * cm)]
    own = head.own(p)
    n, step = len(p), .006
    lead = locks(p, n // 70, side, g)
    lean = unit(g.normal(0, 1, (n, 3)))[lead] * .05 + g.normal(0, .015, (n, 3))
    deep = g.random(n) ** .6
    q, d, dist, out = p.copy(), unit(nr * .25 + unit(knot - p)), np.zeros(n), nr.copy()
    X, there = [q], np.zeros(n, int)
    for i in range(1, 60):
        u = head.own(q)
        o = unit(knot - q)
        over = ramp(u[:, 2], 5.2, 3.8) * ramp(u[:, 1], 3, 1.2) * ramp(np.abs(u[:, 0]), 4, 6)    # what starts before the ear goes over it
        o[:, 2] += 1.9 * over
        o[:, 1] += .35 * over
        want = .0006 + st["lift"] * cm * (.1 + .9 * deep) * np.minimum(1, i * step / .03)
        o -= out * (o * out).sum(1, keepdims=True) * ramp(np.linalg.norm(q - knot, axis=1), .010, .022)[:, None]
        o += out * np.clip((want - dist) / .006, -.8, .8)[:, None] + lean
        d = unit(d * .5 + unit(o) * .5)
        q = q + d * step * (there == 0)[:, None]
        dist, out = room.at(q)
        q = q + out * (np.maximum(want * .7 - dist, 0) * (there == 0))[:, None]
        X.append(q)
        there = np.where((there == 0) & (np.linalg.norm(q - knot, axis=1) < 1.1 * cm), i, there)
    keep = there > 0
    X, there, deep, lead = np.stack(X, 1)[keep], there[keep], deep[keep], np.nonzero(keep)[0]
    n = len(X)
    # the tail's middle: out of the knot, then down, clear of the neck
    q, d, mid = knot.copy(), np.array((0, .75, .35)), [knot]
    tail = st["tail"] * cm
    for i in range(1, 40):
        d = unit(d * .74 + np.array((0, .03, -1)) * .26)
        q = q + d * tail / 39
        far, o = room.at(q[None])
        q = q + o[0] * max(min(.021, .010 + i * .001) - far[0], 0)
        mid.append(q)
    mid = np.array(mid)
    along_ = unit(np.gradient(mid, axis=0))
    one = np.tile((1., 0, 0), (40, 1))
    two = np.cross(along_, one)
    t = np.linspace(0, 1, 40)
    wide = np.interp(t, (0, .06, .3, .75, 1), (.75, 1.2, 2.5, 2.3, 1.1)) * cm
    many = 90
    lock = g.integers(0, many, n)
    lock_first = np.array([np.argmax(lock == k) for k in range(many)])
    r, a = np.sqrt(g.random(many)), g.uniform(0, 2 * np.pi, many)
    at = np.stack([np.cos(a) * r, np.sin(a) * r], 1)[lock] * .8 + g.normal(0, .15, (n, 2))
    turn = g.normal(0, .25, many)[lock][:, None] * t[None]
    c, s_ = np.cos(turn), np.sin(turn)
    ax, ay = at[:, :1] * c - at[:, 1:] * s_, at[:, :1] * s_ + at[:, 1:] * c
    hang = mid[None] + (ax * wide)[..., None] * one[None] + (ay * wide)[..., None] * two[None]
    hang += (np.sin(t[None] * g.uniform(3, 7, many)[lock][:, None] + a[lock][:, None]) * t * .007)[..., None] * one[None]
    m = st["points"]
    head_part = even(X, 18, there / (X.shape[1] - 1))
    tail_part = even(hang, m - 17, (1 - .30 * g.random(n) ** .7 * (.4 + g.random(n))) * g.uniform(.72, 1, many)[lock])
    # over the skull it lies in combed locks, and the tail is of single ones too
    own_side, own_lead = side[keep], locks(X[:, 0], n // 90, side[keep], g)
    woven_ = woven(room, head_part, dict(st, sway=.5), X[:, 0], own_lead, own_side, g)
    gone = np.linspace(0, 1, 18)[None, :, None]
    head_part = room.out(head_part + (woven_ - head_part) * ramp(gone, 0, .2) * ramp(gone, 1, .75), .0006 * np.minimum(1, np.arange(18)[None] / 4))
    loose = woven(room, tail_part, dict(st, sway=1.5), tail_part[:, 4], lock_first[lock], np.ones(n), g)
    tail_part = tail_part + (loose - tail_part) * ramp(np.linspace(0, 1, m - 17)[None, :, None], .04, .3)
    whole = np.concatenate([head_part[:, :-1], tail_part], 1)
    for _ in range(2):    # round where they meet
        whole[:, 15:21] = whole[:, 15:21] * .5 + (whole[:, 14:20] + whole[:, 16:22]) * .25
    # one lock wound round the knot hides where all meet
    w = 1400
    th = np.linspace(0, 1, m)[None] * g.uniform(5, 7.5, w)[:, None] + g.uniform(0, 6.3, w)[:, None]
    ex, ez = mid[2] - mid[0], np.array((1., 0, 0))
    ex = unit(ex)
    ey = unit(np.cross(ex, ez))
    ring = mid[1] + ex * (g.normal(0, .22, w)[:, None, None] * cm) + (np.cos(th)[..., None] * ez + np.sin(th)[..., None] * ey) * ((1.0 + .28 * g.random(w)[:, None, None]) * cm)
    return whole, keep, ring


def woven(room, X, st, p, lead, side, g):
    """Locks of three sizes: large ones, those within them, and the few hairs that stick together. Each lot goes its own way, higher or lower, so that they part and cross."""
    n, m, _ = X.shape
    s = np.linspace(0, 1, m)[None] * np.linalg.norm(np.diff(X, axis=1), axis=2).sum(1)[:, None]
    t = np.linspace(0, 1, m)[None, :, None]
    long = np.minimum(s[:, -1], .30)    # of short hair everything here is small
    _, out = room.at(X)
    T = unit(np.gradient(X, axis=1))
    wide = unit(np.cross(T, out))
    own = g.random(n) < .12    # these leave their lock
    for many, far, deep_, pull in ((n // 900, .0050, .0030, .25), (n // 150, .0034, .0024, .75), (n // 22, .0014, .0010, .9)):
        to = lead if "curl" in st and many == n // 150 else locks(p, max(many, 12), side, g)    # hairs of one curl stay together
        turn = lambda lo, hi: g.uniform(lo, hi, n)[to][:, None]
        grown_ = ramp(s / np.maximum(long[:, None], .02), .05, .9) * (long[:, None] / .2) ** .7
        bend = np.sin(s / turn(.045, .13) * 3 + turn(0, 6.28)) - np.sin(turn(0, 6.28)) * .3
        loose = np.where(own, 1.7, 1.)[:, None]
        X = X + (wide * bend[..., None] * turn(.3, 1.5)[..., None] * far + out * turn(-1, 1.2)[..., None] * deep_) * (grown_ * loose * st.get("sway", .8))[..., None]
        lead_ = X[to]
        apart = np.linalg.norm(lead_ - X, axis=2, keepdims=True)
        draw = st["clump"] * pull * turn(.35, 1.25)[..., None] * ramp(t, .05, .95) ** .8 * ramp(apart, .035, .016)
        X = X + (lead_ - X) * np.where(own[:, None, None], draw * .15, np.clip(draw, 0, .92))
    return X


def loosened(head, room, X, st, p, thin, g):
    """Loose hairs over the whole, most of them at the crown: shorter, thinner and off the rest."""
    n, m, _ = X.shape
    t = np.linspace(0, 1, m)[None, :, None]
    wild = np.nonzero(g.random(n) < st["stray"] * (1 + 1.5 * (head.own(p)[:, 2] > 11)))[0]
    if len(wild):
        Y = even(X[wild], m, g.uniform(.25, .95, len(wild)))
        _, out = room.at(Y)
        far = np.linalg.norm(np.diff(Y, axis=1), axis=2).sum(1)[:, None, None]
        off = unit(out + g.normal(0, .7, (len(wild), 1, 3))) * g.gamma(1.5, .04, (len(wild), 1, 1)) * np.minimum(far, .12) * t ** 1.4
        X[wild] = Y + off + g.normal(0, .012, (len(wild), 1, 3)) * far.clip(0, .12) * np.sin(t * g.uniform(3, 9, (len(wild), 1, 1))) * 3
        thin[wild] *= .6
    return X


def finish(head, room, st, X, p, lead, side, thin, g):
    """Curls, locks, small unrest, the cut and the loose hairs. Those get thinner in `thin`."""
    n, m, _ = X.shape
    cm = head.cm
    s = np.linspace(0, 1, m)[None] * np.linalg.norm(np.diff(X, axis=1), axis=2).sum(1)[:, None]
    t = np.linspace(0, 1, m)[None, :, None]
    if "curl" in st:
        r, turn = st["curl"][0] * cm, st["curl"][1] * cm
        T = unit(np.gradient(X, axis=1))
        a = unit(np.cross(T, unit(g.normal(0, 1, (n, 1, 3)))[lead]))
        b = np.cross(T, a)
        own = .15 if st["way"] != "out" else 1.2
        phase = (g.uniform(0, 6.28, n)[lead] + g.normal(0, own, n))[:, None] + 6.2832 * s / (turn * g.uniform(.8, 1.25, n)[lead])[:, None]
        size = (r * g.uniform(.65, 1.3, n)[lead] * g.uniform(.8, 1.2, n))[:, None] * np.minimum(1, s / (.6 * turn if st["way"] != "fall" else .11)) ** (1 if st["way"] != "fall" else 1.5)
        X = X + (np.cos(phase) * size)[..., None] * a + (np.sin(phase) * size)[..., None] * b
        X[:, 0] = p
    if st["clump"]:
        X = woven(room, X, st, p, lead, side, g)
    rough = g.normal(0, 1, (n, 1, 3)) * np.sin(t * g.uniform(2, 7, (n, 1, 1)) + g.uniform(0, 6.3, (n, 1, 1))) * np.minimum(s[..., None] * .03, .0011)
    X = X + rough * ramp(t, 0, .2)
    if st["way"] == "fall":    # what lies outside goes over the ear, however far that stands off
        v, ear = head.own(X), np.where(side > 0, *head.ears)[:, None]
        there = (np.abs(v[..., 2] - .9) < 3.2) & (np.abs(v[..., 1] - .2) < 3)
        lacks = np.maximum((ear + .05 + .4 * g.random((n, 1)) - np.abs(v[..., 0])) * there, 0).max(1)    # the whole hair moves by what it lacks there, less and less away from the ear
        round_ = np.exp(-((v[..., 2] - 1.5) / 5) ** 2 * np.where(v[..., 2] > 1.5, .8, .5))
        X[..., 0] += (side * np.minimum(lacks, 1.6) * (g.random(n) < .75))[:, None] * round_ * cm
    if "cut" in st:
        level = head.P[CHIN][2] - st["cut"] * cm
        curve = (X[:, :, 0] - head.mid) ** 2 * (.9 if st["cut"] > 8 else .15)    # long hair is cut in a bow, a bob nearly straight
        uneven = g.normal(0, .003, n) + g.normal(0, .0065, n)[lead] + .035 * (g.random(n) < .22) * g.random(n) - np.abs(g.normal(0, .025, n)) * (st["cut"] > 8)
        u = head.own(p)
        uneven += st["frame"] * cm * ramp(u[:, 1], -3.5, -7.5) * g.uniform(.3, 1.2, n)[lead]
        line = level + curve.clip(0, .03) + uneven[:, None]
        if st["cut"] <= 8:    # what grows at the nape is cut shorter, so that it does not stand out over the collar
            line = line + (.024 * ramp(head.own(p)[:, 2], 1.5, -3) * (head.own(p)[:, 1] > 1))[:, None]
        under = X[:, :, 2] < line
        X = even(X, m, np.where(under.any(1), np.maximum(np.argmax(under, 1), 1), m - 1) / (m - 1))
    X = loosened(head, room, X, st, p, thin, g)
    s = np.linspace(0, 1, m)[None]
    return room.out(X, np.minimum(.0011, s * .02) + .0004 * s)


def hair(head, room, st, opt, g):
    if st["way"] == "drawn":
        return drawn(head, room, st, opt, g)
    st = dict(st, lift=st["lift"] * opt["volume"], **({"cut": st["cut"] + (opt["length"] - 1) * 20} if "cut" in st else {}))
    cm, part = head.cm, opt["part"] if opt["part"] is not None else st.get("part", 0)

    def area(q):
        u = head.own(q)
        temple = np.exp(-((np.abs(u[:, 0]) - 5.2) / 1.7) ** 2 - ((u[:, 2] - 10.3) / 1.9) ** 2)
        return head.scalp(q) - opt["recede"] * (.026 * temple + .004 * ramp(u[:, 2], 8, 10)) * (u[:, 1] < 0)

    def parted(q):
        """Centimetres to their left of the parting, which runs from the hairline to the crown."""
        u = head.own(q)
        line = np.stack([u[:, 1] * 0, u[:, 1], u[:, 1] * 0], 1)    # nobody draws it with a ruler
        return u[:, 0] - part * np.interp(u[:, 1], (-9, 1, 5), (1, .8, .25)) - (noise(line, 2.6, seed, 2) - .5) * 1.1
    seed = int(g.integers(1, 9999))
    split_ = part or st["way"] == "fall"
    crowd = (lambda q: .42 + .58 * np.exp(-(parted(q) / .8) ** 2)) if split_ else None    # a parting shows its skin: more hairs there
    p, tri, edge, nr, w = roots(head, area, st["count"], g, crowd=crowd)
    side = np.where((parted(p) if split_ else head.own(p)[:, 0]) + g.normal(0, .34, len(p)) > 0, 1., -1.)
    u = head.own(p)
    L = np.interp(u[:, 2], (-4.5, 0, 3.8, 7, 10.5), (st["low"], (st["low"] + st["side"]) / 2, st["side"], st["side"] * 1.15 if st["top"] > st["side"] * 1.6 else st["side"], st["top"])) * opt["length"]
    if st["way"] in ("curl", "out"):    # short at the edge, so that it does not stand out over the face
        L = L * (.42 + .58 * ramp(edge, 0, .032))
    L = L * g.uniform(.80, 1.06, len(p)) if st["way"] not in ("stand", "out") else L * g.uniform(.93, 1.04, len(p))
    if st.get("ears") == "free" and st["way"] != "knot":    # what would fall on the ears is cut before it reaches them
        ear = np.where(p[:, :1] > head.mid, head.marks["ear"][0][0][None], head.marks["ear"][1][0][None])
        before = ramp(u[:, 1], 3.2, 2) * ramp(u[:, 2], 9, 7) * ramp(u[:, 2], 1.5, 3)
        L = np.minimum(L, (.3 + .75 * np.linalg.norm(p - ear, axis=1) / cm) * before + 99 * (1 - before))
    baby = g.random(len(p)) > ramp(edge, -.001, .010) * 1.15    # the edge: short, thin, uneven
    L = np.where(baby & (st["way"] != "stand"), np.minimum(L, g.uniform(.5, 2.4, len(p))), L) * cm
    thin = np.where(baby, .6, 1.)
    if st["way"] == "knot":
        long = np.nonzero(~baby)[0]
        X, kept, ring = tied(head, room, st, p[long], nr[long], side[long], g)
        long = long[kept]
        fine = np.nonzero(baby)[0]
        lying = dict(st, way="back", lift=.25, points=st["points"])
        Y, lead, deep = led(head, room, lying, p[fine], nr[fine], L[fine], side[fine], g)
        slim = np.ones(len(X))
        X = loosened(head, room, X, st, p[long], slim, g)
        thin[long] *= slim
        X = room.out(np.concatenate([X, Y]), .0004 * np.minimum(1, np.arange(st["points"])[None] / 3))
        pick = np.concatenate([long, fine])
        X, extra = np.concatenate([X, ring]), g.choice(long, len(ring))
        pick = np.concatenate([pick, extra])
        return X, dict(tri=tri[pick], w=w[pick], thin=thin[pick], lead=np.arange(len(X)), area=area, joint=(len(long), 17))
    X, lead, deep = led(head, room, st, p, nr, L, side, g)
    X = finish(head, room, st, X, p, lead, side, thin, g)
    if st.get("ears") == "free":    # and what still came down on them is cut off there. It may reach the top of the ear, or light shows between
        v = head.own(X)
        x = np.abs(v[..., 0])
        on = (x > 7.2) & (np.abs(v[..., 1] - .4) < 2.6) & (v[..., 2] < np.where(x < 8.4, 3.5, 4.9)) & (u[:, 2] > 5.1)[:, None]
        X = even(X, first=np.where(on.any(1), np.maximum(np.argmax(on, 1) - 1, 1), X.shape[1] - 1) / (X.shape[1] - 1))
    return X if st.get("cut", 0) > 8 else room.trimmed(X), dict(tri=tri, w=w, thin=thin, lead=lead, area=area)


def looped(X):
    """Which strands turn back on themselves: among straight ones they look like scribble on the forehead."""
    step = np.diff(X, axis=1)
    long = np.linalg.norm(step, axis=2)
    way = step / np.maximum(long, 1e-9)[..., None]
    turned = np.arccos(np.clip((way[:, 1:] * way[:, :-1]).sum(2), -1, 1)).sum(1)
    return (turned > np.radians(250)) | (long.sum(1) > 1.5 * np.linalg.norm(X - X[:, :1], axis=2).max(1))


def drawn(head, room, st, opt, g):
    """A haircut somebody made by hand, on any head. The file has a few thousand of its strands, in the middling head's own centimetres; each strand here lies between two neighbours of one lock, so that locks stay locks."""
    with np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), opt["style"] + ".npz")) as d:
        K, dyed, lock, many = d["strands"] / 1000., d["dyed"] / 255., d["lock"], d["many"]
    fine = ~looped(K)
    K, dyed = K[fine], dyed[fine]
    left, lock = np.unique(lock[fine], return_inverse=True)
    many = many[left]
    order = np.argsort(lock, kind="stable")
    K, dyed, lock = K[order], dyed[order], lock[order]
    size = np.bincount(lock)
    first = np.cumsum(size) - size
    fringe = np.bincount(lock, (K[:, -1, 1] < -7) & (np.abs(K[:, -1, 0]) < 7)) / size > .5
    many = many * np.where(fringe, 2.2, 1)    # before the skin of a forehead every gap shows
    f, by = K[:, (4, 8, 11, -1)].reshape(len(K), -1), np.empty((len(K), 4), int)
    for a, k in zip(first, size):
        far = ((f[a:a + k, None] - f[None, a:a + k]) ** 2).sum(2)
        by[a:a + k] = a + np.argsort(far, 1)[:, np.arange(1, 5) % k]
    n, m = st["count"], st["points"]
    l = g.choice(len(many), n, p=many / many.sum())
    a = first[l] + (g.random(n) * size[l]).astype(int)
    b, w = by[a, g.integers(0, 4, n)], g.random((n, 1, 1))
    u = K[a] * (1 - w) + K[b] * w
    dye_ = (dyed[a] * (1 - w[..., 0]) + dyed[b] * w[..., 0])[..., None]
    u[..., 2] = np.where(u[..., 2] < 0, u[..., 2] * opt["length"], u[..., 2])    # longer or shorter from the ears down; the fringe stays
    small = 1e-7    # the dye goes along as a fourth coordinate too small to count
    X = even(np.concatenate([head.back(u), dye_ * small], 2), m)
    # hair that would hang before an iris, seen from the front or half aside, ends above it
    q, shut = X[..., :3], np.zeros((n, m), bool)
    for eye in head.eyes:
        for turn in (0, .6, -.6):
            to = np.array((np.sin(turn), -np.cos(turn), 0))
            deep = (q - eye) @ to
            shut |= (deep > 0) & (np.linalg.norm(q - eye - deep[..., None] * to, axis=2) < .65 * head.cm)
    X = even(X, first=np.where(shut.any(1), np.maximum(np.argmax(shut, 1) - 1, 1), m - 1) / (m - 1))
    X, dye_ = X[..., :3], X[..., 3] / small
    room.map = room.skin
    d, out = room.at(X)
    X = X + out * (np.clip(d, 0, .05) * (opt["volume"] - 1))[..., None]
    room.map, was = room.all, X
    least = .0004 + .0010 * np.minimum(1, np.arange(m) / 3) + .0045 * ramp(head.own(X)[..., 2], -6, -10)    # on the shoulders a little higher: they move under it
    X = room.out(X, least, 3)
    for _ in range(3):    # its neighbours along the strand share the shift: a sweep, no kink
        by_ = X - was
        by_[:, 1:-1] = by_[:, 1:-1] * .5 + (by_[:, :-2] + by_[:, 2:]) * .25
        X = room.out(was + by_, least, 1)
    tri, w, _ = nearest(head.P.astype(np.float32), head.T, X[:, 0].astype(np.float32))
    return X, dict(tri=tri, w=w, thin=np.full(n, st["thin"]), lead=np.arange(n), area=head.scalp, dyed=dye_)


def ends(X, more):
    """How far each point is dyed, 0 to 1, if the ends are: a drawn haircut says so itself, any other from the middle down, no two hairs alike."""
    n, m, _ = X.shape
    return more["dyed"] if "dyed" in more else ramp(np.linspace(0, 1, m)[None] + np.random.default_rng(2).normal(0, .06, (n, 1)), .45, .8)


def rests(head, worn, m, many=80):
    """Short guides on chest, back and shoulders, which nobody sees. Unreal bends hair with the skin its guides grow from: with none there, hair turned with the head like a helmet, into the shoulders."""
    c = [P[T].mean(1) for P, T, cloth in worn if not cloth]
    c = np.concatenate(c) if c else np.zeros((0, 3))
    c = c[(np.abs(c[:, 0] - head.mid) < 15 * head.cm) & (c[:, 2] < head.P[CHIN][2] - 5 * head.cm)]    # not the arms
    if len(c) < many:
        return None
    pick, far = [0], np.full(len(c), 9.)
    for _ in range(many - 1):    # each as far as it can be from all before
        far = np.minimum(far, np.linalg.norm(c - c[pick[-1]], axis=1))
        pick.append(int(np.argmax(far)))
    away = unit((c[pick] - np.array((head.mid, head.ear_y, 0))) * (1, 1, 0))
    return c[pick][:, None] + away[:, None] * np.linspace(0, .01, m)[None, :, None]


def beard(head, room, st, opt, g):
    st = dict(st, lift=st["lift"] * opt["volume"])

    def area(q):
        d, u = head.beard(q, st.get("only")), head.own(q)
        return d * (1 + 1.6 * (np.abs(u[:, 0]) < 3.4) * (u[:, 2] > -3.6) * (u[:, 1] < -8) * (st.get("only") is None))    # over the lip it is narrow, yet as thick

    def crowd(q):
        u = head.own(q)
        beside = np.exp(-((np.abs(u[:, 0]) - 1.9) / .8) ** 2 - ((u[:, 2] + 5.3) / .55) ** 2)    # the bare spots under the corners of the mouth
        middle = np.exp(-(u[:, 0] / .22) ** 2) * (u[:, 2] > -2.4)
        return (1 - .75 * beside) * (1 - .6 * middle) * (.55 + .45 * ramp(u[:, 2], -9, -7.5))
    p, tri, edge, nr, w = roots(head, area, st["count"], g, soft=.007 if st.get("only") else .010, rough=.002, crowd=crowd)
    u = head.own(p)
    side = np.where(p[:, 0] + g.normal(0, .0006, len(p)) > head.mid, 1., -1.)
    chin = ramp(np.abs(u[:, 0]), 5.5, 2) * ramp(u[:, 2], -3.8, -5.5)
    lip = (np.abs(u[:, 0]) < 3) & (u[:, 2] > -3.6) & (u[:, 1] < -9)
    L = (st["side"] + (st["top"] - st["side"]) * chin) * opt["length"]
    L = np.where(lip, np.minimum(L, .75 if not st.get("only") else 9), L)
    L = L * ramp(edge, -.004, .008).clip(.3, 1) * g.uniform(.6, 1.08, len(p)) * head.cm
    if st.get("only") or lip.any():    # over the lips it is trimmed
        L = np.where(lip, np.minimum(L, .0025 + 1.6 * np.abs(head.off(p, head.marks["mouth"], np.zeros((0, 2)))) + .006 * (np.abs(u[:, 0]) > 1.6)), L)
    X, lead, deep = led(head, room, st, p, nr, L, side, g)
    thin = np.where(edge < .004, .75, 1.)
    X = room.trimmed(finish(head, room, st, X, p, lead, side, thin, g))
    return X, dict(tri=tri, w=w, thin=thin, lead=lead, area=area)


def painted(head, line, picture):
    """How far above the marked line their skin's own painted brow lies, in metres at 60 places along it. Nothing there: 0."""
    t = np.linspace(0, 1, 60)
    if picture is None:
        return t * 0
    line, v = even(line[None], 60)[0], np.arange(-.011, .0145, .0005)
    q = (line[:, None] + np.array((0, 0, 1)) * v[None, :, None]).reshape(-1, 3).astype(np.float32)
    tri, w, _ = nearest(head.P.astype(np.float32), head.T, q)
    dark = 1 - sample(picture, (head.uv[tri] * w[..., None]).sum(1)).mean(1).reshape(60, -1)
    dark = np.clip(dark - np.median(dark) - .25 * (dark.max() - np.median(dark)), 0, None) * ramp(v, -.0115, -.008) * ramp(v, .0145, .0115)    # what is clearly darker than the skin round it
    much = dark.sum(1)
    if (much > .3 * much.max()).mean() < .5 or dark.max() < .12:
        return t * 0
    fit = np.polynomial.Polynomial.fit(t, (dark * v).sum(1) / np.maximum(much, 1e-6), 2, w=np.sqrt(much))
    return np.clip(fit(t), -.007, .010)


def brows(head, room, st, opt, g, picture=None):
    cm, out, lines, room.map = head.cm, [], [], room.skin
    for i, sign in ((0, 1), (1, -1)):
        line = smooth(head.marks["brow"][i])
        line = even(line[None], 60)[0] + np.array((0, 0, 1)) * painted(head, line, picture)[:, None]
        t = np.linspace(0, 1, 60)
        line[:, 2] = np.polynomial.Polynomial.fit(t, line[:, 2], 3)(t)    # one clean arch
        lines.append(line)
        n = st["count"] // 2
        t = g.beta(.95, 1.3, n)
        arch = st["high"] * np.exp(-((t - .64) / .2) ** 2) * cm
        v = np.clip(g.normal(0, .42, n), -1, 1)
        thick = st["thick"] * opt["volume"] * np.interp(t, (0, .07, .4, .7, 1), (.72, 1, 1, .78, st["tail"])) * cm / 2
        at = lambda t: np.stack([np.interp(t, np.linspace(0, 1, 60), line[:, j]) for j in range(3)], 1)
        c, along_ = at(t), unit(at(np.minimum(t + .03, 1)) - at(np.maximum(t - .03, 0)))
        tri, w, _ = nearest(head.P.astype(np.float32), head.T, (c + np.array((0, 0, 1)) * (v * thick + arch)[:, None]).astype(np.float32))
        p = (head.P[head.T[tri]] * w[..., None]).sum(1)
        nr = unit((head.N[head.T[tri]] * w[..., None]).sum(1))
        across = unit(np.cross(nr, along_)) * sign
        across *= np.sign(across[:, 2:])
        # they stand up by the nose, lie outward along the arch, and the upper ones lean down to the lower ones
        rise = np.interp(t, (0, .10, .3, .7, 1), (1.5, 1.0, .5, .12, -.05)) - v * np.interp(t, (0, .2, .5, 1), (.05, .3, .55, .35))
        d = unit(along_ + across * rise[:, None] + g.normal(0, .12, (n, 3)) + across * (g.normal(0, .34, n) * np.interp(t, (0, .35, 1), (1, .55, .3)))[:, None])    # no two the same way, least of all by the nose
        L = st["length"] * opt["length"] * g.uniform(.55, 1.1, n) * np.interp(t, (0, .2, .8, 1), (.8, 1, .85, .6)) * cm
        s = np.linspace(0, 1, 7)[None, :, None]
        bend = along_ * .45 - across * v[:, None] * .15
        X = p[:, None] + (d[:, None] * s + bend[:, None] * s * s * .6 + nr[:, None] * (.30 * s - .24 * s * s)) * L[:, None, None]
        out.append((X, tri, w, .8 + .35 * g.random(n)))
    X, tri, w, thin = (np.concatenate(k) for k in zip(*out))
    d, n = room.at(X)

    def area(q):
        away = np.minimum(*(along(q, m) for m in lines))
        return st["thick"] * cm * .42 - away
    return X, dict(tri=tri, w=w, thin=thin, lead=np.arange(len(X)), area=area)


def worn(out, who, head, floor):
    """The dressed body as (points, triangles) in metres, near the head only. Its own head and neck are left to the face file."""
    path = next((p for p in (os.path.join(out, who + k) for k in (".blend", "_body.blend")) if os.path.exists(p)), None)
    if not path:
        return []
    bpy.ops.wm.open_mainfile(filepath=path)
    got = []
    for o in bpy.data.objects:
        if o.type != "MESH":
            continue
        P, (T, _) = places(o).astype(float), triangles(o)
        if P[:, 2].max() > 20:    # the body's file is in centimetres
            P *= .01
        at = P[T]
        slot = np.empty(len(o.data.loop_triangles), int)
        o.data.loop_triangles.foreach_get("material_index", slot)
        names = [m.name.split(".")[0] if m else "" for m in o.data.materials] or [""]
        skin = np.isin(slot, [i for i, n in enumerate(names) if n not in ("clothes", "shirt")])
        near = (at[..., 2].max(1) > floor - .06) & (np.abs(at[..., 0] - head.mid).min(1) < .3)
        near &= ~(skin & (at[..., 2].max(1) > head.up[0] - .055))    # that is the head itself, or a head this one replaces
        for keep, cloth in ((near & skin, False), (near & ~skin, True)):
            if keep.any():
                got.append((P, T[keep], cloth))
    return got


WIDE = dict(hair=.011, beard=.010, brows=.0065)    # centimetres across a strand


def width(X, thin, part):
    m = X.shape[1]
    return WIDE[part] * thin[:, None] * np.interp(np.linspace(0, 1, m), (0, .15, .6, 1), (.85, 1, .9, .22))[None]


def alembic(path, part, X, more, head, dyed=None, lying=None):
    """One curves object, as Unreal reads it. Blender writes (x, z, -y), so the points are turned beforehand to come out in Unreal's place. dyed: how far each point is. lying: guides that rest on the body, see rests()."""
    n, m, _ = X.shape
    own, wide = n, width(X, more["thin"], part) / 2
    if lying is not None:
        X, wide = np.concatenate([X, lying]), np.concatenate([wide, np.full(lying.shape[:2], .001)])
        n = len(X)
    cu = bpy.data.hair_curves.new(part)
    cu.add_curves([m] * n)
    cu.set_types(type="POLY")    # as rounded curves Unreal would look for knots that Blender does not write
    cu.points.foreach_set("position", (np.stack([X[..., 0], -X[..., 2], -X[..., 1]], -1) * 100).astype(np.float32).ravel())
    cu.points.foreach_set("radius", wide.astype(np.float32).ravel())
    uv = (head.uv[more["tri"]] * more["w"][..., None]).sum(1) % 1
    uv[:, 0] += head.tile[head.face[more["tri"]]]
    uv = np.concatenate([uv, np.zeros((n - own, 2))])
    guide = np.zeros(n, np.int32)
    guide[own:] = 1
    guide[np.random.default_rng(1).choice(own, max(8, min(own // 40, 1200)), replace=False)] = 1    # the ones that move; Unreal lets the others follow
    for name, kind, values in (("groom_group_id", "INT", np.zeros(n, np.int32)), ("groom_guide", "INT", guide), ("groom_root_uv", "FLOAT2", uv.astype(np.float32))):
        a = cu.attributes.new(name, kind, "CURVE")
        a.data.foreach_set("vector" if kind == "FLOAT2" else "value", values.ravel())
    if dyed is not None:    # Blender turns it as it does a place
        k = np.concatenate([dyed, np.zeros((n - own, m))])
        cu.attributes.new("groom_color", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", np.stack([k, -k, k], -1).astype(np.float32).ravel())
    for d in cu.attributes.new("groom_group_name", "STRING", "CURVE").data:
        d.value = part.encode()
    o = bpy.data.objects.new(part, cu)
    o["groom_version_major"], o["groom_version_minor"] = 1, 5
    bpy.context.scene.collection.objects.link(o)
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.ops.wm.alembic_export(filepath=path, selected=True, export_hair=True, export_custom_properties=True, start=1, end=1)
    bpy.data.objects.remove(o)


def main(given):
    _, out, path = given
    began = time.time()
    who, said, man, hat = chosen(path)
    want = wanted(said, man)
    head = Head(os.path.join(out, who + "_face.npz"))
    style = STYLES[want["hair"]["style"]] if want["hair"] else {}
    if hat and style:
        style = dict(style, lift=min(style["lift"], PRESSED / max(want["hair"]["volume"], .01)))
    long = style.get("rests")    # it reaches the shoulders, or lies on them
    deep = {"drawn": 20, "fall": style.get("cut", 0) + 10, "knot": style.get("tail", 0) + 4}.get(style.get("way"), 12)
    floor = head.P[CHIN][2] - deep * head.cm * (want["hair"]["length"] if want["hair"] else 1)
    around = worn(out, who, head, floor)
    room = Room(head, around, floor, style.get("way") == "fall")
    lying = rests(head, around, style["points"]) if long else None
    print(f"MAP {time.time() - began:.1f} s, a head of {head.cm * 100:.3f}")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    grown, about = {}, {}
    for i, (part, table, grow) in enumerate((("hair", STYLES, hair), ("beard", BEARDS, beard), ("brows", BROWS, brows))):
        for old in (f"{who}_{part}.abc", f"{who}_{part}_cards.fbx"):
            if os.path.exists(os.path.join(out, old)):
                os.remove(os.path.join(out, old))
        if not want[part]:
            continue
        face = os.path.join(out, who + "_face_colour.png")
        more = dict(picture=load(face)[..., :3]) if part == "brows" and os.path.exists(face) else {}
        X, more = grow(head, room, style if part == "hair" else table[want[part]["style"]], want[part], np.random.default_rng((zlib.crc32(who.encode()), i)), **more)    # no two people have the same locks
        if not np.isfinite(X).all():
            raise SystemExit(f"STOP: {part} has strands that lead nowhere")
        room.map = room.all if table[want[part]["style"]].get("way") in ("fall", "knot", "drawn") else room.skin    # between neck and collar is not inside
        deep = (room.at(X[:, 2:])[0] < -.001).mean()
        tips = want[part].get("tips")
        if tips:
            more["dyed"] = ends(X, more)
            np.save(os.path.join(out, f"{who}_{part}_dyed.npy"), np.reshape(more["dyed"], X.shape[:2]).astype(np.float16))    # for look.py: Blender does not read it from the .abc
        alembic(os.path.join(out, f"{who}_{part}.abc"), part, X, more, head, more["dyed"] if tips else None, lying if part == "hair" else None)
        grown[part] = (X, more, table[want[part]["style"]])
        about[part] = {**{k: want[part][k] for k in ("style", "melanin", "redness", "white")}, "strands": len(X), "points": int(X.shape[1]), **({"tips": list(tips)} if tips else {}), **({"rests": True} if part == "hair" and lying is not None else {})}
        print(f"GROWN {part} {want[part]['style']} {len(X)} strands, {deep:.2%} of them inside skin or clothes, after {time.time() - began:.1f} s")
    import hair_cards    # which uses this file
    hair_cards.main(out, who, head, room, grown, want, about)
    with open(os.path.join(out, who + "_hair.json"), "w", encoding="utf-8") as f:
        json.dump(about, f, indent=1)
    print(f"DONE in {time.time() - began:.1f} s")
    return head, grown


def chosen(path):
    """Their name, what the person file says of hair, whether they are a man, and whether they wear a hat. The file is Python and runs as code."""
    said = {"np": np, "EYES": person.EYES}
    with open(path, encoding="utf-8") as f:
        exec(compile(f.read(), path, "exec"), said)
    hat = any(person.wardrobe().get(a, {}).get("where") == "skull" for a in said.get("accessories") or ())
    return os.path.splitext(os.path.basename(path))[0], said.get("hair") or {}, (said.get("body") or {}).get("gender", 0) >= .5, hat

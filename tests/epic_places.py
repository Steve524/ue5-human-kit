"""Makes scripts/engine/epic_places.npz: where on Epic's head the face finder's 478 points lie, and how far from there the kit's own head has them.
Heads of known shape are drawn and found, which lays the points on Epic's skin. Then other pictures of them are fitted as anybody's would be, and what is steadily off is kept.

Needs what tests/places.py needs, and a folder with what Unreal writes of Epic's presets, unpacked to numpy:
  <preset>_Head.npz                    p (points, metres), t (triangles), uv (triangles x 3 x 2), s (the slot of each), names (of the slots): the finest level of export_geometry's head
  <who>_T_Head_LOD5to7_BC.png, _T_Teeth_BC, _T_EyeSclera[LR]_BC, _T_EyeIris[LR]_BC    of two or more finished MetaHumans: the skins to draw them in
  python tests/epic_places.py draw <assets> <folder> <drawn.npz> [seed] [heads]    about 10 s a head; several seeds can run side by side
  python tests/epic_places.py make <assets> <folder> <drawn.npz> [...]             writes epic_places.npz
  python tests/epic_places.py try  <assets> <folder> <drawn.npz>                   a seed that make did not get: how near its faces come from their pictures
"""
import glob
import os
import sys

import numpy as np

import places
from places import ENGINE, WIDE, camera, unit

sys.path.insert(0, os.path.dirname(ENGINE))
import ict
import likeness
import meta_like
from raster import draw, sample

SMALL = .72    # so much of the picture the whole head fills, or a side view has no ground round it


class Epic:
    def __init__(self, folder):
        self.names, heads = [], []
        for f in sorted(glob.glob(os.path.join(folder, "*_Head.npz"))):
            with np.load(f) as d:
                d = dict(d)
            self.names.append(os.path.basename(f)[:-9])
            slots = [str(n).split("_shader")[0] for n in d["names"]]
            self.t, self.uv, self.slot = d["t"], d["uv"], np.array(slots)[d["s"]]
            eyes = np.mean([d["p"][np.unique(self.t[self.slot == n])].mean(0) for n in ("eyeLeft", "eyeRight")], 0)
            heads.append(d["p"] - eyes + (0, -.055, .03))    # the eyes where the kit's plain head has them
        self.P, self.mean = np.array(heads), np.mean(heads, 0)
        show = np.isin(self.slot, ("head", "teeth", "eyeLeft", "eyeRight"))
        self.tri, self.uvs, self.slots = self.t[show], self.uv[show], self.slot[show]
        self.skin = self.t[self.slot == "head"]
        used = np.unique(self.skin)
        self.face = used[(self.mean[used, 1] < -.045) & (abs(self.mean[used, 2]) < .08) & (abs(self.mean[used, 0]) < .065)]

    def dressed(self, folder):
        import cv2
        out, grid = [], np.mgrid[0:1024, 0:1024][::-1].transpose(1, 2, 0) - 511.5
        for f in sorted(glob.glob(os.path.join(folder, "*_T_Teeth_BC.png"))):
            read = lambda n: cv2.resize(cv2.imread(f.replace("_T_Teeth_BC", f"_T_{n}_BC")), (1024, 1024), interpolation=cv2.INTER_AREA)[::-1, :, ::-1].astype(np.float32) / 255
            skin = dict(head=read("Head_LOD5to7"), teeth=read("Teeth"))
            for name, k in (("eyeLeft", "L"), ("eyeRight", "R")):    # the iris lies in the middle of the white
                iris = cv2.remap(read("EyeIris" + k), np.float32(grid * 2.77 + 511.5), None, cv2.INTER_LINEAR)
                m = np.clip((.155 - np.hypot(*grid.transpose(2, 0, 1)) / 1024) / .01 + .5, 0, 1)[..., None]
                skin[name] = read("EyeSclera" + k) * (1 - m) + iris * m
            out.append(skin)
        return out

    def drawn(self, p, skin, yaw, pitch):
        xy, near = camera(p, yaw, pitch)
        t, n = self.tri.ravel(), np.zeros_like(p)
        c = np.cross(p[self.tri[:, 1]] - p[self.tri[:, 0]], p[self.tri[:, 2]] - p[self.tri[:, 0]])
        for j in range(3):
            np.add.at(n, self.tri[:, j], c)
        which = np.searchsorted(sorted(skin), self.slots)
        got, seen = draw(np.stack([xy[:, 0], WIDE - xy[:, 1]], 1)[t].astype(np.float32), np.arange(len(t)).reshape(-1, 3), (WIDE, WIDE),
                         np.concatenate([self.uvs.reshape(-1, 2), np.repeat(which, 3)[:, None], unit(n)[t]], 1).astype(np.float32), near[t].astype(np.float32))
        out, slot = np.full((WIDE, WIDE, 3), .62, np.float32), np.round(got[..., 2]).astype(int)
        light = .72 + .28 * np.clip(got[..., 3:6] @ (np.array((-.3, -.8, .5)) / .99), 0, 1)
        for i, name in enumerate(sorted(skin)):
            on = seen & (slot == i)
            out[on] = sample(skin[name], got[on][:, :2] % 1)[:, :3] * light[on][:, None]
        return np.uint8(np.clip(out[::-1], 0, 1) * 255)


class Laid:
    """A head as places.Head's own functions want one."""
    under, laid = places.Head.under, places.Head.laid

    def __init__(self, skin, p):
        self.skin, self.V = skin, p


at = lambda p, tri, share: np.einsum("ijk,ij->ik", p[tri], share.astype(float))


def drawn(assets, folder, to, seed=1, heads=14):
    import cv2
    import pictures
    epic, kit = Epic(folder), ict.load(os.path.join(assets, "ict", ict.FILE))
    skins, find, rng, out = epic.dressed(folder), pictures.Finder(os.path.join(assets, "pictures", "face_landmarker.task")), np.random.default_rng(int(seed)), []
    table, middle = likeness.table(), np.array((0, -.03, 0))
    big = lambda im: cv2.resize(im[..., ::-1], (2 * WIDE, 2 * WIDE), interpolation=cv2.INTER_CUBIC)
    for _ in range(int(heads)):
        a, b, c = rng.choice(len(epic.P), 3, replace=False)
        u, v, skin = rng.uniform(-.35, 1.35), rng.uniform(-.3, .3), skins[rng.integers(len(skins))]
        p = epic.P[a] * (1 - u) + epic.P[b] * u + v * (epic.P[c] - epic.P[a])
        view = rng.uniform(-5, 5), rng.uniform(-5, 5)
        got = find(epic.drawn(p, skin, *view)[..., ::-1].copy())
        small, pics = (p - middle) * SMALL + middle, []
        for yaw in (rng.uniform(-4, 4), rng.uniform(35, 45)):
            seen = find(big(epic.drawn(small, skin, yaw, rng.uniform(-3, 3))))
            pics.append(seen and dict(size=(2 * WIDE,) * 2, points=seen[0]))
        if not got or not all(pics):
            continue
        line, side = pictures.side_line(big(epic.drawn(small, skin, 90, 0)), "side")
        fit = likeness.Fit(kit, ict.SKIN).solve([*pics, dict(size=(2 * WIDE,) * 2, points=None, outline=line, side=side)])
        q = fit.V + np.tensordot(fit.w, fit.I, 1)
        q = q[:ict.SKIN] + fit.rest([*pics, dict(points=None)])
        out.append((p, Laid(epic.skin, p).under(p, got[0], *view), at(q, table["tri"][0], table["share"][0])))
    np.savez_compressed(to, **{k: np.array([o[i] for o in out], np.float32) for i, k in enumerate(("shape", "place", "fitted"))})
    print("DRAWN", len(out), "heads")


def make(assets, folder, *files):
    epic, kit, table = Epic(folder), ict.load(os.path.join(assets, "ict", ict.FILE)), likeness.table()
    d = [np.load(f) for f in files]
    d = {k: np.concatenate([x[k] for x in d]).astype(float) for k in ("shape", "place", "fitted")}
    spots = []
    for p, place in zip(d["shape"], d["place"]):    # where it is on the middle head
        tri, share = Laid(epic.skin, p).laid(np.nan_to_num(place))
        spots.append(np.where(np.isnan(place[:, :1]), np.nan, at(epic.mean, tri, share)))
    middle, gone = np.nanmedian(spots, 0), np.isnan(spots)[..., 0].mean(0)
    left = np.where(gone > .3, 1., np.nanmedian(np.linalg.norm(spots - middle, axis=2), 0))
    tri, share = Laid(epic.skin, epic.mean).laid(np.nan_to_num(middle))
    corner = {tuple(t): uv for t, uv in zip(epic.skin.tolist(), epic.uv[epic.slot == "head"])}
    uv = np.array([s @ corner[tuple(t)] for t, s in zip(tri.tolist(), share)])
    save(uv, left, steadily(d, kit, table, tri, share, left))
    print("PLACES", int((gone > .3).sum()), "points lost; the rest lie within", *np.round(np.percentile(left[gone <= .3], (50, 90)) * 1000, 1), "mm (half of them, nine tenths)")


def steadily(d, kit, table, tri, share, left):
    """How far Epic's points lie from the fitted ones, on the plain head: the mean of all."""
    plain = at(kit["V"].astype(float), table["tri"][0], table["share"][0])
    sure = 1 / (np.hypot(table["left"][0], left) + .0005)
    much, off = np.where(sure > meta_like.SURE, sure, 0) ** 2, []
    onto = lambda a, b: (lambda turn, size, shift: a @ turn * size + shift)(*meta_like.laid(a, b, much))
    for p, fitted in zip(d["shape"], d["fitted"]):
        here = onto(fitted, plain)
        off.append(onto(at(p, tri, share), here) - here)
    return np.mean(off, 0)


def save(uv, left, off):
    np.savez_compressed(os.path.join(ENGINE, "epic_places.npz"), uv=uv.astype(np.float32), left=left.astype(np.float32), off=off.astype(np.float32))


def tried(assets, folder, file):
    """Every head of the file from the pictures of the next, and how far off that starts and ends."""
    epic, table = Epic(folder), likeness.table()
    with np.load(os.path.join(ENGINE, "epic_places.npz")) as k:
        k = dict(k)
    tri, share = meta_like.spots(epic.uv[epic.slot == "head"], epic.skin, k["uv"])
    sure = 1 / (np.hypot(table["left"][0], k["left"]) + .0005)
    much, d, used, out = np.where(sure > meta_like.SURE, sure, 0) ** 2, np.load(file), np.unique(epic.skin), []
    plain = at(ict.load(os.path.join(assets, "ict", ict.FILE))["V"].astype(float), table["tri"][0], table["share"][0])
    for i in range(len(d["shape"])):
        p, true, found = d["shape"][i - 1].astype(float), d["shape"][i].astype(float), d["fitted"][i].astype(float)
        turn, size, _ = meta_like.laid(found, plain, much)
        found, here = found + k["off"] @ turn.T / size, at(p, tri, share)
        turn, size, shift = meta_like.laid(found, here, much)
        q = p.copy()
        q[used] = meta_like.drawn(p[used], here, found @ turn * size + shift, sure)
        out.append([places.apart(a[epic.face], true[epic.face]) for a in (p, q)])
    print("TRIED", f"{len(out)} heads, mean mm off: somebody else's %.2f, made like the pictures %.2f" % tuple(np.mean(out, 0)))


if __name__ == "__main__":
    dict(draw=drawn, make=make)[sys.argv[1]](*sys.argv[2:]) if sys.argv[1] != "try" else tried(*sys.argv[2:])

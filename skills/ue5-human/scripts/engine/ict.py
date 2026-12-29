"""ICT-FaceKit (USC Institute for Creative Technologies, MIT) as one small file: the head every open person's face is bent from.

Run once by human.py: blender -b --factory-startup -P ict.py -- <the kit's unpacked folder> <to.npz>
What nobody sees is left out (eye sockets, wisdom teeth, the backs of the eyes), what is hardly seen is made lighter; the face keeps every point.
Points 0 to SKIN are the kit's own numbers. x to their left, face to -Y, z up, metres.
"""
import json
import os
import sys

import numpy as np

FILE = "head_2.npz"    # another number when pack() makes something else: human.py then packs it anew
SKIN = 11248    # the points of face, back of the head and neck: they come first
FACE = 9409    # of these the face
SLOTS = ("face", "back", "mouth", "teeth", "eye", "cornea", "wet", "shade", "lash")
SHARE = dict(socket=.30, gums=.42, teeth=.38)    # of their triangles that stay
FRONT = ((17895, 18391), (20079, 20619))    # the teeth one sees, from one canine to the other, above and below: all of theirs
WISDOM = ((17039, 17230), (19056, 19426), (21272, 21451))
EYES = ((21451, 22221, 23021), (23021, 23791, 24591))    # left and right: where the shell, the iris and the next part begin
turned = lambda a: np.stack([a[..., 0], -a[..., 2], a[..., 1]], -1) * .01


def points(path):
    with open(path) as f:
        words = f.read()
    a = words.index("\nv ") + 1
    b = min((i for i in (words.find("\n" + k, a) for k in ("vt ", "vn ", "f ", "g ", "o ", "usemtl")) if i > 0), default=len(words))
    return np.array(words[a:b].replace("v", " ").split(), np.float32).reshape(-1, 3)


def neutral(path):
    """Points, the sheet's places, faces of four (-1 fills up), their places on the sheet, and their material's name."""
    vt, F, FT, M, name = [], [], [], [], None
    with open(path) as f:
        for l in f:
            if l.startswith("vt "):
                vt.append([float(x) for x in l.split()[1:3]])
            elif l.startswith("usemtl"):
                name = l.split()[1]
            elif l.startswith("f "):
                c = [x.split("/") for x in l.split()[1:]]
                pad = [-1] * (4 - len(c))
                F.append([int(x[0]) - 1 for x in c] + pad)
                FT.append([int(x[1]) - 1 for x in c] + pad)
                M.append(name)
    return points(path), np.array(vt, np.float32), np.array(F), np.array(FT), np.array(M)


def lighter(V, F, UV, share, held):
    """Fewer triangles by Blender's own reduction. held: points that stay where they are. Gives points, faces and UVs of its own."""
    import bpy
    used, f = np.unique(F[F >= 0], return_inverse=True)
    faces = np.full(F.shape, -1)
    faces[F >= 0] = f
    me = bpy.data.meshes.new("part")
    me.from_pydata((V[used] * 100).tolist(), [], [[int(i) for i in q if i >= 0] for q in faces])
    me.uv_layers.new(name="uv").data.foreach_set("uv", UV[F >= 0].astype(np.float32).ravel())
    o = bpy.data.objects.new("part", me)
    bpy.context.scene.collection.objects.link(o)
    g = o.vertex_groups.new(name="free")
    for i, v in enumerate(used):
        g.add([i], 0. if held[v] else 1., "REPLACE")
    m = o.modifiers.new("d", "DECIMATE")
    m.ratio, m.use_collapse_triangulate, m.vertex_group, m.vertex_group_factor = share, True, "free", 10
    done = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    p = np.array([v.co for v in done.vertices]) / 100
    q = np.array([tuple(x.vertices) + (-1,) for x in done.polygons])
    uv = np.array([d.uv for d in done.uv_layers[0].data]).reshape(-1, 3, 2)
    o.to_mesh_clear()
    bpy.data.objects.remove(o)
    return p, q, np.concatenate([uv, np.zeros((len(uv), 1, 2))], 1)


def apart(F, count):
    """A number for every point that says which loose piece of the mesh it belongs to."""
    piece = np.arange(count)
    q = np.where(F >= 0, F, F[:, :1])
    while True:
        low = piece[q].min(1)
        new = piece.copy()
        np.minimum.at(new, q.ravel(), np.repeat(low, 4))
        if np.array_equal(new, piece):
            return np.unique(piece, return_inverse=True)[1]
        piece = new


def pack(kit, to):
    from mesh import nearest
    D = os.path.join(kit, "FaceXModel")
    raw, vt, F, FT, M = neutral(os.path.join(D, "generic_neutral_mesh.obj"))
    known = json.load(open(os.path.join(D, "vertex_indices.json"), encoding="utf-8"))
    names = known["expressions"]
    deltas = np.stack([points(os.path.join(D, n + ".obj")) - raw for n in [f for f in (f"identity{i:03d}" for i in range(100))] + names])
    V, deltas = turned(raw.astype(float)), turned(deltas)
    UV = np.where((F >= 0)[..., None], vt[FT], 0)
    UV = UV - np.floor((UV.sum(1) / (F >= 0).sum(1)[:, None]))[:, None] * (F >= 0)[..., None]    # each sheet from 0 to 1
    low, mid = np.where(F >= 0, F, 10 ** 9).min(1), F.max(1)
    inside = lambda a, b: (mid >= a) & (mid < b)
    socket = (M == "M_BackHead") & inside(SKIN, 13294)
    slot = np.full(len(F), -1)
    slot[M == "M_Face"] = 0
    slot[(M == "M_BackHead") & (mid < SKIN)] = 1
    for i, k in ((2, "M_GumsTongue"), (3, "M_Teeth"), (6, "M_LacrimalFluid"), (7, "M_EyeOcclusion"), (8, "M_EyeLashes")):
        slot[M == k] = i
    slot[socket] = 2
    for a, b in WISDOM:
        slot[inside(a, b)] = -1
    middle = np.stack([V[q[q >= 0]].mean(0) for q in F])
    for shell, iris, end in EYES:
        ball = V[shell:iris]
        front = ball[ball[:, 1] < ball[:, 1].min() + .0004].mean(0)
        centre = np.array((front[0], np.median(ball[:, 1]), front[2]))
        away = middle - centre
        angle = np.degrees(np.arccos(np.clip(-away[:, 1] / np.linalg.norm(away, axis=1), -1, 1)))
        mine = inside(iris, end) & (angle < 128)    # when it turns, its edge must not come out from under the lids
        slot[mine] = 4
        for i in np.nonzero(mine)[0]:    # some of the kit's look inwards
            q = V[F[i]]
            if np.cross(q[1] - q[0], q[2] - q[0]) @ away[i] < 0:
                n = (F[i] >= 0).sum()
                F[i, :n], UV[i, :n] = F[i, :n][::-1].copy(), UV[i, :n][::-1].copy()
        slot[inside(shell, iris) & (angle < 48)] = 5
    UV[slot == 2, :, 0] *= .5    # gums and tongue on the left half of the mouth's sheet, its inside on the right
    UV[socket, :, 0] += .5 * (F[socket] >= 0)
    # What stays as it is, and what is made lighter: that takes its shapes from the places it lies on.
    count = np.bincount(F[slot >= 0][F[slot >= 0] >= 0], minlength=len(V))
    P, D_, faces, uvs, slots = [V[:SKIN]], [deltas[:, :SKIN]], [], [], []
    skin = slot < 2
    faces.append(F[skin & (slot >= 0)])
    uvs.append(UV[skin & (slot >= 0)])
    slots.append(slot[skin & (slot >= 0)])
    rim = np.arange(len(V)) < SKIN
    at = SKIN
    gums = slot == 2
    seen = np.any([inside(a, b) for a, b in FRONT], axis=0)
    for which, share in ((socket, SHARE["socket"]), (gums & ~socket, SHARE["gums"]), ((slot == 3) & ~seen, SHARE["teeth"]), ((slot == 3) & seen, 1), *((slot == k, 1) for k in (4, 5, 6, 7, 8))):
        f, uv = F[which], UV[which]
        used, back = np.unique(f[f >= 0], return_inverse=True)
        if share < 1:
            tri = np.concatenate([f[:, :3], f[f[:, 3] >= 0][:, [0, 2, 3]]])
            shift = np.zeros_like(V)    # teeth touch: each piece is taken aside, or a lower tooth would learn to move from the upper one beside it
            shift[used, 0] = np.unique(apart(f, len(V))[used], return_inverse=True)[1] if share != SHARE["socket"] else 0
            p, q, uv = lighter(V + shift, f, uv, share, rim)
            t, w, _ = nearest((V + shift).astype(np.float32), tri.astype(np.int32), p.astype(np.float32))
            p = p - shift[tri[t, 0]]
            d = sum(deltas[:, tri[t, j]] * w[None, :, j, None] for j in range(3))
            mine = np.arange(len(p)) + at
            near = np.linalg.norm(p[:, None] - V[None, used[used < SKIN]], axis=2) if (used < SKIN).any() else np.ones((len(p), 1))
            on = near.min(1) < 1e-6
            free = np.cumsum(~on) - 1 + at
            mine = np.where(on, used[used < SKIN][near.argmin(1)] if (used < SKIN).any() else 0, free)    # sewn to the lips again
            p, d = p[~on], d[:, ~on]
            q = np.where(q >= 0, mine[q], -1)
        else:
            p, d, q = V[used], deltas[:, used], np.full(f.shape, -1)
            q[f >= 0] = back + at
        P.append(p)
        D_.append(d)
        faces.append(q)
        uvs.append(uv)
        slots.append(np.full(len(q), int(slot[which][0])))
        at += len(p)
    P, D_, faces, uvs, slots = np.concatenate(P), np.concatenate(D_, 1), np.concatenate(faces), np.concatenate(uvs), np.concatenate(slots)
    tris = {n: int(((faces[slots == i] >= 0).sum(1) - 2).sum()) for i, n in enumerate(SLOTS)}
    np.savez(to, V=P.astype(np.float32), I=(D_[:100] * 100).astype(np.float16), E=(D_[100:] * 100).astype(np.float16), F=faces.astype(np.int32), UV=uvs.astype(np.float32), slot=slots.astype(np.int8), names=names, slots=SLOTS, marks=known["idx_to_landmark_verts"])
    print("ICT packed", len(P), "points", sum(tris.values()), "triangles", tris, round(os.path.getsize(to) / 1e6, 1), "MB")


def load(path):
    """The packed head: V, I and E in metres, the rest as pack wrote it."""
    with np.load(path) as k:
        k = dict(k)
    k["I"], k["E"] = k["I"].astype(np.float32) * .01, k["E"].astype(np.float32) * .01
    k["names"], k["slots"] = [str(n) for n in k["names"]], [str(n) for n in k["slots"]]
    return close_pupils(k)


def close_pupils(k):
    """The kit's pupil is an open pipe through a hollow eye: one looked through it and out of the head, a hard white dot against a bright sky. A lid of points that are there goes behind it, so it turns with the eye."""
    V, F, UV, slot = k["V"], k["F"], k["UV"], k["slot"]
    eye = np.nonzero(slot == k["slots"].index("eye"))[0]
    lids, sheets = [], []
    for side in (1, -1):
        f = eye[V[F[eye][:, 0], 0] * side > 0]
        points, first = np.unique(F[f][F[f] >= 0], return_index=True)
        uv = UV[f][F[f] >= 0][first]
        ring = np.hypot(*(uv - .5).T)
        mid = V[points[ring < .095]].mean(0)
        x, z = V[points, 0] - mid[0], V[points, 2] - mid[2]
        wide = np.hypot(x, z)
        behind = (wide < .00175) & (V[points, 1] > mid[1])    # the pipe's far end
        turn = np.round(np.arctan2(z, x)[behind] / (np.pi / 12)).astype(int) % 24
        pick = [np.nonzero(behind)[0][turn == t][np.argmax(wide[behind][turn == t])] for t in np.unique(turn)]    # the widest in every direction
        a, b = pick[1:-1], pick[2:]
        lids += [(points[pick[0]], points[i], points[j], -1) for i, j in zip(a, b)]
        sheets += [(uv[pick[0]], uv[i], uv[j], (0, 0)) for i, j in zip(a, b)]
    k["F"] = np.concatenate([F, np.array(lids, F.dtype)])
    k["UV"] = np.concatenate([UV, np.array(sheets, UV.dtype)])
    k["slot"] = np.concatenate([slot, np.full(len(lids), k["slots"].index("eye"), slot.dtype)])
    return k


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    pack(*sys.argv[sys.argv.index("--") + 1:])

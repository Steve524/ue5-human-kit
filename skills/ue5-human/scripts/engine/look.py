"""Writes a finished person of the open route the way Blood Render takes one, to be photographed without Unreal.

blender -b -P look.py -- <out folder> <who> <folder to write into>
Python, because only Blender reads a .blend and an .abc. Reads <who>.blend, their pictures, <who>_hair.json with its .abc and _dyed.npy files and <who>_accessories.json with <who>_accessories.blend.
Writes <who>_all_{v,t,uv,m}.bin (centimetres, x to their left, y ahead, z up), <who>_hairs.bin and the pictures: Blood Render's people.blood says what is in each.
"""
import json
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paint import load, to_light, to_srgb

SLOT = dict(skin=0, face=1, back=2, mouth=3, teeth=4, eye=5, wet=6, clothes=7, shoes=8, lash=9, trousers=10, trim=11)
GEAR = 16    # glasses, hats and bags: this number and on
BEND = 7    # points of a hair's piece, as Blood Render takes them
PIECES, DYED = 3, 6    # a hair goes in so many, because each has one colour. With dyed ends in more, or the dye would begin in a step
STRONG = 4.6    # the picture of the clothes is that much too dark: 3.7 in cloth() of unreal/import_person.py, whose sun is brighter
COOL = .89, 1., 1.09    # this light is warmer on skin than Unreal's
ASH, LIGHT = .4, 1.5    # and turns brown hair orange and dark: so much of the colour goes, and so much lighter it gets
WHITE = .17, .16, .15    # a white hair: in unreal/open_build.py a little lighter


def picture(name):
    return load(os.path.join(SRC, name + ".png"))


def keep(name, a):
    h, w = a.shape[:2]
    i = bpy.data.images.new(name, w, h, alpha=False)
    i.colorspace_settings.name = "Non-Color"
    b = np.ones((h, w, 4), np.float32)
    b[..., :3] = a[..., :3]
    i.pixels.foreach_set(b.ravel())
    i.filepath_raw, i.file_format = os.path.join(OUT, f"{WHO}_{name}.png"), "PNG"
    i.save()


def flat(colour):
    return np.full((4, 4, 3), colour, np.float32)


def at(u, a):
    """What a picture holds at these places."""
    h, w = a.shape[:2]
    return a[np.clip((u[..., 1] * h).astype(int), 0, h - 1), np.clip((u[..., 0] * w).astype(int), 0, w - 1)]


def corners(o):
    """(three points, three places in the picture, points' numbers, material) of each triangle, in centimetres."""
    m = o.data
    m.calc_loop_triangles()
    n = len(m.loop_triangles)
    loops, points, slot = np.empty(n * 3, np.int32), np.empty(n * 3, np.int32), np.empty(n, np.int32)
    m.loop_triangles.foreach_get("loops", loops)
    m.loop_triangles.foreach_get("vertices", points)
    m.loop_triangles.foreach_get("material_index", slot)
    uv, v = np.zeros(len(m.loops) * 2, np.float32), np.empty(len(m.vertices) * 3, np.float32)
    if m.uv_layers:
        m.uv_layers[0].data.foreach_get("uv", uv)
    m.vertices.foreach_get("co", v)
    return v.reshape(-1, 3)[points.reshape(-1, 3)], uv.reshape(-1, 2)[loops.reshape(-1, 3)], points.reshape(-1, 3), slot


def cut(p, u, seen, n):
    """Where the picture is see-through: every triangle in n x n small ones, and of those the ones it shows."""
    small = []
    for i in range(n):
        for j in range(n - i):
            small.append([(i, j), (i + 1, j), (i, j + 1)])
            if i + j < n - 1:
                small.append([(i + 1, j), (i + 1, j + 1), (i, j + 1)])
    q = np.array(small, np.float32) / n
    w = np.concatenate([1 - q.sum(-1, keepdims=True), q], -1)    # small triangle, corner, share of each corner of the large one
    p, u = np.einsum("skc,tcd->tskd", w, p).reshape(-1, 3, 3), np.einsum("skc,tcd->tskd", w, u).reshape(-1, 3, 2)
    there = at(u.mean(1) % 1, seen) > .45
    return p[there], u[there]


class Parts:
    def __init__(s):
        s.p, s.u, s.slot = [], [], []

    def add(s, p, u, slot):
        s.p.append(p)
        s.u.append(u)
        s.slot.append(np.full(len(p), slot, np.int32))

    def write(s):
        p, u, slot = np.concatenate(s.p), np.concatenate(s.u), np.concatenate(s.slot)
        v, t = np.unique(np.round(p.reshape(-1, 3), 4), axis=0, return_inverse=True)
        u = np.clip(u, 0, 1)
        u[..., 1] = 1 - u[..., 1]
        for kind, a, form in (("v", v * (1, -1, 1), "<f4"), ("t", t, "<i4"), ("uv", u, "<f4"), ("m", slot, "<i4")):
            a.astype(form).tofile(os.path.join(OUT, f"{WHO}_all_{kind}.bin"))
        print("LOOK", len(slot), "triangles", {k: int((slot == i).sum()) for k, i in SLOT.items()}, "gear", int((slot >= GEAR).sum()))
        return set(slot.tolist())


def body_and_clothes(parts):
    for name in (WHO, WHO + "_outfit"):
        o = bpy.data.objects.get(name)
        if not o:
            continue
        p, u, points, slot = corners(o)
        shade = {}
        for k in ("Parts", "Trim"):    # which garment a point is of, as body.py painted it
            c = np.zeros(len(o.data.vertices) * 4, np.float32)
            if k in o.data.color_attributes:
                o.data.color_attributes[k].data.foreach_get("color", c)
            shade[k] = c.reshape(-1, 4)[points]
        for i, m in enumerate(o.data.materials):
            kind, mine = m.name.split(".")[0], slot == i
            if kind not in SLOT or not mine.any():
                continue
            if kind == "lash":
                parts.add(*cut(p[mine], u[mine], picture(f"{WHO}_lash_colour")[..., 3], 24), SLOT["lash"])
            elif kind == "clothes":
                which = np.where(shade["Trim"][mine][..., 0].mean(1) > .5, SLOT["trim"], np.where(shade["Parts"][mine][..., 1].mean(1) > .5, SLOT["trousers"], SLOT["clothes"]))
                seen = picture(f"{WHO}_clothes_colour")[..., 3]
                lace = at(np.concatenate([u[mine], u[mine].mean(1, keepdims=True)], 1), seen).min(1) < .5
                for k in np.unique(which):
                    parts.add(*cut(p[mine][lace & (which == k)], u[mine][lace & (which == k)], seen, 8), k)
                    parts.add(p[mine][~lace & (which == k)], u[mine][~lace & (which == k)], k)
            else:
                parts.add(p[mine], u[mine], SLOT[kind])


def gear(parts):
    """Glasses, hats and bags. Clear glass is left away: this light has none to see it by."""
    path, file, n = os.path.join(SRC, WHO + "_accessories.json"), os.path.join(SRC, WHO + "_accessories.blend"), 0
    if not os.path.exists(path) or not os.path.exists(file):
        return
    with open(path, encoding="utf-8") as f:
        told = json.load(f)
    with open(os.path.join(SRC, WHO + "_said.json"), encoding="utf-8") as f:
        worn = json.load(f).get("accessories") or ()    # what they wore before is in the folder still
    with bpy.data.libraries.load(file) as (have, want):
        want.objects = [o for o in have.objects if o.startswith(WHO + "_") and o[len(WHO) + 1:] in worn]
    for o in want.objects:
        what, (p, u, _, slot) = told[o.name.split(".")[0][len(WHO) + 1:]], corners(o)
        for i, k in enumerate(o.data.materials):
            kind = next((s for s in what["slots"] if k.name.split(".")[0].endswith(s)), None)
            if not kind or what["slots"][kind]["kind"] == "glass" or not (slot == i).any():
                continue
            s = what["slots"][kind]
            maps, tint = s.get("maps") or {}, np.array(s["colour"][:3])
            keep(f"gear{n}_c", to_srgb(to_light(picture(maps["colour"])[..., :3]) * tint) if "colour" in maps else flat(to_srgb(tint)))
            keep(f"gear{n}_n", picture(maps["normal"]) if "normal" in maps else flat((.5, .5, 1)))
            q, v = p[slot == i], u[slot == i]
            if s["kind"] == "lace":    # its picture goes on and on along the cloth, and Blood Render's pictures end at their edges
                seen = picture(maps["colour"])[..., 3]
                q, v = cut(q, v, seen, 6)
                v = v - np.floor(v.mean(1, keepdims=True))
            parts.add(q, v, GEAR + n)
            n += 1


def scalp(n, a, hair):
    """The skin between the hairs, in their colour, as the skin of unreal/open_build.py has it."""
    file = os.path.join(SRC, WHO + "_scalp.png")
    if n == "skin" or not hair or "scalp_colour" not in hair or not os.path.exists(file):
        return a
    h, w = a.shape[:2]
    v, u = np.mgrid[0:h, 0:w]
    much = at(np.stack([(u + .5) / w, (v + .5) / h], -1), picture(WHO + "_scalp"))[..., 1 if n == "back" else 0, None]
    much = np.clip(much * (1.3 if hair["style"] == "buzz" else 1.12) * (1 - .75 * (hair.get("white") or 0)), 0, 1)
    return a * (1 - much) + np.array(hair["scalp_colour"]) * much


def pictures(there):
    with open(os.path.join(SRC, WHO + "_hair.json"), encoding="utf-8") as f:
        hair = json.load(f).get("hair")
    for n in ("skin", "face", "back", "mouth", "teeth", "eye", "shoes", "lash", "wet"):
        for kind, short, none in (("colour", "c", (0, 0, 0)), ("normal", "n", (.5, .5, 1))):
            file = f"{WHO}_{n}_{kind}"
            a = picture(file) if SLOT[n] in there and os.path.exists(os.path.join(SRC, file + ".png")) else flat(none)
            if kind == "colour" and n in ("skin", "face", "back"):
                a = to_srgb(scalp(n, to_light(a[..., :3]), hair) * COOL)
            keep(f"{n}_{short}", a)
    with open(os.path.join(SRC, WHO + "_said.json"), encoding="utf-8") as f:
        said = json.load(f)["body_is"]
    worn = os.path.exists(os.path.join(SRC, WHO + "_clothes_colour.png"))
    grey = to_light(picture(WHO + "_clothes_colour")[::2, ::2, :3]) * picture(WHO + "_clothes_masks")[::2, ::2, 1:2] if worn else flat((.1, .1, .1))
    normal = picture(WHO + "_clothes_normal")[::2, ::2] if worn else flat((.5, .5, 1))
    for n, k in (("clothes", "shirt_colour"), ("trousers", "trousers_colour"), ("trim", "trim_colour")):    # the picture is grey, the person says its colour
        keep(n + "_c", to_srgb(np.clip(grey * np.array(said.get(k) or (.7, .7, .7)) * STRONG, 0, 1)))
        keep(n + "_n", normal)


def dye(melanin, redness):
    """The colour hair has by its melanin, by Unreal's own rule (GetHairColorFromMelanin)."""
    much = -np.log(max(1 - melanin, 1e-4))
    c = np.exp(-6.1 * np.sqrt(much * ((1 - redness) * np.array((.506, .841, 1.653)) + redness * np.array((.343, .733, 1.924)))))
    return LIGHT * (c * (1 - ASH) + c.mean() * ASH)


def hairs():
    rows = []
    with open(os.path.join(SRC, WHO + "_hair.json"), encoding="utf-8") as f:
        told = json.load(f)
    for part, h in told.items():
        file = os.path.join(SRC, f"{WHO}_{part}.abc")
        if not isinstance(h, dict) or not os.path.exists(file):
            continue
        bpy.ops.wm.alembic_import(filepath=file)
        c, k, n = bpy.context.object.data, h["points"], h["strands"]
        p, r = np.empty(len(c.points) * 3, np.float32), np.empty(len(c.points), np.float32)
        c.attributes["position"].data.foreach_get("vector", p)
        c.attributes["radius"].data.foreach_get("value", r)
        p, r = p.reshape(-1, k, 3)[:n], r.reshape(-1, k)[:n]
        p = np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1)
        step, pieces = BEND - 1, DYED if h.get("tips") else PIECES
        to = np.linspace(0, k - 1, pieces * step + 1)
        i = np.minimum(to.astype(int), k - 2)
        w = to - i
        p = p[:, i] * (1 - w)[None, :, None] + p[:, i + 1] * w[None, :, None]
        r = r[:, i] * (1 - w) + r[:, i + 1] * w
        p = np.stack([p[:, a * step:a * step + BEND] for a in range(pieces)], 1).reshape(-1, BEND, 3)
        r = np.stack([r[:, a * step:a * step + BEND].mean(1) for a in range(pieces)], 1).ravel()
        luck = np.random.default_rng(1)
        tone = np.tile(dye(h["melanin"], h["redness"]), (len(p), 1))
        if h.get("white"):
            tone[np.repeat(luck.random(n) < h["white"], pieces)] = WHITE
        if h.get("tips"):
            dyed = np.load(os.path.join(SRC, f"{WHO}_{part}_dyed.npy"))
            w = dyed[:, np.linspace(0, k - 1, 2 * pieces + 1)[1::2].round().astype(int)].reshape(-1, 1)    # in the middle of each piece
            tone = tone * (1 - w) + np.array(h["tips"]) * w
        rows.append(np.concatenate([p.reshape(-1, BEND * 3), tone, r[:, None] * 2], 1))
        print("LOOK", part, n, "hairs")
    np.concatenate(rows or [np.zeros((1, BEND * 3 + 4))]).astype("<f4").tofile(os.path.join(OUT, WHO + "_hairs.bin"))


if __name__ == "__main__":
    SRC, WHO, OUT = sys.argv[sys.argv.index("--") + 1:]
    os.makedirs(OUT, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=os.path.join(SRC, WHO + ".blend"))
    all_of_them = Parts()
    body_and_clothes(all_of_them)
    gear(all_of_them)
    pictures(all_of_them.write())
    hairs()

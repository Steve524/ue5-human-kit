"""Lace, bows, a headdress and the frill of a sock: small things, made here, that go with the clothes in a colour of their own.

All of them share one corner of the clothes' picture, beside the trousers (paint_clothes leaves it free): below, satin; above it one tile of lace, whose holes are cut out in Unreal.
Metres, on the mannequin. Points marked "Trim" get red in their vertex colour, by which the material knows them; those marked "Skirt" keep the bones they are given here.
"""
import math
import os

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

import person
from mesh import note, places, tree_of
from paint import step
from raster import blur

SATIN, LACE = (.004, .055), (.066, .212)    # where on the picture, up it
TILE = .050    # metres of lace across one tile, with two scallops
WAVES = 6    # columns of the mesh for each


CLOTHES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "clothes")


def pattern(h, w):
    """One tile of lace, drawn by hand for Mars: close cloth with flowers, sewn on at the top, and an openwork edge with two scallops below. How light each spot is, and whether there is thread, 0 to 1. Row 0 is the bottom."""
    image = bpy.data.images.load(os.path.join(CLOTHES, "lace.png"), check_existing=False)
    image.colorspace_settings.name = "Non-Color"
    image.scale(max(1, round(w * .94)), h)
    a = np.empty(image.size[0] * h * 4, np.float32)
    image.pixels.foreach_get(a)
    bpy.data.images.remove(image)
    a = a.reshape(h, -1, 4)[:, (np.arange(w) - round(w * .03)) % round(w * .94)]    # the tile fills .94 of the strip, see made(), and goes on at its sides
    return a[..., 0], a[..., 3]


def paint_corner(colour, normal, masks, left):
    """The corner of the clothes' three pictures (arrays, row 0 at the bottom) from column `left` on."""
    size = len(colour)
    white = 1.55 / 6
    srgb = lambda v: v * 12.92 if v <= .0031308 else 1.055 * v ** (1 / 2.4) - .055
    rows = slice(0, int(size * LACE[1]) + 8)
    colour[rows, left:] = (*[srgb(white)] * 3, 1)
    normal[rows, left:] = (.5, .5, 1)
    masks[rows, left:] = (.42, 1, 0)
    a, b = int(size * LACE[0]), int(size * LACE[1])
    lace, thread = pattern(b - a, size - left)
    colour[a:b, left:, 3] = thread
    colour[a:b, left:, :3] = np.array([srgb(white * k) for k in np.linspace(.55, 1, 64)])[np.clip((lace * 63).astype(int), 0, 63)][..., None]
    gy, gx = np.gradient(lace)
    n = np.stack([-gx * .8, -gy * .8, np.ones_like(lace)], 2)
    normal[a:b, left:] = n / np.linalg.norm(n, axis=2, keepdims=True) * .5 + .5
    masks[a:b, left:] = (.85, 1, 0)


def made(name, sheets, bones, left, still=True):
    """One object of several sheets: (points rows x columns x 3, closed, u and v at every corner as functions of the column and row, 0 to 1). bones: (points) -> {bone: how much}."""
    p, faces, uvs, at = [], [], [], 0
    for grid, closed, place in sheets:
        rows, many = grid.shape[:2]
        i, j = np.mgrid[0:rows - 1, 0:many - (not closed)]
        n = (j + 1) % many
        faces.append(np.stack([i * many + j, (i + 1) * many + j, (i + 1) * many + n, i * many + n], -1).reshape(-1, 4) + at)
        u, v = place(np.stack([j, j, j + 1, j + 1], -1).reshape(-1, 4), np.stack([i, i + 1, i + 1, i], -1).reshape(-1, 4) / (rows - 1), many)
        uvs.append(np.stack([left + (1 - left) * (.03 + .94 * u), v], -1))
        p.append(grid.reshape(-1, 3))
        at += rows * many
    p, faces, uvs = np.concatenate(p), np.concatenate(faces), np.concatenate(uvs)
    me = bpy.data.meshes.new(name)
    me.from_pydata(p.tolist(), [], faces.tolist())
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", uvs.astype(np.float32).ravel())
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    me.color_attributes.new("Parts", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.tile(np.array((0, 1, 0, 0), np.float32), len(p)))
    note(o, "Skirt", np.ones((len(p), 3)))
    note(o, "Trim", np.ones((len(p), 3)))
    note(o, "Still", np.full((len(p), 3), float(still)))    # nothing lets it out or pushes it
    for bone, w in bones(p).items():
        g = o.vertex_groups.new(name=bone)
        for k in np.nonzero(w > .004)[0]:
            g.add([int(k)], float(w[k]), "REPLACE")
    me.shade_smooth()
    return o


def of_lace(column, row, many, wide=WAVES):
    """Tiles side by side, so many columns each: the seam on top."""
    first = column.min(1, keepdims=True) // wide * wide
    return (column - first) / wide, LACE[1] - .001 - (LACE[1] - LACE[0] - .002) * row


def folds(name, high, low):
    """Cloth that was draped and folded by hand on Mars, as it can be laid round anybody: turn (radians from the middle of the back), how far it stands off a plain fall and how far it has come down, in metres. high and low: which of its rows and columns are wanted, every so many."""
    with np.load(os.path.join(CLOTHES, "frilled_skirt", "folds.npz")) as f:
        a = f[name][::high, ::low].astype(float)
    return a[..., 0] / 2000, a[..., 1] / 20000, a[..., 2] / 20000


def of_satin(column, row, many):
    return column / max(many - 1, 1), SATIN[0] + (SATIN[1] - SATIN[0]) * row


def lace_round(ring, out, down, deep, full=.004, rows=6):
    """A gathered frill on a loop of places (n x 3, n a multiple of WAVES): out and down, the ways it stands off and hangs."""
    n = len(ring)
    wave = np.cos(np.arange(n) / WAVES * math.tau)
    v = np.linspace(0, 1, rows)[:, None, None]
    return ring[None] + down * deep * v + out * ((.35 * deep * v ** 1.3) + full * v * wave[None, :, None])


def sock_frills(flesh, high, left, layers=1):
    """Lace round the top of each sock, turned down over it; or several layers of it, one over the other, under a plain cuff."""
    from skirts import WAYS, outline
    p, sheets = places(flesh), []
    if layers > 1:    # Mars's own, three of them
        for sign in (1, -1):
            for k in range(layers):
                turn, out, down = folds(f"sock{k % 3 + 1}", 1, 1)
                top = high - .016 - .042 * k
                leg = p[(p[:, 0] * sign > 0) & (abs(p[:, 2] - top) < .06)]
                middle = (leg[:, :2].min(0) + leg[:, :2].max(0)) / 2
                r = outline((leg - (*middle, 0)) * (sign, 1, 1), [top, top - down.max() / 2], .03).max(0) + .0025
                off = np.interp(turn / math.tau % 1 * WAYS, np.arange(WAYS + 1), np.r_[r, r[0]]) + out
                sheets.append((np.stack([middle[0] + sign * np.cos(turn) * off, middle[1] + np.sin(turn) * off, top - down], -1)[:, ::sign], True, lambda c, r, n: of_lace(c, r, n, 8)))
        return made("sock_lace", sheets, lambda p: {"calf_l": 1. * (p[:, 0] > 0), "calf_r": 1. * (p[:, 0] <= 0)}, left)
    for sign in (1, -1):
        leg = p[(p[:, 0] * sign > 0) & (abs(p[:, 2] - high) < .06)]
        middle = np.append((leg[:, :2].min(0) + leg[:, :2].max(0)) / 2, 0)
        r = outline(leg - middle, [high], .03).max(0) + .0025
        n = max(5, round(float(r.mean()) * math.tau / TILE * 1.5)) * WAVES
        a = np.arange(n) / n * math.tau
        way = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
        ring = middle + way * np.interp(a / math.tau * WAYS, np.arange(WAYS + 1), np.r_[r, r[0]])[:, None] + (0, 0, high)
        sheets.append((lace_round(ring, way, np.array((0, 0, -1.)), .032, .004), True, of_lace))
    return made("sock_lace", sheets, lambda p: {"calf_l": 1. * (p[:, 0] > 0), "calf_r": 1. * (p[:, 0] <= 0)}, left)


def frills(shirt, path, left, sheet):
    """The ruffles, lace and buttons that were drawn with a garment: every point has its place on the garment's picture and how far it stands off, so they come along wherever the cloth went.
    sheet: from the garment's own picture to where that lies on everybody's. Returns one object, and where the buttons go, as (sideways, height)."""
    me = shirt.data
    me.calc_loop_triangles()
    tri, loop = (np.array([getattr(t, k)[:] for t in me.loop_triangles]) for k in ("vertices", "loops"))
    uv, p = np.array([u.uv[:] for u in me.uv_layers[0].data]), places(shirt).astype(float)
    flat = np.c_[uv[loop].reshape(-1, 2), np.zeros(3 * len(loop))]
    picture = BVHTree.FromPolygons(flat.tolist(), np.arange(len(flat)).reshape(-1, 3).tolist())
    n = np.empty(len(p) * 3, np.float32)
    me.vertices.foreach_get("normal", n)
    n = n.reshape(-1, 3).astype(float)
    e = np.array([x.vertices[:] for x in me.edges])
    many = np.maximum(np.bincount(e.ravel(), minlength=len(p)), 1)[:, None]
    for _ in range(6):    # over the small folds, not with each of them
        n = n + np.stack([np.bincount(e[:, 0], n[e[:, 1], k], len(p)) + np.bincount(e[:, 1], n[e[:, 0], k], len(p)) for k in range(3)], 1) / many
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    names = [g.name for g in shirt.vertex_groups]
    held = np.zeros((len(p), len(names)))
    for v in me.vertices:
        for g in v.groups:
            held[v.index, g.group] = g.weight

    def onto(spots):
        at = np.empty((len(spots), 3), int)
        w = np.empty((len(spots), 3))
        for i, s in enumerate(sheet(spots[:, :2])):
            q, _, f, _ = picture.find_nearest((*s, 0))
            a, b, c = flat[3 * f:3 * f + 3, :2]
            x = np.linalg.lstsq(np.stack([b - a, c - a], 1), np.array(q[:2]) - a, rcond=None)[0]
            at[i], w[i] = tri[f], (1 - x.sum(), *x)
        out = (n[at] * w[..., None]).sum(1)
        out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
        return (p[at] * w[..., None]).sum(1) + out * spots[:, 2:], (held[at] * w[..., None]).sum(1)
    verts, faces, uvs, pull, laced, at = [], [], [], [], [], 0
    with np.load(path) as d:
        spots = onto(d["buttons"])[0]
        for name in sorted(k for k in d.files if k != "buttons"):
            g = d[name].astype(float)
            g = g[[0, 2, 3, 4]] if len(g) == 5 else g    # its second row is hardly seen
            rows, cols = g.shape[:2]
            q, w = onto(g.reshape(-1, 3))
            q = q.reshape(rows, cols, 3)
            own = sheet(g.reshape(-1, 3)[:, :2]).reshape(rows, cols, 2)
            first = 0 if name.startswith("lace") else rows - 2    # a ruffle is of the garment's cloth, with lace along its edge
            for a, b, lace in ((0, first, False), (first, rows - 1, True)):
                if a == b:
                    continue
                k = np.arange(a, b + 1)
                i, j = np.mgrid[0:len(k) - 1, 0:cols - 1]
                quad = np.stack([i * cols + j, (i + 1) * cols + j, (i + 1) * cols + j + 1, i * cols + j + 1], -1).reshape(-1, 4)
                if lace:
                    c, r = np.stack([j, j, j + 1, j + 1], -1).reshape(-1, 4), np.stack([i, i + 1, i + 1, i], -1).reshape(-1, 4) / (len(k) - 1)
                    start = c.min(1, keepdims=True) // WAVES * WAVES
                    top = LACE[0] + (LACE[1] - LACE[0]) * (.62 if first == 0 else .45)    # its lower part, with the scallops
                    uvs.append(np.stack([left + (1 - left) * (.03 + .94 * (c - start) / WAVES), top - (top - LACE[0] - .001) * r], -1))
                else:
                    uvs.append(own[k].reshape(-1, 2)[quad])
                verts.append(q[k].reshape(-1, 3))
                pull.append(w.reshape(rows, cols, -1)[k].reshape(len(k) * cols, -1))
                laced.append(np.full(len(quad), lace))
                faces.append(quad + at)
                at += len(k) * cols
    verts, faces, uvs, pull = (np.concatenate(x) for x in (verts, faces, uvs, pull))
    new = bpy.data.meshes.new("frills")
    new.from_pydata(verts.tolist(), [], faces.tolist())
    new.uv_layers.new(name="UVMap").data.foreach_set("uv", uvs.astype(np.float32).ravel())
    o = bpy.data.objects.new("frills", new)
    bpy.context.scene.collection.objects.link(o)
    new.color_attributes.new("Parts", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.zeros(4 * len(verts), np.float32))
    for k in ("Skirt", "Still", "Rides"):    # they keep these bones, and nothing pushes them but the cloth they are on
        note(o, k, np.ones((len(verts), 3)))
    for i, name in enumerate(names):
        g = o.vertex_groups.new(name=name)
        for k in np.nonzero(pull[:, i] > .004)[0]:
            g.add([int(k)], float(pull[k, i]), "REPLACE")
    new.shade_smooth()
    print("FRILLS", 2 * len(faces), "triangles,", len(spots), "buttons")
    return o, [(float(x), float(z)) for x, _, z in spots]


def shaded(masks, path, sheet):
    """The shade ruffles throw on the cloth they lie on, and on one another, painted into its picture (row 0 at the bottom): in soft light they looked printed on without it."""
    size, dark = len(masks), np.zeros(masks.shape[:2], np.float32)
    with np.load(path) as d:
        for name in (k for k in d.files if k.startswith("frill")):
            g = d[name].astype(float)
            t = np.linspace(0, 1, 12)[:, None, None]
            for row, much in ((g[-1], 1.), (g[-2], .5)):    # darkest under its edge
                line = (row[None, :-1] * (1 - t) + row[None, 1:] * t).reshape(-1, 3)
                x, y = (np.clip(sheet(line[:, :2]) * size, 0, size - 1)).astype(int).T
                dark[y, x] = np.maximum(dark[y, x], much)
    near, far = blur(dark, size / 300), blur(dark, size / 110)
    shade = 1 - .55 * np.clip(near / max(near.max() * .5, 1e-6), 0, 1) * .6 - .55 * np.clip(far / max(far.max() * .6, 1e-6), 0, 1) * .4
    masks[..., 1] *= shade


def bow(at, out, up, wide, tails):
    """Two loops, a knot and two ends, as sheets of satin. out and up: the way it faces and the way it stands."""
    out = np.array(out) / np.linalg.norm(out)
    side = np.cross(up, out)
    side /= np.linalg.norm(side)
    up = np.cross(out, side)
    world = lambda x, y, z: np.asarray(at) + x[..., None] * side + y[..., None] * up + z[..., None] * out
    sheets = []
    t, w = np.meshgrid(np.linspace(0, 1, 15), np.linspace(-1, 1, 6))
    for sign in (1, -1):
        reach = (1 - np.cos(math.tau * t)) / 2
        tall = wide * (.13 + .27 * np.sin(np.pi * t) ** .8)
        crease = .10 * wide * np.cos(w * 5) * np.sin(np.pi * t) ** 2 * .35
        sheets.append((world(sign * wide * reach, w * tall - .10 * wide * reach ** 2, .16 * wide * np.sin(math.tau * t) + crease + .06 * wide), False, of_satin))
        s = (t[:, ::2] if tails else None)
        if tails:
            q = w[:, ::2]
            notch = .16 * wide * (1 - abs(q)) * (s > .95)
            sheets.append((world(sign * (.10 + .34 * s) * wide + q * .15 * wide * (.5 + .5 * s), -tails * s + notch, .02 * wide + .05 * wide * np.sin(s * 6 + sign)), False, of_satin))
    a, b = np.meshgrid(np.linspace(0, math.tau, 11), np.linspace(-1, 1, 5))
    sheets.append((world(.13 * wide * np.cos(a) * np.sqrt(1 - .6 * b ** 2), .16 * wide * b, .07 * wide + .10 * wide * np.sin(a)), False, of_satin))
    return sheets


def on_the_head(flesh, spec, bow=False):
    """Where a ray to the middle of the head meets hair. That comes later, so it is as thick here as its style is known to stand off."""
    skin = tree_of(flesh)
    if "grooms" in spec:    # a MetaHuman's, whose head is where it is: the middle as it was when their hair was measured
        p = places(flesh)
        top = p[:, 2].max()
        band = p[abs(p[:, 2] - top + .06) < .006, 1]
        middle = np.array((0, (band.min() + band.max()) / 2, top - .10))
        near = .001    # that is measured where most of the hair ends
        *over, behind = np.array(person.STANDS.get(spec["grooms"]["Hair"], (2,) * 5)) * .001
        thick = lambda way: behind if way[1] > .5 else np.interp(math.degrees(math.atan2(abs(way[0]), way[2])), (0, 26, 52, 78), over[::-1])
    else:
        import hair
        style = spec["hair"].get("hair") or {}
        known = getattr(hair, "STYLES", {}).get(style.get("style"), {})
        lift = .01 * (known["thick"][bow] if "thick" in known else known.get("lift", 0) * .55) * style.get("volume", 1)
        middle = np.array((0, person.EYES[1] + .098, person.EYES[2] + .025))
        near, thick = .004, lambda way: lift

    def meet(way):
        way = np.array(way, float) / np.linalg.norm(way)
        hit = skin.ray_cast(Vector(middle + way * .3), Vector(-way), .3)[0]
        return (np.array(hit) if hit else middle + way * .1) + way * (thick(way) + near), way
    return meet


def headdress(meet, left):
    """A band over the crown from ear to ear, and lace that stands up behind its front edge."""
    n = 14 * WAVES + 1
    turn = np.radians(np.linspace(-78, 78, n))
    spots, ways = zip(*(meet((math.sin(a), -.10, math.cos(a))) for a in turn))
    spots, ways = np.array(spots), np.array(ways)
    k = np.hanning(9) / np.hanning(9).sum()
    spots = np.stack([np.convolve(np.pad(c, 4, mode="edge"), k, "valid") for c in spots.T], 1)
    back = np.array((0, 1., 0))
    v = np.linspace(-.5, .5, 4)[:, None, None]
    band = spots[None] + back * .020 * v + ways[None] * (.0025 - .002 * (2 * v) ** 2)
    fade = np.clip((78 - abs(np.degrees(turn))) / 25, .25, 1)[None, :, None]    # lower towards the ears
    r = np.linspace(0, 1, 6)[:, None, None]
    wave = np.cos(np.arange(n) / WAVES * math.tau)[None, :, None]
    frill = spots[None] + back * (.004 + .012 * r + .004 * r * wave) + ways[None] * (.001 + .042 * r * fade)
    return [(band, False, of_satin), (frill, False, of_lace)]


def sew(spec, meta, skirt, left):
    """Everything of the sort that the person file asks for."""
    out, flesh = [], meta.flesh
    whole = lambda bone: lambda p: {bone: np.ones(len(p))}
    if spec.get("socks") and spec.get("lace"):
        high = spec["socks"]
        if "grooms" in spec:    # a MetaHuman's reach so high on their own leg, and here they stand as tall as the mannequin
            near = np.argsort(abs(meta.rest[:, 2] - high) + 9 * (meta.w[:, [n.startswith("calf") for n in meta.names]].sum(1) < .9))[:60]
            high = float(places(flesh)[near, 2].mean())
        out.append(sock_frills(flesh, high, left, spec.get("sock_ruffles", 1)))
    for where in spec.get("bows", ()):
        if where == "hair":
            at, way = on_the_head(flesh, spec, True)((0, 1, .30))
            out.append(made("hair_bow", bow(at, way, (0, -way[2], way[1]), .060, .095), whole("head"), left))
        else:
            at, way = skirt.edge(1 if where == "back" else -1)
            out.append(made(where + "_bow", bow(at, way, (0, 0, 1), .078 if where == "back" else .045, .20 if where == "back" else .08), whole("pelvis"), left))
    if spec.get("headdress"):
        out.append(made("headdress", headdress(on_the_head(flesh, spec), left), whole("head"), left))
    if out:
        print("TRIMS", ", ".join(f"{o.name} {sum(len(f.vertices) - 2 for f in o.data.polygons)} triangles" for o in out))
    return out

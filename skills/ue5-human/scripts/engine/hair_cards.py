"""The light version of what hair_grow.py grew: strips of a few triangles with strands painted on them, and the scalp painted under the hair.

Each strip stands for a bundle of real strands: it runs along their middle, is as wide as they are, and the picture on it was drawn from such bundles.
"""
import os

import bpy
import numpy as np

import hair_grow as grow
from paint import noise as noise2
from paint import save
from raster import blur, draw, noise, sample, spread

SHEET = (2048, 1024)    # wide, high: tiles side by side, roots at the top
TILES = 16
MOST = 19500    # triangles for hair and beard together
PLAN = dict(    # strips and pieces along each, by how the hair is worn, and tufts: hair that stands up would show nothing to who looks along it
    fall=(820, 9, 0), drawn=(1050, 8, 0), knot=(1200, 6, 0), across=(1200, 6, 0), back=(1150, 6, 0), curl=(900, 5, 2600), out=(800, 4, 3600), beard=(1000, 2, 0))
TUFT, ROWS = .015, 8    # metres from a tuft's middle to its edge; tufts one above the other on a tile
PAINTED = .75    # centimetres: hair shorter than this is only painted on the skin
unit = grow.unit


def dye(melanin, redness):
    """The colour of a head of hair in linear light: that of one hair by the measure of Blender's and Unreal's hair shaders (Chiang and others, 2016),
    made paler, because light goes through many hairs before it comes back."""
    much = -np.log(max(1 - np.clip(melanin, 0, 1), 1e-4))
    b, redness = .3, redness ** min(1, .7 + .6 * max(melanin - .55, 0))    # as the strands' own material has it, see tones() in unreal/open_build.py
    soak = much * (1 - redness) * np.array((.506, .841, 1.653)) + much * redness * np.array((.343, .733, 1.924))
    return .85 * np.exp(-(.62 + .22 * melanin ** 2) * np.sqrt(soak) * (5.969 - .215 * b + 2.532 * b ** 2 - 10.73 * b ** 3 + 5.574 * b ** 4 + .245 * b ** 5))


def bundles(X, many, g):
    """Which of `many` bundles each strand belongs to: what starts, runs and ends together."""
    n, m, _ = X.shape
    f = np.concatenate([X[:, 0] * 1.6, X[:, m // 3], X[:, 2 * m // 3], X[:, -1] * .8], 1).astype(np.float32)

    def nearest_(a, c):
        out = np.empty(len(a), int)
        cc = (c * c).sum(1)
        for i in range(0, len(a), 4000):
            out[i:i + 4000] = np.argmin(cc - 2 * a[i:i + 4000] @ c.T, 1)
        return out
    some = f[g.choice(n, min(n, 14 * many), replace=False)]
    c = some[g.choice(len(some), many, replace=False)]
    for _ in range(5):
        at = nearest_(some, c)
        k = np.bincount(at, minlength=many)
        new = np.stack([np.bincount(at, some[:, j], many) for j in range(f.shape[1])], 1) / np.maximum(k, 1)[:, None]
        c = np.where(k[:, None] > 0, new, c).astype(np.float32)
    return nearest_(f, c)


def strips(X, st, room, many, parts, g):
    """The middle line of each bundle, its way across, its outward side and half its width; and where each strand lies on its strip."""
    at = bundles(X, many, g)
    k = np.bincount(at, minlength=many)
    keep = np.nonzero(k >= 5)[0]
    new = np.full(many, -1)
    new[keep] = np.arange(len(keep))
    on = np.nonzero(new[at] >= 0)[0]
    at, k, X = new[at[on]], k[keep], X[on]
    n, m = len(keep), X.shape[1]
    mid = np.stack([np.bincount(at, X[:, i, j], n) / k for i in range(m) for j in range(3)], 1).reshape(n, m, 3)
    for _ in range(int(m / parts)):    # curls belong into the picture, not into the strip
        mid[:, 1:-1] = mid[:, 1:-1] * .5 + (mid[:, :-2] + mid[:, 2:]) * .25
    along = unit(np.gradient(mid, axis=1))
    length = np.linalg.norm(np.diff(mid, axis=1), axis=2).sum(1)
    # it begins before the first root and ends after the last tip
    before = ((X[:, :1] - mid[at][:, :1]) * along[at][:, :1]).sum(2)[:, 0]
    before = np.minimum(np.sqrt(np.bincount(at, before ** 2, n) / k) * 2., .012)
    after = length * .05
    whole = before + length + after
    true, way = mid, along
    _, up = room.at(mid[:, :1])    # back along the skin: hairs start upwards, and against that way lies the skull
    flat = mid[:, m // 6][:, None] - mid[:, :1]
    flat = unit(flat - (flat * up).sum(2, keepdims=True) * up)
    mid = grow.even(np.concatenate([mid[:, :1] - flat * before[:, None, None], mid, mid[:, -1:] + along[:, -1:] * after[:, None, None]], 1), m)
    mid = room.out(mid, .0016, 3)
    along = unit(np.gradient(mid, axis=1))
    far, out = room.at(mid)
    axis = mid - np.array((X[..., 0].mean(), room.lo[1] + .27, 0))
    axis[..., 2] = 0
    w = grow.ramp(far, .045, .02)[..., None]    # near the skin what faces away from it, else what faces away from the neck
    out = unit(out * w + unit(axis) * (1 - w))
    if st["way"] in ("curl", "out"):    # these stand up: they show their flat side to all round
        out = unit(np.cross(along, unit(g.normal(0, 1, (n, 1, 3)))))
    side = unit(np.cross(along, out))
    for _ in range(m // 3):
        side[:, 1:-1] = side[:, 1:-1] * .5 + (side[:, :-2] + side[:, 2:]) * .25
    lean = g.normal(0, .30, (n, 1, 1))
    side = unit(unit(side - (side * along).sum(2, keepdims=True) * along) * np.cos(lean) + out * np.sin(lean))
    off = X - true[at]
    x = (off * side[at]).sum(2)
    y = (before[at][:, None] + np.linspace(0, 1, m)[None] * length[at][:, None] + (off * way[at]).sum(2)) / whole[at][:, None]
    square = np.stack([np.bincount(at, x[:, i] ** 2, n) / k for i in range(m)], 1)
    half = np.sqrt(square) * 1.9
    for _ in range(3):
        half[:, 1:-1] = half[:, 1:-1] * .5 + (half[:, :-2] + half[:, 2:]) * .25
    half = np.clip(half, .0022, .017)
    return mid, side, unit(np.cross(side, along)), half, at, x / half[at], y, k, length, on


def picture(tiles, of, colour, white, g, sheet, tips=None):
    """Draws the strands of chosen bundles, each on a tile of its own: x across from -1 to 1, y from the root, 0 to 1, and how far it is dyed. tips: with which colour."""
    H, W = sheet.shape[:2]
    w = W // TILES
    rows = np.arange(H)
    pale = np.array((.72, .70, .66))
    for nth, (tile, (x, y, half, dyed)) in enumerate(zip(tiles, of)):
        light = np.interp(nth / max(len(of) - 1, 1), (0, .45, 1), (1.25, 1., .55))    # the full ones lie underneath, where it is dark
        for i in g.permutation(len(x)):
            down = y[i] - max(y[i][0], 0) * .9 * np.clip(1 - y[i] / .5, 0, 1)    # all start near the top, or a parting is bare
            yy = np.maximum.accumulate(np.clip(down, 0, 1.2)) * H
            yy = yy[0] + (yy - yy[0]) * (g.uniform(.74, 1) if g.random() < .35 else 1)
            line = np.interp(rows, yy + np.arange(len(yy)) * 1e-6, x[i], left=np.nan, right=np.nan)
            ok = np.nonzero(np.isfinite(line))[0]
            if len(ok) < 8:
                continue
            c = w / 2 + line[ok] * (w / 2 - 5)
            steep = np.sqrt(1 + np.clip(np.gradient(c), -4, 4) ** 2)
            left = (len(ok) - np.arange(len(ok))) / len(ok)
            thick = .78 * np.interp(left, (0, .35), (.45, 1)) * steep * g.uniform(.8, 1.25)
            tone = pale if g.random() < white else colour * g.uniform(.94, 1.07, 3)
            if tips is not None:
                tone = tone + (np.asarray(tips) - tone) * np.interp(ok, yy + np.arange(len(yy)) * 1e-6, dyed[i])[:, None]
            tone = tone * g.uniform(.45, 1.5) * light
            shade = (.42 + .58 * np.clip(np.arange(len(ok)) / (.20 * H), 0, 1))[:, None] * tone
            for dx in range(-3, 4):
                xi = np.floor(c).astype(int) + dx
                a = np.clip(thick + .5 - np.abs(xi + .5 - c), 0, 1)
                good = (a > 0) & (xi >= 2) & (xi < w - 2)
                r, q, a = ok[good], xi[good] + tile * w, a[good][:, None]
                old = sheet[r, q]
                total = a + old[:, 3:] * (1 - a)
                sheet[r, q, :3] = (shade[good] * a + old[:, :3] * old[:, 3:] * (1 - a)) / np.maximum(total, 1e-5)
                sheet[r, q, 3:] = total


def tufts(X, st, room, many, tiles, colour, white, g, sheet):
    """Hair that stands up, seen from outside: small squares at all depths, painted with the curls that lie there. Points and places on the sheet of each."""
    H, W = sheet.shape[:2]
    w, h = W // TILES, H // ROWS
    n, m, _ = X.shape
    fine = grow.even(X, 4 * m)

    def frame(i, t, tilt):
        c = X[i, t]
        out = unit(room.at(c)[1] + unit(X[i, -1] - X[i, 0]) * .5 + g.normal(0, tilt, (len(i), 3)))
        a = unit(np.cross(out, unit(g.normal(0, 1, (len(i), 3)))))
        return c, out, a, np.cross(out, a)
    pick = np.nonzero(np.linalg.norm(X[:, -1] - X[:, 0], axis=1) > .015)[0]
    for k in range(len(tiles) * ROWS):
        i = g.choice(pick, 1)
        c, out, a, b = (v[0] for v in frame(i, np.full(1, int(.75 * m)), 0))
        by = np.nonzero((np.abs(fine[:, 2 * m] - c) < .05).all(1))[0]    # only what is near it
        d = fine[by] - c
        x, y, z = d @ a / TUFT, d @ b / TUFT, d @ out
        see = np.abs(z) < .010
        much = np.maximum(see.sum(1), 1)
        there = np.hypot((x * see).sum(1) / much, (y * see).sum(1) / much) + g.normal(0, .10, len(by))
        see &= ((there < .50) & (much > m // 3))[:, None]    # whole hairs whose middle is near, so that the edge is theirs and not a circle
        own, at = np.nonzero(see)
        some = g.random(len(by)) < min(1, 150 / max(len(np.unique(own)), 1))
        own, at = own[some[own]], at[some[own]]
        order = np.argsort(z[own, at])
        own, at = own[order], at[order]
        px, py = (x[own, at] + 1) * w / 2, (y[own, at] + 1) * h / 2
        tone = np.where((g.random(len(by)) < white)[:, None], np.array((.72, .70, .66)), colour) * g.uniform(.65, 1.35, len(by))[:, None]
        light = np.interp(z[own, at], (-.009, .009), (.35, 1.15)) * np.interp(k % ROWS, (0, ROWS - 1), (.55, 1.1))
        tile = np.zeros((h, w, 4), np.float32)
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):    # the uppermost wins, because it comes last
            u, v = (px - .5 + dx).astype(int), (py - .5 + dy).astype(int)
            ok = (u > 1) & (v > 1) & (u < w - 2) & (v < h - 2)
            a_ = np.clip(1.25 - np.hypot(u + .5 - px, v + .5 - py), 0, 1)
            ok &= a_ > .3
            tile[v[ok], u[ok], :3] = (tone[own] * light[:, None])[ok]
            tile[v[ok], u[ok], 3] = np.maximum(tile[v[ok], u[ok], 3], a_[ok])
        sheet[k % ROWS * h:(k % ROWS + 1) * h, tiles[k // ROWS] * w:(tiles[k // ROWS] + 1) * w] = tile
    i = g.choice(pick, many)
    t = g.beta(1.6, 1.2, many) * .62 + .30
    c, out, a, b = frame(i, (t * (m - 1)).astype(int), .30)
    size = TUFT * g.uniform(.8, 1.15, many)[:, None]
    v = np.stack([c - (a + b) * size, c + (a - b) * size, c + (a + b) * size, c + (b - a) * size], 1)
    row = np.clip((t - .30) / .62 * ROWS + g.normal(0, .8, many), 0, ROWS - 1).astype(int)
    u0, v0 = g.choice(tiles, many) / TILES, 1 - (row + 1) / ROWS
    uv = np.stack([np.stack([u0 + x / TILES, v0 + y / ROWS], 1) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))], 1)
    away = unit(c - X[:, 0].mean(0))
    return v, np.repeat(unit(away + out * .35)[:, None], 4, 1), uv    # lit as one round head of hair, not each by itself


def mesh(name, mid, side, out, half, parts, tile, turned, more=None):
    """The strips as one mesh with normals that follow the whole head of hair, not each strip."""
    n, m, _ = mid.shape
    pick = np.maximum((np.linspace(0, 1, parts + 1) ** 1.35 * (m - 1)).round().astype(int), np.arange(parts + 1))    # shorter pieces near the skin, where it is round
    c, s, o, h = mid[:, pick], side[:, pick], out[:, pick], half[:, pick][..., None]
    v = np.stack([c - s * h, c + s * h], 2).reshape(-1, 3)
    normal = unit(np.stack([o - s * .5, o + s * .5], 2)).reshape(-1, 3)
    a = (np.arange(n)[:, None] * (parts + 1) + np.arange(parts)[None]).ravel() * 2
    faces = np.stack([a, a + 1, a + 3, a + 2], 1)
    down = 1 - pick / (m - 1)
    u = np.stack([tile, tile + 1], 1) / TILES
    u = np.where(turned[:, None], u[:, ::-1], u)
    uv = np.stack([np.repeat(u[:, None], parts + 1, 1), np.repeat(np.repeat(down[None, :, None], 2, 2), n, 0)], -1).reshape(-1, 2)
    uv = uv[faces.ravel()]
    if more:
        faces = np.concatenate([faces, np.arange(4 * len(more[0])).reshape(-1, 4) + len(v)])
        v, normal, uv = (np.concatenate([p, q.reshape(-1, q.shape[-1])]) for p, q in zip((v, normal, uv), more))
    me = bpy.data.meshes.new(name)
    me.from_pydata((v * 100).tolist(), [], faces.tolist())
    me.uv_layers.new(name="uv").data.foreach_set("uv", uv.astype(np.float32).ravel())
    me.shade_smooth()
    me.normals_split_custom_set_from_vertices(normal.tolist())
    me.materials.append(bpy.data.materials.get("cards") or bpy.data.materials.new("cards"))
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o, 2 * len(faces)


def scalp(out, who, head, grown, want, size=1024):
    """How much hair grows at every spot of the skin, to be painted under it: red on the face's sheet, green on that of the back of the head."""
    sheet = np.zeros((size, size, 3), np.float32)
    tile = head.tile[head.face]
    for t in (0, 1):
        T = np.nonzero(tile == t)[0]
        if not len(T):
            continue
        few = size // 2    # the edge of the hair is soft, so half the size will do for it
        at, on = draw((head.uv[T] * few).reshape(-1, 2).astype(np.float32), np.arange(3 * len(T)).reshape(-1, 3), (few, few), head.P[head.T[T]].reshape(-1, 3).astype(np.float32))
        q = spread(at, on, 4)[(on := spread(on[..., None].astype(np.float32), on, 4)[..., 0] > .5)].astype(float)
        much = np.zeros(len(q))
        for part, (X, more, st) in grown.items():
            if part == "brows":
                continue
            d = more["area"](q) + (noise(q, .009, 5, 3) - .5) * .006
            deep = {"stand": .92, "beard": .5 if st["top"] > PAINTED else .62}.get(st["way"], .95)
            much = np.maximum(much, grow.ramp(d, .001, .015 if part == "hair" else .018) * deep)
        one = np.zeros((few, few), np.float32)
        one[on] = np.clip(much, 0, 1)
        y, x = np.mgrid[0:size, 0:size]
        one = sample(one, (np.stack([x, y], -1) + .5) / size)[..., 0]
        sheet[..., t] = np.clip(one * (.88 + .24 * noise2(size, size, 3, 3, 2)), 0, 1)
    save(out, who + "_scalp", sheet)


def main(out, who, head, room, grown, want, about):
    scalp(out, who, head, grown, want)
    to = os.path.join(out, who + "_cards.png")
    if os.path.exists(to):
        os.remove(to)
    parts = {k: v for k, v in grown.items() if k != "brows" and v[2]["way"] in PLAN and max(v[2]["top"], v[2]["side"]) > PAINTED}
    for k in grown:
        about[k]["cards"] = 0
        colour = dye(want[k]["melanin"], want[k]["redness"])
        about[k]["scalp_colour"] = [round(float(c), 4) for c in .28 * (colour * (1 - want[k]["white"]) + .5 * want[k]["white"])]    # linear light, to paint the scalp with
    if not parts:
        return
    room.map = room.skin
    sheet = np.zeros((SHEET[1], SHEET[0], 4), np.float32)
    first, meshes = 0, {}
    for k, (X, more, st) in parts.items():
        g = np.random.default_rng(5)
        dyed = more.get("dyed", np.zeros(X.shape[:2]))
        if "joint" in more:    # tied hair turns at the knot, where no strip can follow: one lot of strips over the skull, one for the tail
            n, j = more["joint"]
            half = g.random(n) < .6
            with_dye = np.concatenate([X, dyed[..., None] * 1e-7], 2)    # as a fourth coordinate too small to count
            X = np.concatenate([grow.even(with_dye[:n][half][:, :j + 1], 24), grow.even(with_dye[:n][~half][:, j - 1:], 24)])
            X, dyed = X[..., :3], X[..., 3] * 1e7
        many, pieces, tuft = PLAN[st["way"]]
        tiles = (12 if k == "hair" else 4) if len(parts) > 1 else TILES
        if st.get("only"):
            many = many // 4
        more_ = None
        if tuft:
            tiles -= 4
            more_ = tufts(X, st, room, tuft, np.arange(4) + first + tiles, dye(want[k]["melanin"], want[k]["redness"]), want[k]["white"], g, sheet)
        mid, side, face, half, at, x, y, count, length, on = strips(X, st, room, many, pieces, g)
        dyed = dyed[on]
        n = len(mid)
        # the pictures come from full bundles; the sparse ones wear one of the thinner ones
        order = np.argsort(count / half.mean(1))
        order = order[length[order] > .5 * np.median(length)]
        chosen = order[(np.linspace(.25, .97, tiles) * (len(order) - 1)).astype(int)]
        red = np.bincount(at, dyed.mean(1), n) / count    # how far each strip is dyed
        plain, some = order[red[order] < .06], order[red[order] >= .06]
        apart = min(len(plain), len(some)) >= tiles    # some locks are dyed and others are not: each kind has pictures of its own
        if apart:
            many_plain = tiles // 2
            some = some[np.argsort(red[some])]
            chosen = np.concatenate([plain[(np.linspace(.25, .97, many_plain) * (len(plain) - 1)).astype(int)], some[(np.linspace(.04, .97, tiles - many_plain) * (len(some) - 1)).astype(int)]])
        shades = red[chosen]
        picture(range(first, first + tiles), [(x[at == c], y[at == c], half[c], dyed[at == c]) for c in chosen], dye(want[k]["melanin"], want[k]["redness"]), want[k]["white"], g, sheet, want[k].get("tips"))
        whole = length > (.22 if st["way"] in ("fall", "knot") else 0) * np.median(length)    # the short hairs at the edge are left to the painted scalp
        mid, side, face, half, count, length, red = (a[whole] for a in (mid, side, face, half, count, length, red))
        n = len(mid)
        rank = np.argsort(np.argsort(count / half.mean(1))) / n
        high = room.at(mid[:, mid.shape[1] // 3])[0]
        inner = 1 - np.argsort(np.argsort(high)) / n
        wear = np.clip((.35 * rank + .65 * inner) * tiles + g.normal(0, 1.8, n), 0, tiles - 1).astype(int)
        if apart:
            wear = np.where(red < .06, wear * many_plain // tiles, many_plain + np.argmin(np.abs(red[:, None] - shades[None, many_plain:]) + g.uniform(0, .04, (n, tiles - many_plain)), 1))
        wear = wear + first
        meshes[k] = mesh(k, mid, side, face, half, pieces, wear, g.random(n) < .5, more_)
        about[k]["cards"] = meshes[k][1]
        first += tiles + (4 if tuft else 0)
    total = sum(t for _, t in meshes.values())
    if total > MOST + 500:
        raise SystemExit(f"STOP: the cards have {total} triangles")
    # the colour goes on under the clear parts, or the edges would turn black
    solid = sheet[..., 3:]
    under, much = blur(sheet[..., :3] * solid, 6), blur(solid, 6)
    under = np.where(much > 1e-3, under / np.maximum(much, 1e-3), dye(*(want[next(iter(parts))][c] for c in ("melanin", "redness"))))
    colour = np.where(solid > .02, sheet[..., :3], under)
    colour = np.where(colour <= .0031308, colour * 12.92, 1.055 * np.clip(colour, 1e-6, 1) ** (1 / 2.4) - .055)
    save(out, who + "_cards", np.concatenate([colour, solid], 2)[::-1])
    bpy.context.scene.unit_settings.scale_length = .01
    for k, (o, tris) in meshes.items():
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        bpy.ops.export_scene.fbx(filepath=os.path.join(out, f"{who}_{k}_cards.fbx"), use_selection=True, object_types={"MESH"}, mesh_smooth_type="FACE", bake_anim=False)
    bpy.context.scene.unit_settings.scale_length = 1
    print(f"CARDS {total} triangles")

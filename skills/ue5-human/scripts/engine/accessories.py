"""Glasses, hats, bags, a lace headdress and bows, and a MetaHuman's socks: each becomes a mesh of its own on their bones, to be worn, left off or swapped alone.

person.py imports WARDROBE from here to check names; that needs no Blender. The build does:
blender -b -P accessories.py -- <assets folder> <out folder> <person file> [<bare body of the MetaHuman, .fbx>]
Without a bare body it is a person of the open route: body, head and eyes are then read from <who>.fbx and <who>_face.npz, which face.py wrote.
Writes <who>_<accessory>.fbx and its maps for each one, and <who>_accessories.json, what the materials need to know.
A bag is hung over the clothes if <who>_outfit.fbx is in the out folder already: run body.py first.
"""
import glob
import json
import math
import os
import re
import shutil
import sys

# Hair that stays under each hat: styles that stand off the skull less than the hat does, at the crown and at the band, measured on Epic's own hair (98 points in 100).
# Every other style comes through. Longer ones among them hang out below the hat, as they should.
FLAT = ("Hair_S_BuzzCut", "Hair_S_CoilBuzzCut", "Hair_S_BaldingStubble", "Hair_S_360Waves")
CLOSE = FLAT + ("Hair_S_Cornrows", "Hair_S_BrushCut", "Hair_M_TwistedBraids", "Hair_M_BobSlick")
ROOMY = CLOSE + ("Hair_S_HairLoss", "Hair_S_LowPonytail", "Hair_S_PulledBack", "Hair_M_BobBangs", "Hair_L_Straight", "Hair_L_StraightBangs")

# where: how it is fitted. off: metres a hat stands off the skull, all round. sit: how a hat made to go over hair is brought down to a head: its width and depth times so much, metres up, degrees back, degrees to its left. tris: at most so many. kind and colour: of its main material, see scripts/unreal/meta_accessories.py.
# Without a pack it is made here, and nobody has to be credited.
# where="hair": drawn for this kit and laid on their hair. The folder clothes/<its name> beside this file has piece.npz and its pictures; slots: kind and colour of each of its materials.
# grey: the picture is made colourless, so that `colour` alone dyes it. split: "clear" or "bright" parts of the picture are other materials, of the kind and colour in `other`.
WARDROBE = dict(
    glasses=dict(pack="glasses01", piece="spamrakuen_tbm_glasses_frames_01", where="nose", tris=3900, smooth=1, plain=True, lenses=True,
                 kind="plastic", colour=(.012, .010, .009), other=("glass", (1., 1., 1., .03))),
    wire_glasses=dict(pack="glasses01", piece="kwnet_at_optical_glasses", where="nose", tris=3900, plain=True, split="clear",
                      kind="metal", colour=(.30, .29, .28), other=("glass", (1., 1., 1., .03))),
    round_glasses=dict(pack="glasses02", piece="punkduck_glasses_modern_form", where="nose", tris=3900, plain=True, split="clear",
                       kind="plastic", colour=(.050, .022, .010), other=("glass", (1., 1., 1., .03))),
    sunglasses=dict(pack="glasses02", piece="elvs_ladies_sunglass1", where="nose", tris=3900, plain=True, split="clear",
                    kind="metal", colour=(.62, .46, .24), other=("tinted", (.006, .007, .006))),
    beanie=dict(pack="hats03", piece="mindfront_knitted_hat_01", where="skull", tris=3900, smooth=1, thick=.0035, off=.011, grey=True, kind="wool", colour=(.10, .12, .16), hair=CLOSE),
    cap=dict(where="skull", tris=3900, off=.011, sit=(1, 1, .002, 4, 0), thick=.0018, kind="cloth", colour=(.030, .045, .085), hair=ROOMY),
    flat_cap=dict(pack="hats03", piece="elvs_male_flat_cap1", where="skull", tris=3900, off=.011, sit=(.90, .90, -.003, 5, -13), kind="wool", colour=(.55, .50, .44), hair=ROOMY),
    trilby=dict(pack="hats03", piece="elvs_male_trilby_hat", where="skull", tris=3900, off=.011, sit=(.84, .84, -.026, 9, 0), grey=True, kind="felt", colour=(.115, .080, .055), hair=ROOMY),
    shoulder_bag=dict(pack="equipment03", piece="punkduck_handbag01", where="hip", tris=7900, split="bright", kind="leather", colour=(2.6, 1.15, .55), other=("metal", (.62, .58, .50))),
    lace_headdress=dict(where="hair", tris=8000, slots=dict(lace=("lace", (1., 1., 1.)), cord=("cloth", (.66, .58, .57)), satin=("satin", (.015, .0135, .014)))),
    side_bows=dict(where="hair", tris=5000, slots=dict(satin=("satin", (.015, .0135, .014)), lace=("lace", (1., 1., 1.)))),
)
MADE = dict(socks=dict(where="leg", kind="cloth"))    # made here, from their own legs. The person file has the words socks and socks_colour for them


def packs(names):
    """(pack, piece) of each: what to download and whom to credit."""
    return [(WARDROBE[n]["pack"], WARDROBE[n]["piece"]) for n in names if "pack" in WARDROBE.get(n, ())]


def chosen(path):
    """The accessories a person file names. A person file is Python and runs as code."""
    import numpy as np
    said = {"np": np, "EYES": np.array((0, -.1100, 1.6655))}
    with open(path, encoding="utf-8") as f:
        exec(compile(f.read(), path, "exec"), said)
    names = list(said.get("accessories") or ())
    for n in names:
        if n not in WARDROBE:
            raise SystemExit(f"STOP: accessories: {n!r} is not in the wardrobe. Choose from: {', '.join(WARDROBE)}")
    if len(set(names)) < len(names):
        raise SystemExit("STOP: accessories names one thing twice")
    for where, what in (("nose", "pair of glasses"), ("skull", "hat")):
        if sum(WARDROBE[n]["where"] == where for n in names) > 1:
            raise SystemExit(f"STOP: accessories: one {what} at a time")
    if said.get("socks") and "preset" in said:    # on the open route they are part of the clothes
        MADE["socks"].update(high=said["socks"], colour=tuple(said.get("socks_colour", (.6, .6, .58))))
        names.append("socks")
    return names


if __name__ == "__main__":
    import bmesh
    import bpy
    import numpy as np
    from mathutils import Matrix, Vector
    from mathutils.bvhtree import BVHTree

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import hair
    import metahuman
    import person
    import trims
    import wear
    from mesh import alone, export, limit, part, pieces, places, put

    FOLDER, OUT, FILE, *BARE = sys.argv[sys.argv.index("--") + 1:]
    SKIN = .0010    # metres that glasses stay off the skin
    turned = lambda p: np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1) / 10    # MakeHuman's decimetres, Y up, to metres, Z up, facing -Y


def base_body():
    """MakeHuman's own body, as every piece was made for: all its points, the points of its skin, and the middle between its eyes."""
    path = os.path.join(FOLDER, "blender", "extensions", "*", "mpfb", "data", "3dobjs", "base.obj")
    p, groups, now = [], {}, None
    with open(sorted(glob.glob(path))[0]) as f:
        for line in f:
            if line.startswith("v "):
                p.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("g "):
                now = groups.setdefault(line[2:].strip(), set())
            elif line.startswith("f "):
                now.update(int(c.split("/")[0]) - 1 for c in line.split()[1:])
    p = np.array(p)
    at = lambda g: turned(p[sorted(groups[g])])
    return p, at("body"), np.stack([at("joint-l-eye").mean(0), at("joint-r-eye").mean(0)])


def piece(what, base):
    """A piece of a pack where it sits on MakeHuman's body: an object in metres."""
    folder = os.path.join(FOLDER, "packs", what["pack"], "clothes", what["piece"])
    rows, scale, name = [], {}, None
    with open(sorted(glob.glob(os.path.join(folder, "*.mhclo")))[0], encoding="utf-8", errors="ignore") as f:
        inside = False
        for line in f:
            s = line.split()
            if not s or s[0].startswith("#"):
                continue
            if s[0] == "obj_file":
                name = line.split(None, 1)[1].strip()
            elif s[0][1:] == "_scale":
                axis = "xyz".index(s[0][0])
                scale[axis] = abs(base[int(s[1]), axis] - base[int(s[2]), axis]) / float(s[3])
            elif s[0] == "verts":
                inside = True
            elif inside and re.fullmatch(r"\d+", s[0]):
                rows.append([float(x) for x in s] if len(s) > 1 else [float(s[0])] * 3 + [1, 0, 0, 0, 0, 0])
            elif inside:
                break
    r = np.array(rows)
    on = r[:, :3].astype(int)
    p = (base[on] * r[:, 3:6, None]).sum(1) + r[:, 6:9] * [scale.get(k, 1) for k in range(3)]
    was = set(bpy.data.objects)
    file = next(f for f in glob.glob(os.path.join(folder, "*.obj")) if os.path.basename(f).lower() == name.lower())
    bpy.ops.wm.obj_import(filepath=file, forward_axis="Y", up_axis="Z")    # as it lies in the file
    o = (set(bpy.data.objects) - was).pop()
    if len(o.data.vertices) != len(p):
        raise SystemExit(f"STOP: {what['piece']} has {len(o.data.vertices)} points, but is fitted by {len(p)}")
    put(o, turned(p))
    o.matrix_world = Matrix()
    maps = {}
    with open(sorted(glob.glob(os.path.join(folder, "*.mhmat")))[0], encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = re.match(r"\s*(diffuse|normalmap)Texture\s+(.+?)\s*$", line)
            if m and os.path.exists(os.path.join(folder, os.path.basename(m[2]))):
                maps[m[1]] = os.path.join(folder, os.path.basename(m[2]))
    return o, maps


def edit(o, how):
    bm = bmesh.new()
    bm.from_mesh(o.data)
    how(bm)
    bm.to_mesh(o.data)
    bm.free()
    o.data.update()


def crease(bm):
    layer = bm.edges.layers.float.get("crease_edge") or bm.edges.layers.float.new("crease_edge")
    for f in bm.faces:
        if abs(f.normal.y) > .8 and min(v.co.y for v in f.verts) > min(v.co.y for v in bm.verts) + .005:
            for e in f.edges:
                e[layer] = 1


def modified(o, kind, **props):
    m = o.modifiers.new("m", kind)
    for k, v in props.items():
        setattr(m, k, v)
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.modifier_apply(modifier=m.name)


def count(o):
    return sum(len(f.vertices) - 2 for f in o.data.polygons)


def small_first(o):
    """Screws and hinges that nobody sees take most of the triangles of some pieces: they are thinned alone, so that the rims keep theirs."""
    bm = bmesh.new()
    bm.from_mesh(o.data)
    small = np.zeros(len(bm.verts), bool)
    for i in pieces(bm):
        if max(np.ptp([v.co for v in i], 0)) < .025:
            small[[v.index for v in i]] = True
    bm.free()
    if not small.any() or small.all():
        return o
    name = o.name
    a, b = part(o, small, name + "_small"), part(o, ~small, name + "_large")
    bpy.data.objects.remove(o)
    modified(a, "DECIMATE", ratio=min(1, 900 / count(a)))
    alone(a, b)
    bpy.ops.object.join()
    b.name = b.data.name = name
    return b


# --- pictures --------------------------------------------------------------------------------------------------------------------------

def picture(path):
    """(height, width, 4), from below up, as Blender holds it."""
    i = bpy.data.images.load(path, check_existing=False)
    i.colorspace_settings.name = "Non-Color"
    w, h = i.size
    if max(w, h) > 2048:
        i.scale(w * 2048 // max(w, h), h * 2048 // max(w, h))
        w, h = i.size
    a = np.empty(w * h * 4, np.float32)
    i.pixels.foreach_get(a)
    bpy.data.images.remove(i)
    return a.reshape(h, w, 4)


def keep_picture(a, name):
    i = bpy.data.images.new(name, a.shape[1], a.shape[0], alpha=False)
    i.colorspace_settings.name = "Non-Color"
    a = np.concatenate([a[..., :3], np.ones_like(a[..., :1])], 2)
    i.pixels.foreach_set(a.astype(np.float32).ravel())
    i.filepath_raw, i.file_format = os.path.join(OUT, name + ".png"), "PNG"
    i.save()
    bpy.data.images.remove(i)
    return name


def greyed(a):
    g = a[..., :3].max(2)
    g = g / max(np.percentile(g, 60), .02) * .72
    return np.concatenate([np.repeat(np.clip(g, 0, 1)[..., None], 3, 2), a[..., 3:]], 2)


# --- the head ----------------------------------------------------------------------------------------------------------------------------

def skull(p, eyes):
    """What a hat has to go round: half its width, its forehead, its back and its crown, taken over the ears, from the skin of a head."""
    mid = eyes.mean(0)
    near = p[(np.abs(p[:, 0]) < .12) & (p[:, 2] > mid[2]) & (np.abs(p[:, 1] - mid[1]) < .26)]
    top = near[:, 2].max()
    band = near[np.abs(near[:, 2] - (mid[2] + .42 * (top - mid[2]))) < .006]
    return dict(wide=np.abs(band[:, 0]).max(), front=band[:, 1].min(), back=band[:, 1].max(), eye=mid[2], top=top)


def hat(o, what, here, there, skin):
    """As it sits on MakeHuman's head, so it sits on this one, and off the skull all round by as much as is asked."""
    p, off = places(o).astype(float), what["off"]
    p[:, 0] *= (there["wide"] + off) / here["wide"]
    a, b = there["front"] - off, there["back"] + off
    p[:, 1] = a + (p[:, 1] - here["front"]) * (b - a) / (here["back"] - here["front"])
    p[:, 2] = there["eye"] + (p[:, 2] - here["eye"]) * (there["top"] + off - there["eye"]) / (here["top"] - here["eye"])
    mid = Vector((0, (a + b) / 2, there["eye"] + .4 * (there["top"] - there["eye"])))
    wide, deep, up, tilt, turn = what.get("sit", (1, 1, 0, 0, 0))
    p = (p - np.array(mid)) * (wide, deep, (wide + deep) / 2) @ np.array(Matrix.Rotation(math.radians(turn), 3, "Z") @ Matrix.Rotation(-math.radians(tilt), 3, "X")).T + np.array(mid) + (0, 0, up)

    faces = [tuple(f.vertices) for f in o.data.polygons]

    def lacking(p):
        """How far the outside of the hat would have to go out, away from the middle of the head. A lining may lie in the head: nobody sees it."""
        out, own = np.zeros(len(p)), BVHTree.FromPolygons(p.tolist(), faces)
        for i, v in enumerate(p):
            d = Vector(v) - mid
            if d.z > -.01:
                hit, shell = skin.ray_cast(mid, d.normalized())[0], own.ray_cast(mid + d.normalized() * .5, -d)[0]
                out[i] = max(0, (hit - mid).length + off * .6 - max(d.length, (shell - mid).length if shell else 0)) if hit else 0
        return out
    for _ in range(12):    # a hat keeps its shape: it is moved up and widened as a whole, until the head fits in
        need = lacking(p)
        if need.max() < .0008:
            break
        i = int(need.argmax())
        d = Vector(p[i]) - mid
        if d.normalized().z > .6:
            p[:, 2] += need[i]
        else:
            r = math.hypot(d.x, d.y)
            p[:, :2] = np.array(mid)[:2] + (p[:, :2] - np.array(mid)[:2]) * (1 + need[i] / max(r, .06))
    own, room = BVHTree.FromPolygons(p.tolist(), faces), {"crown": [], "band": []}
    for up in range(15, 90, 6):
        for a in range(0, 360, 12):
            d = Vector((math.cos(math.radians(a)) * math.cos(math.radians(up)), math.sin(math.radians(a)) * math.cos(math.radians(up)), math.sin(math.radians(up))))
            on, shell = skin.ray_cast(mid, d)[0], own.ray_cast(mid + d * .5, -d)[0]
            if on and shell:
                room["crown" if up > 45 else "band"].append(((shell - mid).length - (on - mid).length) * 1000)
    print("ACCESSORY room for hair, in mm:", {k: [round(float(np.percentile(v, q)), 1) for q in (5, 50)] for k, v in room.items() if v})
    print("ACCESSORY the skull comes through it by at most", round(float(lacking(p).max() * 1000), 1), "mm of what was asked")
    put(o, p)


def cap(at, round_=60, up=14, wide=26, deep=8):
    """A baseball cap round a skull, six panels and a peak. The picture has the panels in its lower part and the peak above. hat() then puts it on."""
    tall, half = at["top"] - at["eye"], (at["back"] - at["front"]) / 2
    middle, low = (at["back"] + at["front"]) / 2, at["eye"] + .33 * tall
    grown = .015 if BARE else .008    # room for Epic's hair, which stays as it stands; hair.py presses its own down

    def crown(a, t):
        """a: round the head from the forehead, t: from the band (0) to the button (1)."""
        ahead = max(0, math.cos(a))
        edge = low - .040 * (1 - math.cos(a)) / 2
        lean = math.cos(t * math.pi / 2) ** (.86 - .30 * ahead ** 2)    # the front panels stand up
        return ((at["wide"] + grown) * math.sin(a) * lean, middle - (half + grown) * math.cos(a) * lean, edge + (at["top"] + grown - edge) * math.sin(t * math.pi / 2) ** .92)

    def peak(u, v):
        a = u * 1.05
        x, y, z = crown(a, 0)
        out = v * (1 - abs(u) ** 2.6) ** .55    # nothing at its corners, so that it runs into the band
        return x * (1 - .05 * out), y - .074 * out, z + .001 - out * (.007 + .030 * u * u)
    bm = bmesh.new()
    uv = bm.loops.layers.uv.verify()

    def sheet(rows, places_, closed):
        v = [[bm.verts.new(x) for x in r] for r in rows]
        for i in range(len(v) - 1):
            many = len(v[i])
            for j in range(many if closed else many - 1):
                k = (j + 1) % many
                f = bm.faces.new((v[i][j], v[i][k], v[i + 1][k], v[i + 1][j]))
                for l, (a, b) in zip(f.loops, ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j))):
                    l[uv].uv = places_(a, b)
        return v
    dome = sheet([[crown(math.tau * j / round_, i / up * .985) for j in range(round_)] for i in range(up + 1)], lambda a, b: (b / round_, .60 * a / up), True)
    f = bm.faces.new(dome[-1])
    for l in f.loops:
        l[uv].uv = (.5, .59)
    sheet([[peak(2 * j / wide - 1, i / deep) for j in range(wide + 1)] for i in range(deep + 1)], lambda a, b: (b / wide, .64 + .34 * a / deep), False)
    top = np.array(crown(0, 1)) * (0, 0, 1) + (0, middle, .0005)
    sheet([[tuple(top + (.008 * math.cos(q) * math.sin(math.tau * j / 14), .008 * math.cos(q) * math.cos(math.tau * j / 14), .0045 * math.sin(q))) for j in range(14)] for q in (0, .6, 1.1, 1.45)], lambda a, b: (.5 + .01 * b / 14, .55 + .01 * a), True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if sum(f.normal.dot(f.calc_center_median() - Vector((0, middle, low))) for f in dome[2][0].link_faces) < 0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    m = bpy.data.meshes.new("cap")
    bm.to_mesh(m)
    bm.free()
    o = bpy.data.objects.new("cap", m)
    bpy.context.scene.collection.objects.link(o)
    return o


def panels(name, size=1024):
    """The cap's picture: twill, a seam between every two panels with stitches beside it, and rows of stitches on the peak."""
    y, x = (np.mgrid[:size, :size] + .5) / size
    twill = np.sin((x * 3 + y) * size / 4 * math.tau / 2)
    high = .12 * twill
    dark = np.ones((size, size))
    dome = y < .62
    seam = np.where(dome, np.abs(x * 6 - np.round(x * 6)) / 6, 1)    # one of them in the middle of the forehead
    high -= 1.5 * np.exp(-(seam / .0016) ** 2)
    dark -= .35 * np.exp(-(seam / .0016) ** 2)
    dashes = lambda t: (np.sin(t * size / 9 * math.tau / 2) > -.35).astype(float)
    row = np.exp(-((seam - .0062) / .0011) ** 2) * dashes(y)
    band = np.where(dome, np.exp(-((y - .055) / .0016) ** 2) * dashes(x * 2), 0)
    rows = np.where(y > .64, sum(np.exp(-((y - .64 - .34 * k) / .0018) ** 2) for k in (.18, .34, .50, .66, .82, .95)) * dashes(x), 0)
    stitch = np.clip(row + band + rows, 0, 1)
    high += .9 * stitch
    dark = dark * (1 + .16 * stitch) * (1 + .035 * twill)
    n = np.stack([np.roll(high, 1, 1) - np.roll(high, -1, 1), np.roll(high, 1, 0) - np.roll(high, -1, 0), np.full((size, size), 1.6)], 2)
    n = n / np.linalg.norm(n, axis=2, keepdims=True) * .5 + .5
    return dict(colour=keep_picture(np.repeat(np.clip(.72 * dark, 0, 1)[..., None], 3, 2), name + "_colour"), normal=keep_picture(n, name + "_normal"))


def on_hair(n, name, meet, falls=0., off=0.):
    """A piece that lies on hair, drawn on Mars: band by band from ear to ear it goes as far out as this head and this hair do. falls: how much wider, in metres, the hair gets below the ears. off: metres more that the piece stays off it. Returns the object and what Unreal has to know of its slots."""
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "clothes", n)
    with np.load(os.path.join(folder, "piece.npz")) as f:
        d = {k: f[k] for k in f.files}
    p, turn, was = d["points"].astype(float), d["turn"], d["on"].astype(float)
    now = np.array([meet((math.sin(a), 0, math.cos(a)))[0] + off * np.array((math.sin(a), 0, math.cos(a))) for a in turn])
    move = now - was
    for _ in range(2):    # over an ear or a dent in the skull, not into it
        move[1:-1] = (move[:-2] + 2 * move[1:-1] + move[2:]) / 4
    middle = was[[0, -1]].mean(0) - (0, 0, abs(was[0, 0]) / math.tan(abs(turn[0])))
    a = np.arctan2(p[:, 0] - middle[0], p[:, 2] - middle[2])
    a = np.where(np.abs(p[:, 0]) < .005, 0, a)    # right below the crown, left and right would jump
    p += np.stack([np.interp(a, turn, move[:, k]) for k in range(3)], 1)
    p[:, 0] += np.sign(p[:, 0]) * falls * np.clip((middle[2] + move[0, 2] - p[:, 2]) / .06 + .4, 0, 1)
    me = bpy.data.meshes.new(name)
    me.from_pydata(p.tolist(), [], d["faces"].tolist())
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", d["uv"].ravel())
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    slots = {}
    for s in d["slots"].tolist():
        me.materials.append(bpy.data.materials.get(s) or bpy.data.materials.new(s))
        kind, colour = WARDROBE[n]["slots"][s]
        maps = {k: f"{name}_{s}_{k}" for k in ("colour", "normal") if os.path.exists(os.path.join(folder, f"{s}_{k}.png"))}
        for k, file in maps.items():
            shutil.copyfile(os.path.join(folder, f"{s}_{k}.png"), os.path.join(OUT, file + ".png"))
        slots[s] = dict(kind=kind, colour=colour, maps=maps)
    me.polygons.foreach_set("material_index", d["slot"].astype(np.int32))
    print("ACCESSORY on hair: moved by", (np.linalg.norm(move, axis=1)[[0, len(turn) // 2, -1]] * 1000).round(1).tolist(), "mm at the right, the crown and the left")
    return o, slots


def glasses(o, what, here_eyes, eyes, body, skin):
    """On the bridge of this nose and over these ears."""
    p = places(o).astype(float)
    mid = eyes.mean(0)
    ray = lambda v, d: skin.ray_cast(Vector(v), Vector(d))[0]
    temple = min(ray((0, mid[1] + .045, mid[2] + .005), (s, 0, 0)).x * s for s in (1, -1))
    apart = np.linalg.norm(eyes[0] - eyes[1]) / np.linalg.norm(here_eyes[0] - here_eyes[1])
    front = p[:, 1] < p[:, 1].min() + .018
    k = np.clip((temple + .004) / np.abs(p[front, 0]).max(), apart * .94, apart * 1.10)
    centre = (p[front].max(0) + p[front].min(0)) / 2
    p = (p - (0, p[:, 1].min(), centre[2])) * k
    p[:, 2] += mid[2] - .002    # one looks through a little above the middle
    # Back until it rests on the nose, or stands before the lashes.
    back = min(hit.y - v[1] for v in p[front] if (hit := ray((v[0], mid[1] - .3, v[2]), (0, 1, 0))))
    p[:, 1] += back - SKIN
    ends = p[:, 1].min() + .014
    for s in (1, -1):
        arm = (p[:, 0] * s > .8 * np.abs(p[front, 0]).max()) & (p[:, 1] > ends)
        # Where the ear leaves the head: the arm lies in the fold there.
        near = body[(body[:, 0] * s > temple - .004) & (np.abs(body[:, 2] - mid[2]) < .05) & (body[:, 1] > mid[1] + .05)]
        inside = np.array([h.x * s if (h := ray((0, v[1], v[2]), (s, 0, 0))) else 9 for v in near])
        ear = near[near[:, 0] * s > inside + .005]    # what stands off the head right there: a head may be wider behind than at the temple
        if len(ear) < 20:
            raise SystemExit("STOP: found no ear to hang glasses on")
        top = ear[ear[:, 2].argmax()]
        rest_y = top[1] + .002
        begins = ear[:, 1].min() - .003

        def side(y, z):
            """How wide the head is there. From outside, for the eyes lie within; but from within beside the ear, which is no part of it."""
            h = ray((s * .2, y, z), (-s, 0, 0)) if y < begins else ray((0, y, z), (s, 0, 0))
            return h.x * s if h else 0
        falls = [ray((s * (side(rest_y, top[2] + .004) + x), rest_y, top[2] + .03), (0, 0, -1)) for x in (.001, .002, .003, .004, .006)]
        folds = [h.z for h in falls if h and abs(h.z - top[2]) < .012]    # one that misses the ear falls to the shoulder
        rest_z = (min(min(folds), top[2]) if folds else top[2] - .004) + .0005
        q = p[arm]
        slices = np.linspace(q[:, 1].min(), q[:, 1].max(), 40)
        line = np.array([[q[near, 2].min(), (q[near, 0] * s).min()] if (near := np.abs(q[:, 1] - y) < .006).any() else [np.nan] * 2 for y in slices])
        line = np.stack([np.interp(slices, slices[~np.isnan(c)], c[~np.isnan(c)]) for c in line.T], 1)    # its lower and its inner side
        drop = np.nonzero(line[:, 0] < np.median(line[:20, 0]) - .004)[0]
        bend = slices[drop[drop > 15][0]] if (drop > 15).any() else slices[-1] - .035
        low = np.interp(bend, slices, line[:, 0])
        t = np.clip((q[:, 1] - ends) / (bend - ends), 0, 1)
        new = q.copy()
        new[:, 1] = np.where(q[:, 1] < bend, ends + (q[:, 1] - ends) * (rest_y - ends) / (bend - ends), q[:, 1] + rest_y - bend)
        new[:, 2] += t * (rest_z - low)
        ys = np.interp(slices, [ends, bend, bend + 1], [ends, rest_y, rest_y + 1])
        lows = line[:, 0] + np.clip((slices - ends) / (bend - ends), 0, 1) * (rest_z - low)
        want = np.array([max(side(y, z + h) for h in (0, .003, .006)) for y, z in zip(ys, lows)]) + SKIN - line[:, 1]    # outward, to lie on the head
        far = np.clip((slices - ends) / .03, 0, 1)
        want = np.where(want > 0, want, want * far)    # near the hinge it may stand off, further back it lies on
        want[slices > bend] = np.minimum(want[slices > bend], want[np.argmin(np.abs(slices - bend))] + .002)
        for _ in range(4):
            want[1:-1] = np.maximum(want[1:-1], (want[:-2] + want[2:]) / 2)
        new[:, 0] += s * np.interp(q[:, 1], slices, want) * np.clip((q[:, 1] - ends) / .012, 0, 1)
        p[arm] = new
        print(f"ACCESSORY arm: ear at {rest_y:.3f}, {rest_z:.3f}, moved out by {want.max() * 1000:.1f} mm at most and in by {-want.min() * 1000:.1f}")
    print(f"ACCESSORY glasses: {k:.3f} times as big, {2000 * np.abs(p[front, 0]).max():.0f} mm wide")
    put(o, p)


def lenses(o):
    """Two panes for a frame that has none: from the middle of each opening out to the frame."""
    p = places(o)
    tree = BVHTree.FromPolygons(p.tolist(), [tuple(f.vertices) for f in o.data.polygons])
    front = p[p[:, 1] < p[:, 1].min() + .012]
    wide, y, z = np.abs(front[:, 0]).max(), None, (front[:, 2].max() + front[:, 2].min()) / 2
    panes = []
    for s in (1, -1):
        middle = Vector((s * wide * .52, 0, z))
        across = front[(front[:, 0] * s > wide * .3) & (front[:, 0] * s < wide * .75)]
        y = float(np.median(across[:, 1]))
        ring = []
        for a in np.arange(0, math.tau, math.tau / 48):
            d = Vector((math.cos(a), 0, math.sin(a)))
            hits = [h for dy in (-.002, -.001, 0, .001, .002, .003) if (h := tree.ray_cast(Vector((middle.x, y + dy, z)), d, .05)[0])]
            if hits:
                h = min(hits, key=lambda h: (Vector((h.x, 0, h.z)) - Vector((middle.x, 0, z))).length)
                ring.append(h + d * .0006)
        panes.append((Vector((middle.x, y, z)), ring))

    def add(bm):
        layer = bm.faces.layers.int.get("other") or bm.faces.layers.int.new("other")
        for c, ring in panes:
            v = [bm.verts.new(x) for x in ring]
            m = bm.verts.new((c.x, sum(x.y for x in ring) / len(ring) - .0008, c.z))    # they bulge a little
            for a, b in zip(v, v[1:] + v[:1]):
                f = bm.faces.new((m, a, b))
                f[layer] = 1
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    edit(o, add)


# --- a bag -----------------------------------------------------------------------------------------------------------------------------

def hull(p):
    """The convex outline of points in a plane, anticlockwise."""
    p = sorted(set(map(tuple, p)))
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def half(p):
        out = []
        for v in p:
            while len(out) > 1 and cross(out[-2], out[-1], v) <= 0:
                out.pop()
            out.append(v)
        return out[:-1]
    return np.array(half(p) + half(p[::-1]))


def bag(o, s, worn):
    """At the right hip, its strap over the left shoulder. Returns the weights of its points: the bag goes with the pelvis, the strap with what it lies on."""

    def take_strap_off(bm):
        ps = pieces(bm)
        low = min(v.co.z for v in bm.verts)
        for i in ps:
            z = [v.co.z for v in i]
            if max(z) - low > .27:    # the strap and what is on it
                bmesh.ops.delete(bm, geom=list(i), context="VERTS")
    edit(o, take_strap_off)
    p = places(o).astype(float)
    at = wear.joints(s.rig)
    trunk = np.isin(np.array(s.names)[s.w.argmax(1)], [n for n in s.names if re.match(r"(pelvis|spine|clavicle|neck_01)", n)])
    legs = np.isin(np.array(s.names)[s.w.argmax(1)], [n for n in s.names if re.match(r"(pelvis|spine|thigh)", n)])
    size = at["head"].z / 1.54
    centre = (p.max(0) + p.min(0)) / 2
    p = (p - centre) * .84 * size    # as it comes it is made for a laptop
    p[:, 2] += at["pelvis"].z - .02 - p[:, 2].max() * .35
    p[:, 1] += at["pelvis"].y + .035
    solid = np.concatenate([s.rest[legs], worn]) if len(worn) else s.rest[legs]
    beside = solid[(solid[:, 0] < 0) & (np.abs(solid[:, 2] - p[:, 2].mean()) < .11 * size) & (np.abs(solid[:, 1] - p[:, 1].mean()) < .12) & (solid[:, 0] > -.30)]
    p[:, 0] += beside[:, 0].min() - .004 - p[:, 0].max()
    put(o, p)
    rings = []

    def find(bm):
        """The two rings: small loose parts, the furthest up before and behind."""
        small = [np.array([v.co for v in i]) for i in pieces(bm) if 24 <= len(i) <= 40]
        rings.extend((c.min(0) + c.max(0)) / 2 for c in small)
    edit(o, find)
    high = [r for r in rings if r[2] > p[:, 2].max() - .05 * size]
    ends = [min(high, key=lambda r: r[1]), max(high, key=lambda r: r[1])]
    # The strap lies as a string would that is pulled tight round the trunk, in the plane through both rings and the shoulder.
    ring = (ends[0] + ends[1]) / 2
    x = at["neck_01"].x + .58 * at["upperarm_l"].x
    above = s.rest[trunk & (np.abs(s.rest[:, 0] - x) < .012)]
    shoulder = above[above[:, 2].argmax()]
    up = np.array((shoulder[0] - ring[0], 0, shoulder[2] - ring[2]))
    up /= np.linalg.norm(up)
    across = np.cross((0, 1, 0), up)    # out of that plane
    solid = np.concatenate([s.rest[trunk], worn]) if len(worn) else s.rest[trunk]
    arms = [at["upperarm" + t] for t in ("_l", "_r")]
    solid = solid[(np.abs((solid - ring) @ across) < .016) & (solid[:, 0] < arms[0].x + .01) & ((solid - ring) @ up > .02)]
    flat = np.stack([solid[:, 1], (solid - ring) @ up], 1)
    middle = np.array((flat[:, 0].mean(), flat[:, 1].mean()))
    out = flat - middle
    flat = flat + out / np.linalg.norm(out, axis=1, keepdims=True) * .004
    path = hull(np.concatenate([flat, [(e[1], (e - ring) @ up) for e in ends]]))
    start = np.argmin(np.linalg.norm(path - (ends[0][1], (ends[0] - ring) @ up), axis=1))
    path = np.roll(path, -start, 0)
    stop = np.argmin(np.linalg.norm(path - (ends[1][1], (ends[1] - ring) @ up), axis=1))
    path = path[:stop + 1] if path[1:stop, 1].max(initial=-1) > .2 else np.concatenate([path[:1], path[stop:][::-1]])
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    n = 96
    t = np.linspace(0, far[-1], n)
    line = np.stack([np.interp(t, far, path[:, j]) for j in (0, 1)], 1)
    for _ in range(3):
        line[1:-1] = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
    line3 = ring + line[:, 1:] * up + line[:, :1] * (0, 1, 0) - np.array((0, ring[1], 0))
    ahead = np.gradient(line3, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    outward = np.cross(ahead, across)
    outward *= np.sign((outward * (line3 - line3.mean(0))).sum(1).mean())
    skin = BVHTree.FromPolygons(s.rest.tolist(), [tuple(f.vertices) for f in s.body.data.polygons])
    lean = np.array([np.array(skin.find_nearest(Vector(v))[1]) for v in line3])    # it lies flat on the shoulder, and hangs flat below it
    lean -= (lean * ahead).sum(1)[:, None] * ahead
    much = np.clip((line[:, 1] - .25) / .15, 0, 1)[:, None]
    for _ in range(10):
        lean[1:-1] = (lean[:-2] + 2 * lean[1:-1] + lean[2:]) / 4
    outward = outward * (1 - much) + lean * much
    outward /= np.linalg.norm(outward, axis=1, keepdims=True)
    beside = np.cross(ahead, outward)
    half, thick = .015, .0028
    rows = np.stack([line3 + beside * a * half + outward * b * thick for a, b in ((-1, 0), (-1, 1), (1, 1), (1, 0))], 1)

    def add(bm):
        uv = bm.loops.layers.uv.verify()
        v = [[bm.verts.new(x) for x in r] for r in rows]
        for i in range(n - 1):
            for j in range(4):
                k = (j + 1) % 4
                f = bm.faces.new((v[i][j], v[i + 1][j], v[i + 1][k], v[i][k]))
                side = {0: (.876, .880), 1: (.880, .990), 2: (.990, .994), 3: (.880, .990)}[j]
                for l, (a, b) in zip(f.loops, ((i, 0), (i + 1, 0), (i + 1, 1), (i, 1))):
                    l[uv].uv = (side[b], .16 + .82 * a / (n - 1))
        strap = [f for f in bm.faces if f.verts[0] in {x for r in v for x in r}]
        bmesh.ops.recalc_face_normals(bm, faces=strap)
    first = len(p)
    edit(o, add)
    w = np.zeros((first + n * 4, len(s.names)), np.float32)
    pelvis = s.names.index("pelvis")
    w[:first, pelvis] = 1
    who = np.nonzero(trunk)[0]
    near = wear.tree(s.rest[who])
    lie = np.zeros((n, len(s.names)), np.float32)
    for i, v in enumerate(line3):
        found = near.find_n(v, 24)
        a = 1 / (np.array([x[2] for x in found]) + .01)
        lie[i] = (a[:, None] * s.w[who[[x[1] for x in found]]]).sum(0) / a.sum()
    for _ in range(12):
        lie[1:-1] = (lie[:-2] + 2 * lie[1:-1] + lie[2:]) / 4
    loose = np.clip(np.minimum(t, far[-1] - t) / .22, 0, 1)[:, None]
    lie *= loose
    lie[:, pelvis] += 1 - loose[:, 0]
    w[first:] = np.repeat(lie, 4, 0)
    print(f"ACCESSORY bag: strap {far[-1]:.2f} m long, over the shoulder at {shoulder.round(3).tolist()}, bag from {p.min(0).round(3).tolist()} to {p.max(0).round(3).tolist()}")
    return limit(w, 8)


def ribbed(name, size=256, ribs=8):
    """One tile of ribbed cotton: its colour, without one, and its slopes."""
    x = (np.arange(size) + .5) / size * ribs * math.tau
    y = (np.arange(size) + .5) / size * 24 * math.tau
    shade = np.repeat((.80 + .20 * (.5 + .5 * np.cos(x)))[None], size, 0) * (.96 + .04 * np.cos(y))[:, None]
    lean = np.repeat((.45 * np.sin(x))[None], size, 0)
    n = np.stack([lean, np.repeat((.12 * np.sin(y))[:, None], size, 1), np.ones((size, size))], 2)
    n = n / np.linalg.norm(n, axis=2, keepdims=True) * .5 + .5
    return dict(colour=keep_picture(np.repeat(shade[..., None], 3, 2), name + "_colour"), normal=keep_picture(n, name + "_normal"))


def sock(s, what, shoes, boots=None, thick=.0009, cuff=.024):
    """Their own feet and shins, a little thicker, on the very bones of the skin under it: nothing can come through. What a shoe hides is left out.
    shoes: a tree of them, or None. boots: their points, if they are this kit's own, in whose sole the foot stands."""
    o = s.body.copy()
    o.data = s.body.data.copy()
    bpy.context.scene.collection.objects.link(o)
    high = what["high"]
    leg = s.w[:, [i for i, n in enumerate(s.names) if n.startswith(("calf", "foot", "ball", "thigh")) or "toe" in n]].sum(1) > .5

    def cut(bm):
        bm.verts.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not leg[v.index] or v.co.z > high + .05], context="VERTS")
        bmesh.ops.bisect_plane(bm, geom=[*bm.verts, *bm.edges, *bm.faces], plane_co=(0, 0, high), plane_no=(0, 0, 1), clear_outer=True)
    edit(o, cut)
    o.data.update()
    p, n = places(o).astype(float), np.empty(len(o.data.vertices) * 3, np.float32)
    o.data.vertices.foreach_get("normal", n)
    n = n.reshape(-1, 3).astype(float)
    if shoes:
        under = np.array([shoes.ray_cast(Vector(v), Vector(m), .03)[0] is not None for v, m in zip(p, n)])
        near = wear.tree(p[~under]) if (~under).any() else None
        gone = under & np.array([near is None or near.find(v)[2] > .015 for v in p])
        if boots is not None:    # one looks into their shafts: there it goes on down to where the foot itself is left out
            gone = wear.in_boots(p * 100, boots * 100)

        def take(bm):
            bm.verts.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[bm.verts[i] for i in np.nonzero(gone)[0]], context="VERTS")
        edit(o, take)
        p, n = p[~gone], n[~gone]
    folded = np.clip((p[:, 2] - high + cuff) / .0015, 0, 1)    # the cuff lies on double
    put(o, p + n * (thick * (1 + .8 * folded))[:, None])
    uv = o.data.uv_layers[0].data
    for f in o.data.polygons:
        side = 1 if p[f.vertices[0], 0] > 0 else -1
        at = p[list(f.vertices)]
        middle = np.array([p[(p[:, 0] * side > 0) & (p[:, 2] > high - .05)][:, k].mean() for k in (0, 1)]) if (side, "at") not in what else what[side, "at"]
        what[side, "at"] = middle
        turn = np.arctan2(at[:, 1] - middle[1], at[:, 0] - middle[0]) / math.tau
        turn = np.where(turn - turn[0] > .5, turn - 1, np.where(turn - turn[0] < -.5, turn + 1, turn))
        for l, a, z in zip(f.loop_indices, turn, at[:, 2]):
            uv[l].uv = (a * 6, z / .06)
    return o


# --- one after the other ------------------------------------------------------------------------------------------------------------------

def finish(o, what, maps, name):
    """Its materials: slot main, and slot other for its glass or its metal. Returns what Unreal has to know about them."""
    found = o.data.attributes.get("other")
    other = np.array([x.value for x in found.data], bool) if found else np.zeros(len(o.data.polygons), bool)
    a = picture(maps["diffuse"])
    if "split" in what:
        uv = np.empty(len(o.data.loops) * 2, np.float32)
        o.data.uv_layers[0].data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2)
        h, w = a.shape[:2]
        for f in o.data.polygons:
            u, v = uv[list(f.loop_indices)].mean(0) % 1
            c = a[min(int(v * h), h - 1), min(int(u * w), w - 1)]
            other[f.index] = c[3] < .95 if what["split"] == "clear" else c[:3].min() > .55
        if what["split"] == "clear":    # a pane is glass as a whole, and nothing smaller is
            bm = bmesh.new()
            bm.from_mesh(o.data)
            for i in pieces(bm):
                fs = [f.index for f in {f for v in i for f in v.link_faces}]
                other[fs] = other[fs].mean() > .5 and np.ptp([v.co.x for v in i]) > .025 and np.ptp([v.co.z for v in i]) > .015 and np.ptp([v.co.y for v in i]) < .035
            bm.free()
    if found:
        o.data.attributes.remove(o.data.attributes["other"])
    o.data.materials.clear()
    for n in ("main", "other") if other.any() else ("main",):
        o.data.materials.append(bpy.data.materials.get(n) or bpy.data.materials.new(n))
    o.data.polygons.foreach_set("material_index", other.astype(np.int32))
    out = dict(main=dict(kind=what["kind"], colour=what["colour"], maps={}))
    if other.any():
        out["other"] = dict(kind=what["other"][0], colour=what["other"][1], maps={})
    if not what.get("plain"):
        if what.get("grey"):
            a = greyed(a)
        out["main"]["maps"]["colour"] = keep_picture(a, name + "_colour")
        if "normalmap" in maps:
            out["main"]["maps"]["normal"] = keep_picture(picture(maps["normalmap"]), name + "_normal")
    return out


def eyes_of(body):
    """The middle of each eye of a MetaHuman: a ball of its own, some 28 mm across, to one side of the middle."""
    bm = bmesh.new()
    bm.from_mesh(body.data)
    balls = [np.array([v.co for v in i]) for i in pieces(bm) if len(i) > 200]
    bm.free()
    balls = [b.mean(0) for b in balls if (.02 < np.ptp(b, 0)).all() and (np.ptp(b, 0) < .036).all() and abs(b[:, 0].mean()) > .02]
    if len(balls) != 2:
        raise SystemExit(f"STOP: found {len(balls)} eyes in {BARE[0]}")
    return np.array(sorted(balls, key=lambda b: -b[0]))


def open_eyes(path):
    """The same of an open head, whose points are the same on everybody."""
    head = np.load(path)
    on = np.unique(head["F"][head["part"] == [str(n) for n in head["names"]].index("eye")])
    p = head["P"][on[on >= 0]].astype(float)
    return np.array([(q.max(0) + q.min(0)) / 2 for q in (p[p[:, 0] > 0], p[p[:, 0] < 0])])


def main():
    who, names = os.path.splitext(os.path.basename(FILE))[0], chosen(FILE)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    old = os.path.join(OUT, who + "_outfit.fbx")
    worn, shoes, boots = np.zeros((0, 3)), None, None
    if os.path.exists(old):
        cloth, rig = metahuman.bring(old)
        worn = places(cloth).astype(float)
        soles = [i for i, m in enumerate(cloth.data.materials) if m.name.startswith("shoes")]
        faces = [tuple(f.vertices) for f in cloth.data.polygons if f.material_index in soles]
        shoes = BVHTree.FromPolygons(worn.tolist(), faces) if faces else None
        if faces and os.path.exists(os.path.join(OUT, who + "_feet.png")):    # body.py draws it for such boots alone
            boots = worn[np.unique(np.concatenate(faces))]
        for x in (cloth, rig):
            bpy.data.objects.remove(x)

    class Bare:
        body, rig = metahuman.bring(BARE[0] if BARE else os.path.join(OUT, who + ".fbx"))
    s = Bare()
    s.rest = places(s.body).astype(float)
    s.w, s.names = wear.pulls(s.body)
    head = s.w[:, s.names.index("head")] > .5
    eyes = eyes_of(s.body) if BARE else open_eyes(os.path.join(OUT, who + "_face.npz"))
    base, flesh, here_eyes = base_body()
    here, there = skull(flesh, here_eyes), skull(s.rest[head], eyes)
    print("ACCESSORY MakeHuman's skull", {k: round(float(v), 3) for k, v in here.items()}, "this one", {k: round(float(v), 3) for k, v in there.items()})
    skin = BVHTree.FromPolygons(s.rest.tolist(), [tuple(f.vertices) for f in s.body.data.polygons])
    meet, falls = None, 0.
    if any(WARDROBE.get(n, {}).get("where") == "hair" for n in names):
        spec = person.load(FILE)[1]
        meet = trims.on_the_head(s.body, spec)
        falls = .018 if not BARE and hair.STYLES[spec["hair"]["hair"]["style"]]["way"] == "fall" else 0.
    said, done = {}, []
    for n in names:
        what = WARDROBE.get(n) or MADE[n]
        print("ACCESSORY", n)
        name = f"{who}_{n}"
        slots = None
        if what["where"] == "hair":
            o, slots = on_hair(n, name, meet, falls, .006 if BARE else 0.)    # Epic's hair is measured where 85 of 100 points lie lower
            maps = None
        else:
            o, maps = (sock(s, what, shoes, boots), None) if what["where"] == "leg" else piece(what, base) if "pack" in what else (cap(there), None)
        o.name = o.data.name = name
        w = None
        if not maps and not slots:    # made here: one material, and finish() does not see it
            o.data.materials.clear()
            o.data.materials.append(bpy.data.materials.get("main") or bpy.data.materials.new("main"))
            o.data.polygons.foreach_set("material_index", [0] * len(o.data.polygons))
        if what["where"] == "skull":
            hat(o, what, here if maps else there, there, skin)
        elif what["where"] == "leg":
            w = wear.pulls(o)[0]
            o.vertex_groups.clear()
        elif what["where"] == "nose":
            glasses(o, what, here_eyes, eyes, s.rest[head], skin)
        elif what["where"] == "hip":
            w = bag(o, s, worn)
        if w is None:
            if what.get("smooth"):
                if what["where"] == "nose":    # or the arms shrink away from their hinges
                    edit(o, lambda bm: crease(bm))
                modified(o, "SUBSURF", levels=what["smooth"])
            if what.get("lenses"):
                lenses(o)
            if what.get("thick"):
                modified(o, "SOLIDIFY", thickness=what["thick"], offset=1)
            if count(o) > 3 * what["tris"]:
                o = small_first(o)
            for _ in range(4):
                if count(o) > what["tris"]:
                    modified(o, "DECIMATE", ratio=what["tris"] / count(o) * .985)
            w = np.zeros((len(o.data.vertices), len(s.names)), np.float32)
            w[:, s.names.index("head")] = 1    # the face hangs on bones under it, but a stiff thing goes with the head alone
        said[n] = dict(slots=slots if slots else finish(o, what, maps, name) if maps else dict(main=dict(kind=what["kind"], colour=what["colour"], maps=(ribbed if what["where"] == "leg" else panels)(name))), where=what["where"], hair=what.get("hair", ()))
        o.data.shade_smooth()
        if what["where"] not in ("leg", "hair"):
            o.data.set_sharp_from_angle(angle=math.radians(50))
        for j in np.nonzero((w > .004).any(0))[0]:
            g = o.vertex_groups.new(name=s.names[j])
            for i in np.nonzero(w[:, j] > .004)[0]:
                g.add([int(i)], float(w[i, j]), "REPLACE")
        print("ACCESSORY", n, count(o), "triangles, from", places(o).min(0).round(3).tolist(), "to", places(o).max(0).round(3).tolist(), list(said[n]["slots"]))
        if count(o) > dict(hip=8000, leg=30000, hair=8000).get(what["where"], 4000):
            raise SystemExit(f"STOP: {n} has {count(o)} triangles")
        done.append(o)
    for o in (s.rig, s.body, *done):
        o.data.transform(Matrix.Scale(100, 4))
    s.rig.name = s.rig.data.name = "root"
    for n, o in zip(names, done):
        o.parent = s.rig
        o.modifiers.new("Armature", "ARMATURE").object = s.rig
        export(OUT, f"{who}_{n}", o, s.rig)
        os.remove(os.path.join(OUT, f"{who}_{n}.blend"))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, who + "_accessories.blend"), copy=True, compress=True)
    with open(os.path.join(OUT, who + "_accessories.json"), "w", encoding="utf-8") as f:
        json.dump(said, f, indent=1)


if __name__ == "__main__":
    main()

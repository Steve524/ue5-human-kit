"""An open head on the body body.py made: ICT-FaceKit's (ict.py), bent on to a source to take its skin, then made into somebody else.

The source is a head from Sketchfab or MakeHuman's own with one of its skins. Its hair, cloth, painted eyes and painted light stay behind. The head is sewn to the body
at the shoulders, takes the body's colour there and gives the body its own everywhere else.

Run by human.py: blender -b --factory-startup -P face.py -- <assets folder> <out folder> <person file>
Reads <out>/<who>_body.blend. Writes <who>.blend; <who>.fbx (skin and head, with the expressions as morph targets) and <who>_outfit.fbx (clothes and shoes); <who>_face.npz, which
hair.py grows from; and the pictures <who>_{face,back,mouth,teeth}_{colour,normal,masks}.png, <who>_{eye,lash,shade}_colour.png. masks: roughness, how far light goes in, shade.
"""
import glob
import math
import os
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(line_buffering=True)
import ict
import paint
import person
import sources
from ict import FACE, SKIN
from mesh import alone, corners, corners_of, covered, edges, export, limit, nearest, pieces, pixels, places, point_colour, put, soft, tree_from, triangles
from raster import blur, draw, noise, sample, spread

FOLDER, OUT, FILE = sys.argv[sys.argv.index("--") + 1:]
WHO, SPEC = person.load(FILE)
LOOK, TONE = SPEC["face"], SPEC["complexion"]
EYES = person.EYES
BEGAN = time.time()
ease = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
grey = lambda a: a @ np.array((.2126, .7152, .0722), np.float32)
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def told(*words):
    print(f"[{time.time() - BEGAN:.0f} s]", *words)


# --- The source ---------------------------------------------------------------------------------------------------------------------------

class Source:
    """Somebody to copy the skin from, their pupils where this person's are. o: the mesh, its picture's layer called "src"; hairy: 0 to 1 a point, what is no skin."""

    def __init__(self, o, pupils, folder, hairy=None, painted=False, dressed=False):
        self.o, self.painted, self.dressed, self.pictures = o, painted, dressed, folder
        p = places(o).astype(float)
        k = 2 * LOOK["apart"] / np.linalg.norm(pupils[0] - pupils[1])
        self.at = (p - (pupils[0] + pupils[1]) / 2) * k + EYES
        put(o, self.at)
        o.data.shade_smooth()
        self.hairy = np.zeros(len(p)) if hairy is None else hairy(self) if callable(hairy) else hairy
        self.tris = triangles(o)[0]
        n = np.empty(len(p) * 3, np.float32)
        o.data.vertices.foreach_get("normal", n)
        self.normals = n.reshape(-1, 3)
        told("SOURCE", o.name, len(p), "points, scaled by", round(k, 4), "eyes painted on" if painted else "eyes of its own")

    def picture(self, *kinds):
        """The largest of its pictures of that kind that belongs to the skin."""
        return next((pixels(self.pictures[k]) for k in kinds if k in self.pictures), None)


def pictures_of(folder, material):
    """The files of one material of a gltf, by what they are for."""
    import json
    g = json.load(open(os.path.join(folder, "scene.gltf"), encoding="utf-8"))
    m = next((m for m in g["materials"] if m.get("name") == material), g["materials"][0])
    pbr = m.get("pbrMetallicRoughness", {})
    out = {}
    for kind, t in (("colour", pbr.get("baseColorTexture")), ("rough", pbr.get("metallicRoughnessTexture")), ("normal", m.get("normalTexture"))):
        if t:
            path = os.path.join(folder, g["images"][g["textures"][t["index"]]["source"]]["uri"])
            if os.path.realpath(path).startswith(os.path.realpath(folder) + os.sep):
                out[kind] = path
    if "colour" not in out:
        raise SystemExit(f"STOP: the skin of this source has no colour picture. Pick another model")
    return out


def own_eyes(found):
    """The middle of the front of each eyeball, left then right, from meshes that are called so; or None."""
    at = []
    for o in found:
        n = o.name.lower()
        if any(k in n for k in ("sclera", "eye", "iris")) and not any(k in n for k in ("cornea", "lash", "brow", "lid", "wet", "tear")):
            q = places(o).astype(float)
            at.append((np.ptp(q, 0).max(), np.array(((q[:, 0].min() + q[:, 0].max()) / 2, q[:, 1].min(), (q[:, 2].min() + q[:, 2].max()) / 2))))
    wide = max((w for w, _ in at), default=0)
    at = [c for w, c in at if w > .7 * wide]
    if len(at) < 2:
        return None
    at.sort(key=lambda c: -c[0])
    return np.array((at[0], at[-1]))


def from_sketchfab(folder, marks):
    if marks:    # a whole figure, stood upright by its marks
        src = sources.load(folder, marks["turn"])
        tree = tree_from(src)

        def ahead(px, pz):
            hit = tree.ray_cast(Vector(((px - 500) * sources.STEP, -1, 1.62 + (500 - pz) * sources.STEP)), Vector((0, 1, 0)))[0]
            if hit is None:
                raise SystemExit(f"STOP: the eye at {px, pz} is not on the face: read it off marks_front.jpg again")
            return np.array(hit)
        pupils = np.array([ahead(*m) for m in marks["eyes"]])
        pupils = pupils[np.argsort(-pupils[:, 0])]

        def hairy(s):
            c = point_colour(src, os.path.join(folder, "textures"))
            top, sat = c.max(1), (c.max(1) - c.min(1)) / np.maximum(c.max(1), .01)
            x, y, z = s.at.T
            out = np.zeros(len(x), bool)
            for k in ("hairy", "waste"):
                if k in marks:
                    out |= marks[k](top, sat, x, y, z)
            face = (np.abs(x) < .058) & (y < -.05) & (z < EYES[2] + .03) & (z > EYES[2] - .09)    # brows and lashes stay with the skin
            return soft(1. * (out & ~(face & (z > EYES[2] - .012))), edges(src), 2)
        pic = next(os.path.join(folder, "textures", f) for f in sorted(os.listdir(os.path.join(folder, "textures"))) if "baseColor" in f)
        found = {k: next((os.path.join(folder, "textures", f) for f in sorted(os.listdir(os.path.join(folder, "textures"))) if w in f), None) for k, w in (("rough", "metallicRoughness"), ("normal", "normal"))}
        return Source(src, pupils, dict(colour=pic, **{k: v for k, v in found.items() if v}), hairy, painted=True, dressed=True)
    was = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(folder, "scene.gltf"))
    bpy.context.view_layer.update()
    new = set(bpy.data.objects) - was
    found = [o for o in new if o.type == "MESH"]
    for o in found:
        o.data.transform(o.matrix_world)
    for o in found:
        o.parent = None
        o.matrix_world = Matrix()
    pupils = own_eyes(found)
    if pupils is None:
        raise SystemExit("STOP: this source has no eyes of its own to go by. Give the file marks: turn, and eyes read off marks_front.jpg")
    src = max(found, key=lambda o: np.prod(np.ptp(places(o), axis=0)))
    material = src.data.materials[0].name if src.data.materials else ""
    for o in new - {src}:
        bpy.data.objects.remove(o)
    while len(src.data.uv_layers) > 1:
        src.data.uv_layers.remove(src.data.uv_layers[1])
    src.data.uv_layers[0].name = "src"
    return Source(src, pupils, pictures_of(folder, material))


def from_makehuman(skin):
    """MakeHuman's own head as it comes, before any of its sliders: its skins are painted for it."""
    base = next(iter(glob.glob(os.path.join(FOLDER, "blender", "extensions", "*", "mpfb", "data", "3dobjs", "base.obj"))), None)
    if not base:
        raise SystemExit("STOP: MakeHuman's base mesh is not there. Run human.py init again")
    v, vt, F, FT, name = [], [], [], [], ""
    with open(base, encoding="utf-8") as f:
        for l in f:
            if l.startswith("v "):
                v.append([float(x) for x in l.split()[1:4]])
            elif l.startswith("vt "):
                vt.append([float(x) for x in l.split()[1:3]])
            elif l.startswith("g "):
                name = l.split()[1]
            elif l.startswith("f ") and name == "body":
                c = [x.split("/") for x in l.split()[1:]]
                F.append([int(x[0]) - 1 for x in c])
                FT.append([int(x[1]) - 1 for x in c])
    v = np.array(v)
    v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1) * .1    # decimetres, y up
    eyes = v[14598:14670], v[14670:14742]
    pupils = np.array([((q[:, 0].min() + q[:, 0].max()) / 2, q[:, 1].min(), (q[:, 2].min() + q[:, 2].max()) / 2) for q in eyes])
    pupils = pupils[np.argsort(-pupils[:, 0])]
    low = pupils[0, 2] - .26
    keep = [i for i, f in enumerate(F) if v[f][:, 2].min() > low]
    used, back = np.unique(np.concatenate([F[i] for i in keep]), return_inverse=True)
    me = bpy.data.meshes.new("makehuman")
    n = [len(F[i]) for i in keep]
    me.from_pydata(v[used].tolist(), [], [list(map(int, q)) for q in np.split(back, np.cumsum(n)[:-1])])
    me.uv_layers.new(name="src").data.foreach_set("uv", np.array(vt, np.float32)[np.concatenate([FT[i] for i in keep])].ravel())
    o = bpy.data.objects.new("makehuman", me)
    bpy.context.scene.collection.objects.link(o)
    m = o.modifiers.new("s", "SUBSURF")
    m.levels, m.uv_smooth = 1, "PRESERVE_BOUNDARIES"
    alone(o)
    bpy.ops.object.modifier_apply(modifier="s")
    picture = next(iter(sorted(glob.glob(os.path.join(FOLDER, "packs", skin, "*diffuse*.png")))), None)
    if not picture:
        raise SystemExit(f"STOP: no picture in packs/{skin}")
    return Source(o, pupils, dict(colour=picture), painted=True)


def the_source():
    if "source" in SPEC:
        return from_sketchfab(os.path.join(FOLDER, "sources", SPEC["source"]), SPEC["marks"])
    return from_makehuman(SPEC["skin"])


# --- The head, bent on to the source ------------------------------------------------------------------------------------------------------

KIT = ict.load(os.path.join(FOLDER, "ict", "head.npz"))
V, I, E, F, UV, SLOT = (KIT[k] for k in ("V", "I", "E", "F", "UV", "slot"))
V = V.astype(float)
N, SLOTS = len(V), KIT["slots"]
MARK = V[KIT["marks"]]    # the 68 places of a face, on the plain head
of = lambda *names: np.unique(np.concatenate([F[SLOT == SLOTS.index(n)].ravel() for n in names]))
points_of = lambda *names: (lambda v: v[v >= SKIN])(of(*names))
TRI = np.concatenate([F[:, :3], F[F[:, 3] >= 0][:, [0, 2, 3]]])
TRI_SLOT = np.concatenate([SLOT, SLOT[F[:, 3] >= 0]])
SKIN_TRI = TRI[TRI_SLOT < 2].astype(np.int32)
NET = np.unique(np.sort(np.concatenate([SKIN_TRI[:, [0, 1]], SKIN_TRI[:, [1, 2]], SKIN_TRI[:, [2, 0]]]), 1), axis=0)    # its edges


def balls(p):
    """The two eyeballs, left then right: the points of each, its middle and its radius."""
    out = []
    for sign in (1, -1):
        own = of("eye")
        own = own[V[own, 0] * sign > 0]
        q = p[own]
        c = np.linalg.lstsq(np.concatenate([2 * q, np.ones((len(q), 1))], 1), (q ** 2).sum(1), rcond=None)[0]
        shell = of("cornea")
        out.append((np.concatenate([own, shell[V[shell, 0] * sign > 0]]), c[:3], math.sqrt(c[3] + (c[:3] ** 2).sum())))
    return out


EYE_AT = np.zeros((N, 2))
EYE_AT[F[SLOT == SLOTS.index("eye")][F[SLOT == SLOTS.index("eye")] >= 0]] = UV[SLOT == SLOTS.index("eye")][F[SLOT == SLOTS.index("eye")] >= 0]
PUPILS = [[i for i in of("eye") if V[i, 0] * sign > 0 and np.hypot(*(EYE_AT[i] - .5)) < .095] for sign in (1, -1)]    # the points round each, in the middle of its sheet


def pupils_of(p):
    return np.array([p[own].mean(0) for own in PUPILS])


def normals(p):
    n = np.zeros((SKIN, 3))
    c = np.cross(p[SKIN_TRI[:, 1]] - p[SKIN_TRI[:, 0]], p[SKIN_TRI[:, 2]] - p[SKIN_TRI[:, 0]])
    for j in range(3):
        for k in range(3):
            n[:, k] += np.bincount(SKIN_TRI[:, j], c[:, k], SKIN)
    return unit(n)


def bent(at, tris, normal, hairy, want, use, turns=40):
    """Size, place, turn and the 100 shapes of a face that lay the plain head on a surface: point to plane, the pupils held. want: where they go, or None."""
    pupils = pupils_of(V)
    pupil_moves = np.stack([pupils_of(I[k]) for k in range(100)])
    w, R = np.zeros(100), np.eye(3)
    s, t = 1., np.zeros(3)
    if want is not None:
        s = np.linalg.norm(want[0] - want[1]) / np.linalg.norm(pupils[0] - pupils[1])
        t = want.mean(0) - s * pupils.mean(0)
    at = at.astype(np.float32)
    for turn in range(turns):
        p = V[:SKIN] + np.tensordot(w, I[:, :SKIN], 1)
        q = s * p @ R.T + t
        n = normals(q)[use]
        q = q[use]
        tri, b, off = nearest(at, tris, q.astype(np.float32))
        goal, nn, hair = ((x[tris[tri]] * b.reshape(len(b), 3, *[1] * (x.ndim - 1))).sum(1) for x in (at, normal, hairy))
        far = np.interp(turn, (0, .6 * turns), (.02, .005))
        ok = ((n * nn).sum(1) > .6) & (off < far) & (hair < .3)
        much = ok * (1 - (off / far) ** 2)
        J = np.concatenate([np.einsum("kvi,vi->vk", s * (I[:, use] @ R.T), nn), np.cross(q, nn), nn, ((q - t) * nn).sum(1)[:, None] / s], 1)
        A, g = (J * much[:, None]).T @ J, (J * much[:, None]).T @ ((goal - q) * nn).sum(1)
        for k in range(2) if want is not None else ():
            here = s * R @ (pupils[k] + w @ pupil_moves[:, k]) + t
            for ax in range(3):
                j = np.zeros(107)
                j[:100] = s * (pupil_moves[:, k] @ R.T)[:, ax]
                j[100:103], j[103 + ax], j[106] = np.cross(here, np.eye(3)[ax]), 1, (here - t)[ax] / s
                hold = 40 if ax == 1 else 400
                A += hold * np.outer(j, j)
                g += hold * j * (want[k, ax] - here[ax])
        stiff = np.interp(turn, (0, .6 * turns), (3e-3, 2e-4)) * len(use) / FACE
        A[np.arange(100), np.arange(100)] += stiff
        g[:100] -= stiff * w
        d = np.linalg.solve(A + 1e-9 * np.eye(107), g)
        w = np.clip(w + d[:100], -3, 3)
        a = d[100:103]
        angle = np.linalg.norm(a)
        x, y, z = a / max(angle, 1e-12)
        X = np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)))
        turned = np.eye(3) + math.sin(angle) * X + (1 - math.cos(angle)) * X @ X
        R, t, s = turned @ R, turned @ t + d[103:106], s + d[106]
    print("BENT", f"{1000 * np.median(off[ok]):.2f} mm off, {ok.sum()} points used, scale {s:.3f}, strongest shape {np.abs(w).max():.2f}, turned {np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))):.1f} degrees")
    return w, s, R, t


def laid(p, src):
    """The rest of the way: pulled smoothly on to the source itself."""
    p = p.copy()
    calm = soft(1. * (np.arange(SKIN) < 6706), NET, 25)    # the narrow face, not ears and neck
    rim = np.linalg.norm(V[:SKIN, None] - MARK[36:48][None], axis=2).min(1)
    calm *= ease(.011, .022, rim)    # lids belong to the eyes
    for _ in range(6):
        tri, b, off = nearest(src.at.astype(np.float32), src.tris, p[:SKIN].astype(np.float32))
        goal, nn, hair = ((x[src.tris[tri]] * b.reshape(len(b), 3, *[1] * (x.ndim - 1))).sum(1) for x in (src.at, src.normals, src.hairy))
        ok = ((normals(p) * nn).sum(1) > .5) & (off < .008) & (hair < .3)
        p[:SKIN] += soft(np.where(ok[:, None], goal - p[:SKIN], 0) * calm[:, None], NET, 12)
    print("LAID", f"{1000 * off[ok].mean():.2f} mm off")
    return p


# --- Somebody else ------------------------------------------------------------------------------------------------------------------------

def hollows(p):
    """How far each point of the skin lies in a hollow, 0 to 1: how much of what it looks at, close by, is skin again."""
    n = normals(p)
    tree = BVHTree.FromPolygons([Vector(v) for v in p[:SKIN]], SKIN_TRI.tolist())
    a = unit(np.cross(n, np.where(np.abs(n[:, 2:]) < .9, (0, 0, 1.), (1., 0, 0))))
    b = np.cross(n, a)
    ways = [(0, 0)] + [(tilt, turn + tilt) for tilt in (.55, 1.0) for turn in np.arange(6) * math.tau / 6]
    hit = np.zeros(SKIN)
    for tilt, turn in ways:
        d = n * math.cos(tilt) + (a * math.cos(turn) + b * math.sin(turn)) * math.sin(tilt)
        hit += [tree.ray_cast(Vector(o), Vector(w), .020)[0] is not None for o, w in zip(p[:SKIN] + n * .0004, d)]
    return soft(hit / len(ways), NET, 1)


def features(p):
    """What the file asks for by name, in millimetres, as moves of every point near it. Measured on the plain head, so that a nose is a nose on everybody."""
    x, y, z = V.T
    out, side, side_x = np.zeros_like(V), np.sign(x), np.abs(x)
    spot = lambda i, wide: np.exp(-(((np.stack([side_x, y, z], 1) - MARK[i] * (np.sign(MARK[i][0]) or 1, 1, 1)) / np.array(wide)) ** 2).sum(1))
    tip, mouth, jaw, brow = MARK[30], MARK[[48, 54]].mean(0), MARK[12], MARK[24]
    say = lambda k: LOOK.get(k, 0) * .001
    out[:, 0] += side * say("nose_width") * .5 * spot(35, (.010, .016, .012)) * 1.4
    low = np.exp(-((z - tip[2] + .006) / .012) ** 2) * ease(-.095, -.112, y) * ease(.024, .010, side_x)
    out[:, 2] -= say("nose_length") * low
    out[:, 1] -= say("nose_bridge") * np.exp(-((z - MARK[28][2]) / .014) ** 2) * ease(.016, .003, side_x) * ease(-.085, -.105, y)
    lips = np.exp(-((z - mouth[2]) / .013) ** 2) * ease(-.080, -.095, y)
    out[:, 0] += x / MARK[54][0] * say("mouth_width") * .5 * lips * ease(.045, .028, side_x)
    full = ease(.030, .018, side_x) * ease(-.085, -.100, y)
    out[:, 1] -= say("lips") * .6 * full * np.exp(-((z - mouth[2]) / .008) ** 2)
    out[:, 2] += say("lips") * .5 * full * (np.exp(-((z - MARK[51][2]) / .005) ** 2) - np.exp(-((z - MARK[57][2]) / .006) ** 2))
    out[:, 0] += side * say("jaw_width") * .5 * spot(12, (.030, .035, .028)) * 1.2
    out[:, 1] -= say("chin") * spot(8, (.020, .022, .016))
    out[:, 0] += side * say("cheekbones") * .5 * np.exp(-(((side_x - .058) / .018) ** 2 + ((y + .070) / .03) ** 2 + ((z - .010) / .016) ** 2))
    fat = np.exp(-(((side_x - .045) / .018) ** 2 + ((y + .075) / .03) ** 2 + ((z + .025) / .022) ** 2))
    out += (np.stack([side * .7, 0 * x - .7, 0 * x], 1) * (say("cheeks") * fat)[:, None])
    out[:, 1] -= say("brow") * np.exp(-((z - brow[2]) / .010) ** 2) * ease(.060, .035, side_x) * ease(-.070, -.090, y)
    ear = ease(.070, .080, side_x) * ease(-.050, -.040, y) * np.exp(-((z - .020) / .045) ** 2)
    out[:, 0] += side * say("ears") * ear
    if LOOK.get("eye_size"):    # the lids open wider, over the same eyes
        up = z - MARK[42:48, 2].mean()
        out[:, 2] += np.sign(up) * say("eye_size") * .5 * np.exp(-((side_x - .0315) / .011) ** 2 - ((np.abs(up) - .004) / .006) ** 2) * ease(-.075, -.085, y)
    return out


def bound(p_skin, moved):
    """What lashes, tear line, mouth and teeth do when the skin beside them has been moved: moved per skin point."""
    out = np.zeros((N, 3))
    out[:SKIN] = moved
    own = points_of("lash", "wet", "shade")
    face_tri = SKIN_TRI[(SKIN_TRI < FACE).all(1)]
    tri, b, _ = nearest(V.astype(np.float32), face_tri, V[ROOT[own]].astype(np.float32))
    out[own] = (moved[face_tri[tri]] * b[..., None]).sum(1)
    lip = np.linalg.norm(V[:FACE, None] - MARK[60:68][None], axis=2).min(1) < .006
    whole = moved[:FACE][lip].mean(0)
    mouth = points_of("mouth")
    tri, b, off = nearest(V.astype(np.float32), face_tri, V[mouth].astype(np.float32))
    close = ease(.012, .001, off)[:, None]
    out[mouth] = (moved[face_tri[tri]] * b[..., None]).sum(1) * close + whole * (1 - close)
    out[points_of("teeth")] = whole
    return out


def lash_roots():
    """For every point its own number, for a lash's the point of its strip where it leaves the lid; and how far out along the lash each one is, 0 to 1."""
    root, along = np.arange(N), np.zeros(N)
    f, uv = F[SLOT == SLOTS.index("lash")], UV[SLOT == SLOTS.index("lash")]
    at = np.zeros((N, 2))
    at[f[f >= 0]] = uv[f >= 0]
    own = of("lash")
    strip = np.floor((at[own, 1] - .001) / (1 / 6)).astype(int) * 2 + (at[own, 0] > .5)
    for k in np.unique(strip):
        mine = own[strip == k]
        high, low = at[mine, 1].max(), at[mine, 1].min()
        first = mine[at[mine, 1] > high - .002]
        root[mine] = first[np.abs(at[mine, 0][:, None] - at[first, 0][None]).argmin(1)]
        along[mine] = (high - at[mine, 1]) / (high - low)
    return root, along


ROOT, ALONG = lash_roots()


def gripped(p):
    """The eyeballs set so that the lids just touch them, wherever the lids have gone."""
    for (own, c, r), marks in zip(balls(p), (MARK[42:48], MARK[36:42])):
        edge = np.nonzero(np.linalg.norm(V[:FACE, None] - marks[None], axis=2).min(1) < .0035)[0]
        gap = np.linalg.norm(p[edge] - c, axis=1) - r
        shift = np.percentile(gap, 12) - .0002
        p[own, 1] -= np.clip(shift, -.003, .003)
        print("EYE", "gap to the lids", f"{1000 * np.percentile(gap, 12):.2f} mm, moved by {1000 * shift:.2f}", "middle", c.round(4), "radius", round(r, 4))
    return p


def somebody(w, s, R, t, laid_at, like):
    """The finished shape: the plain head with other shapes, a little of the source's, a little of the body's own look, and no two sides alike."""
    rng = np.random.default_rng(LOOK["seed"])
    own, body = LOOK["own"], 0 if like is None else LOOK["like_body"]
    loose = rng.normal(size=100) * np.concatenate([np.full(20, .85), np.full(80, .5)]) * (1 if like is None else .8)
    mix = np.clip(w * own + loose * (1 - .5 * own) + (0 if like is None else like * body), -2.2, 2.2)
    place = lambda q: s * q @ R.T + t
    p = place(V + np.tensordot(mix, I, 1))
    kept = (laid_at - place(V + np.tensordot(w, I, 1)))[:SKIN] * own
    kept += features(p)[:SKIN] * s @ R.T
    q = V[:SKIN]
    wave = np.stack([noise(q + (k, 0, 0), .07, 40 + LOOK["seed"] % 1000 + k, 2) - noise(q * (-1, 1, 1) + (k, 0, 0), .07, 40 + LOOK["seed"] % 1000 + k, 2) for k in range(3)], 1)
    kept += wave * .0045 * LOOK["uneven"] * ease(-.14, -.09, q[:, 2])[:, None]
    p += bound(q, kept)
    lash = of("lash")
    upper = V[ROOT[lash], 2] > MARK[42:48, 2].mean() - .0005
    outer = ease(.036, .046, np.abs(V[ROOT[lash], 0]))
    p[lash] = p[ROOT[lash]] + (p[lash] - p[ROOT[lash]]) * (np.where(upper, .80, .55) * (1 - .35 * outer))[:, None]
    p += EYES + (0, 0, 0) - pupils_of(p).mean(0)
    return gripped(p)


def like_their_body(at, tris):
    """The shapes that come nearest to the head MakeHuman gave this body: its age, sex and descent."""
    high = at[:, 2] > 1.54
    keep = high[tris].all(1)
    if keep.sum() < 500:
        return None
    n = np.zeros_like(at)
    c = np.cross(at[tris[:, 1]] - at[tris[:, 0]], at[tris[:, 2]] - at[tris[:, 0]])
    for j in range(3):
        np.add.at(n, tris[:, j], c)
    want = MAKEHUMAN_EYES(at)
    w, *_ = bent(at, tris[keep].astype(np.int32), unit(n), np.zeros(len(at)), want, np.arange(0, 6706, 2), 22)
    return np.clip(w, -2, 2)


def MAKEHUMAN_EYES(at):
    """Where the pupils of the body's old head were: the deepest lids are at their height; it stands with its eyes a little below ours."""
    front = at[(np.abs(at[:, 0]) < .004) & (at[:, 2] > 1.58) & (at[:, 2] < 1.70)]
    tip = front[front[:, 1].argmin()]
    return np.array([(sign * .0315, tip[1] + .036, tip[2] + .034) for sign in (1, -1)])


# --- The body it goes on ------------------------------------------------------------------------------------------------------------------

def the_body():
    bpy.ops.wm.open_mainfile(filepath=os.path.join(OUT, WHO + "_body.blend"))
    her, skeleton = bpy.data.objects[WHO], bpy.data.objects["root"]
    for o in [o for o in bpy.data.objects if o not in (her, skeleton)]:
        bpy.data.objects.remove(o)
    return her, skeleton


def rim_of(tris, count):
    """The points along the open edge of a mesh, in order round it; the longest edge if there are more."""
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), 1)
    one, many = np.unique(e, axis=0, return_counts=True)
    beside = {}
    for a, b in one[many == 1]:
        beside.setdefault(int(a), []).append(int(b))
        beside.setdefault(int(b), []).append(int(a))
    loops, left = [], set(beside)
    while left:
        at = min(left)
        loop = [at]
        left.discard(at)
        while True:
            at = next((b for b in beside[at] if b in left), None)
            if at is None:
                break
            loop.append(at)
            left.discard(at)
        loops.append(loop)
    return loops


def necked(p, at, tris, cloth):
    """The head's neck laid on the body's: at the shoulders and round the throat it is the body's, under the jaw its own, and between them it goes over evenly.
    Gives the points, how far each is the body's, and the open edge at the shoulders."""
    rim = np.array(max((l for l in rim_of(SKIN_TRI, SKIN) if V[l, 2].mean() < -.12), key=len))
    far = np.min([np.linalg.norm(V[:SKIN] - V[i], axis=1) for i in rim], axis=0)
    q = p[:SKIN].copy()
    move, held = np.zeros((SKIN, 3)), np.zeros(SKIN, bool)
    edge = np.nonzero(far < .004)[0]
    tri, b, _ = nearest(at.astype(np.float32), tris.astype(np.int32), q[edge].astype(np.float32))
    move[edge], held[edge] = (at[tris[tri]] * b[..., None]).sum(1) - q[edge], True
    skin = BVHTree.FromPolygons([Vector(v) for v in at], tris.tolist())
    axis = lambda z: np.interp(z, (1.36, 1.40, 1.50, 1.56, 1.60), (.0, -.005, -.010, -.018, -.022))

    def out_at(i):
        """From the middle of the neck to a point: where from, which way and how far."""
        o = np.array((0, axis(q[i, 2]), q[i, 2]))
        r = np.linalg.norm(q[i] - o)
        return o, (q[i] - o) / max(r, 1e-6), r
    back = ease(-.045, .015, V[:SKIN, 1])
    top = EYES[2] - .143 + .030 * back    # as high as the body's neck is only neck: in front its jaw is in the way
    throat = (V[:SKIN, 2] < -.05) & (far > .030)
    for i in np.nonzero(throat & (q[:, 2] < top) & (q[:, 2] > top - .040))[0]:
        o, d, r = out_at(i)
        hit = skin.ray_cast(Vector(o + d * .032), Vector(d), .06)[0]
        if hit is not None and r < .095:
            move[i], held[i] = np.array(hit) - q[i], True
    free = (q[:, 2] > top + .040 + .030 * back) | (V[:SKIN, 2] > -.05 + .045 * back)
    held |= free
    move = soft(move, NET, 500, still=held)
    move = soft(move, NET, 25, still=(q[:, 2] > top + .055 + .030 * back) | (far < .004))
    q += move
    near = np.nonzero(far < .030)[0]    # there it lies on the body itself, or a crease runs along the seam
    tri, b, off = nearest(at.astype(np.float32), tris.astype(np.int32), q[near].astype(np.float32))
    pull = np.zeros((SKIN, 3))
    pull[near] = ((at[tris[tri]] * b[..., None]).sum(1) - q[near]) * (ease(.030, .010, far[near]) * (off < .015))[:, None]
    q += soft(pull, NET, 4, still=far < .004)
    less = np.zeros(SKIN)    # and nowhere out through the collar
    for i in np.nonzero(throat & (q[:, 2] < EYES[2] - .085))[0]:
        o, d, r = out_at(i)
        hit = cloth.ray_cast(Vector(o + d * .035), Vector(d), .12)[0]
        if hit is not None and r < .10:
            less[i] = np.clip(r - (np.linalg.norm(np.array(hit) - o) - .003), 0, .012)
    less = np.maximum(less, soft(less, NET, 10))
    q[:, :2] -= unit(q - np.stack([0 * less, axis(q[:, 2]), q[:, 2]], 1))[:, :2] * less[:, None]
    print("NECK moved by up to", f"{1000 * np.linalg.norm(move, axis=1).max():.1f} mm; {held.sum() - free.sum()} points held; under the collar by {1000 * less.max():.1f}")
    out = p.copy()
    out[:SKIN] = q
    return out, ease(.055, .008, far), rim


# --- The skin -----------------------------------------------------------------------------------------------------------------------------

def object_of(p, faces, name):
    """Some faces of the head as a mesh in Blender, with their sheet."""
    me = bpy.data.meshes.new(name)
    me.from_pydata(p.tolist(), [], [[int(i) for i in f if i >= 0] for f in F[faces]])
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", UV[faces][F[faces] >= 0].astype(np.float32).ravel())
    for n in SLOTS:
        me.materials.append(bpy.data.materials.get(n) or bpy.data.materials.new(n))
    me.polygons.foreach_set("material_index", SLOT[faces].astype(np.int32))
    me.shade_smooth()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


def waves(n):
    """The nine slow waves of light over a ball."""
    x, y, z = n.T
    return np.stack([0 * x + 1, x, y, z, x * y, y * z, z * x, x * x - y * y, 3 * z * z - 1], 1)


def zone(q):
    """What lies where on the plain head, for places q on it: 0 to 1 each."""
    x, y, z = np.abs(q[:, 0]), q[:, 1], q[:, 2]

    def line(points, q):
        best = np.full(len(q), 1., np.float32)
        for a, b in zip(points, points[1:]):
            d = b - a
            t = np.clip(((q - a) @ d) / (d @ d), 0, 1)
            best = np.minimum(best, np.linalg.norm(q - a - t[:, None] * d, axis=1))
        return best
    m = np.stack([x, y, z], 1).astype(np.float32)
    front = y < -.045
    out = dict(eye=np.full(len(q), 1.), brow=np.full(len(q), 1.), lip=np.full(len(q), 1.))
    near = front & (z > .01) & (z < .085)
    ring = MARK[[42, 43, 44, 45, 46, 47, 42]].astype(np.float32)
    out["eye"][near] = line(ring, m[near])
    out["brow"][near] = line(MARK[22:27].astype(np.float32), m[near])
    near = front & (z < 0) & (z > -.06) & (x < .04)
    out["lip"][near] = line(MARK[51:58].astype(np.float32), m[near])    # their outline
    c = MARK[[51, 57]].mean(0)
    wide = MARK[54][0]
    out["lips"] = np.where(near, ease(1.12, .92, np.hypot(x / (wide * 1.05), (z - np.interp(x, (0, wide), (c[2], MARK[54][2]))) / np.interp(x, (0, wide * .5, wide), (.0100, .0085, .0035)))), 0)
    nose = np.exp(-((x / .020) ** 2 + ((z - .006) / .022) ** 2)) * (y < -.09)
    out["nose"] = nose
    turn = np.degrees(np.arctan2(x, -(y + .01)))    # 0 in front, 180 behind
    hairline = np.interp(turn, (0, 25, 42, 55, 66, 78, 92, 108, 125, 150, 180), (.098, .098, .094, .078, .052, .030, .040, .030, -.012, -.040, -.045))
    ear = (x > .066) & (y > -.024) & (y < .025) & (z > -.025) & (z < .048)
    out["scalp"] = ease(-.004, .006, z - hairline) * (1 - ear * ease(.066, .072, x))
    out["ear"] = 1. * ear
    return out


class Sheet:
    """One sheet of the head and what lies on it: the kit's place, the source's colour and how sure it is that this is skin. k: 0 the face, 1 the back of it."""

    def __init__(self, k, plain, src, size, more):
        self.k, self.size = k, size
        c = corners_of(plain, "UVMap")
        pick = np.nonzero(np.repeat(c["part"] == k, 3))[0]
        index = c["vertex_index"][pick]
        values = np.concatenate([c["at"][pick], c["normal"][pick], c["tangent"][pick], c["bitangent_sign"][pick][:, None], V[index], more[index]], 1).astype(np.float32)
        self.uv, self.index = c["uv"][pick], index
        got, self.seen = draw(self.uv * size, np.arange(len(pick)).reshape(-1, 3), (size, size), values)
        q = got[self.seen]
        self.at, self.n, self.t, self.sign, self.home, self.more = q[:, :3], unit(q[:, 3:6]), q[:, 6:9], q[:, 9:10], q[:, 10:13], q[:, 13:]
        self.few = max(1, size // 1024)    # what changes slowly is worked out on fewer places
        self.homes = spread(got[::self.few, ::self.few, 10:13], self.seen[::self.few, ::self.few], 4)
        y, x = np.nonzero(self.seen)
        self.places = np.stack([(x + .5) / size, (y + .5) / size], 1).astype(np.float32)
        s = src.corners
        self.tri, self.b, self.off = nearest(s["at"].astype(np.float32), np.arange(len(s["at"])).reshape(-1, 3), self.at)
        self.source_uv = self.take(s["uv"]) % 1
        self.rgb = paint.to_light(sample(src.colour, self.source_uv))
        self.where = {name: self.wide(v) for name, v in zone(self.homes.reshape(-1, 3)).items()}

    def take(self, a):
        return sum(a[self.tri * 3 + j] * self.b[:, j, None] for j in range(3)).astype(np.float32)

    def wide(self, few):
        return sample(few.reshape(*self.homes.shape[:2], -1).astype(np.float32), self.places)[:, 0]

    def slow(self, cell, seed, octaves):
        """Noise with lumps so wide that few places will do."""
        return self.wide(noise(self.homes.reshape(-1, 3), cell, seed, octaves))

    def back(self, v, blank=0.):
        a = np.full((self.size, self.size, *v.shape[1:]), blank, np.float32)
        a[self.seen] = v
        return a

    def pixels(self, at_2048):
        return self.size / 2048 * at_2048


def judged(sheet, src):
    """How sure it is that each place shows skin: not hair or cloth, nothing far from the source, nothing darker or of another colour than the skin about it."""
    where, home, k = sheet.where, sheet.home, sheet.k
    hair = sheet.take(src.hairy[src.corners["vertex_index"]][:, None])[:, 0]
    dark = np.log(np.maximum(grey(sheet.rgb), 1e-4))
    same = (unit(sheet.take(src.corners["normal"])) * sheet.n).sum(1)    # not the inside of a lid, a lip or a nostril
    sure = ease(.10, .02, hair) * ease(.006, .003, sheet.off) * ease(.25, .60, same)
    if not hasattr(src, "tone"):
        cheek = (sure > .9) & (np.abs(home[:, 0]) < .055) & (home[:, 1] < -.05) & (home[:, 2] < .022) & (home[:, 2] > -.05) & (where["eye"] > .016) & (where["lip"] > .010) & (where["lips"] < .1) & (where["nose"] < .1)
        src.tone, src.level = np.median(sheet.rgb[cheek], 0), np.median(dark[cheek])
    if k == 0 and not hasattr(src, "brows"):    # hair.py grows brows: the source's stay under them if they are clear, and go altogether if they are faint or have loose hair about them
        darker = src.level - np.percentile(dark[(where["brow"] < .008) & (where["eye"] > .009)], 15)
        src.brows = not src.dressed and darker > .6
        print("BROWS", "kept" if src.brows else "taken away", f"darker than the skin by {darker:.2f}")
    brow = ease(.012, .007, where["brow"]) if src.brows else 0
    meant = np.maximum.reduce([ease(*((.011, .007) if src.dressed else (.016, .009)), where["eye"]), brow * ease(.060, .054, np.abs(home[:, 0])), where["lips"], ease(.010, .004, where["lip"]) * (not src.dressed), where["nose"] ** (4 if src.dressed else 1)])    # dark or red by right
    red = sheet.rgb / np.maximum(sheet.rgb.sum(1, keepdims=True), 1e-4) - src.tone / src.tone.sum()
    strange = np.maximum(ease(.55, 1.0, np.abs(dark - src.level)), ease(.10, .18, np.abs(red).max(1)))
    around = blur(sheet.back(np.stack([dark * sure, sure], 1)), sheet.pixels(12))[sheet.seen]
    uneven = np.abs(dark - around[:, 0] / np.maximum(around[:, 1], 1e-3))
    edge = np.maximum(ease(.040, .050, np.abs(home[:, 0])) * ease(.010, .025, home[:, 2]), where["scalp"]) * (1 - where["ear"]) if k == 0 else 1.    # where hair begins
    if src.dressed:    # loose strands and smeared paint may lie anywhere
        edge, strange = 1., np.maximum(strange, ease(.045, .09, np.abs(red).max(1)))
    strange = np.maximum(strange, ease(*((.08, .18) if src.dressed else (.16, .32)), uneven) * edge)
    strange = ease(.06, .25, blur(sheet.back(strange * (1 - meant)), sheet.pixels(5))[sheet.seen]) * (1 - meant)    # and what lies close to it
    bald = (sure * (1 - strange) * where["scalp"]).sum() / max(where["scalp"].sum(), 1)
    if not hasattr(src, "bald"):
        src.bald = bald > .9
        print("SKIN tone", src.tone.round(3), "bald" if src.bald else "with hair", f"{bald:.2f}")
    sure = sure * (1 - strange)
    if not src.brows:
        sure = sure * ease(.0075, .0115, where["brow"])
    if not src.bald:    # nothing under hair is worth keeping
        sure = sure * (1 - where["scalp"])
        burns = ease(.056, .061, np.abs(home[:, 0])) * ease(-.066, -.058, home[:, 1]) * ease(-.014, -.024, home[:, 1]) * ease(-.010, .004, home[:, 2]) if k == 0 else 0
        sure = sure * (1 - burns)    # and before the ears
    if "source" in SPEC and not src.bald:    # below the jaw it is a collar, its shadow or the end of a bust
        sure = sure * ease(-.082, -.070, home[:, 2] + .25 * np.maximum(0, home[:, 1] + .075))
    if src.painted:    # eyes painted on the skin: their whites and lashes leak on to the lids
        sure = sure * (ease(.0060, .0090, where["eye"]) if src.dressed else ease(.0032, .0055, where["eye"]))
    return np.clip(sure, 0, 1), meant


def surveyed(plain, src):
    """Once over the whole head, small and quick: its tone, the light that is painted in, and per point of the skin the colour that belongs under what does not count."""
    colour, known = np.zeros((SKIN, 3)), np.zeros(SKIN)
    for k in (0, 1):
        sheet = Sheet(k, plain, src, 1024, np.zeros((N, 1)))
        sure, meant = judged(sheet, src)
        if k == 0:    # slow waves over the turn of the surface
            fit = (sure > .9) & (meant < .1)
            dark = np.log(np.maximum(grey(sheet.rgb), 1e-4))
            W = waves(sheet.n[fit])
            reg = np.eye(9) * len(W) * .002
            reg[0, 0] = 0
            src.lit = np.linalg.solve(W.T @ W + reg, W.T @ dark[fit])
            src.lit[0] = 0
            src.middle = np.median(W @ src.lit)
        rgb = unlit(sheet, src)
        if k == 0:
            src.tone = np.median(rgb[fit], 0)
            src.gain = min(1, .62 / src.tone[0])    # no skin is as light as an over-lit photograph
            low = fit & (sheet.home[:, 2] < 0) & (sheet.home[:, 1] > -.10)
            src.jaw = np.median(rgb[low if low.sum() > 1000 else fit], 0)
        w = sure * (1 - meant)
        grid = blur(sheet.back(np.concatenate([rgb * w[:, None], w[:, None]], 1)), 3)
        got = sample(grid, sheet.uv)
        for j in range(3):
            colour[:, j] += np.bincount(sheet.index, got[:, j], SKIN)
        known += np.bincount(sheet.index, got[:, 3], SKIN)
    count = np.maximum(1, np.bincount(F[SLOT < 2][F[SLOT < 2] >= 0], minlength=SKIN))
    on = known / count > .6
    colour = np.where(on[:, None], colour / np.maximum(known, 1e-6)[:, None], src.tone)
    start = soft(colour, NET, 700, still=on)
    src.under = soft(start, NET, 6)
    print("SKIN kept on", f"{on.mean():.2f} of the points; made darker by {src.gain:.2f}")


def unlit(sheet, src):
    lit = waves(sheet.n) @ src.lit - src.middle
    return sheet.rgb * np.exp(-np.clip(lit, -.9, .6) * TONE["even"])[:, None]


def tile(k, plain, src, size, body_at, hollow):
    """One sheet of the head, copied off the source and cleaned. plain: the head as it lies on the source. body_at: per point, the body's own colour there and how much of it counts."""
    sheet = Sheet(k, plain, src, size, np.concatenate([body_at, np.pad(np.concatenate([src.under, hollow[:, None]], 1), ((0, N - SKIN), (0, 0)))], 1))
    told("tile", k, sheet.seen.sum(), "texels copied")
    where, home, n = sheet.where, sheet.home, sheet.n
    theirs, share, under = sheet.more[:, :3], sheet.more[:, 3:4], sheet.more[:, 4:7]
    deep = ease(.35, .95, sheet.more[:, 7]) * np.where(where["eye"] < .004, .3, 1)    # nostrils, behind the ears
    sure, meant = judged(sheet, src)
    known = sheet.back(sure)
    known = np.minimum(known, ease(.45, 1, blur(known, sheet.pixels(14))))    # a soft edge that lies inside
    w = known[sheet.seen][:, None]
    fine, pits, creased = noise(home, .0011, 2, 2) - .5, noise(home, .00085, 11, 2), noise(home, (.0016, .0016, .0011), 12, 2) - .5
    grain = (fine * .16 + (sheet.slow(.012, 7, 3) - .5) * .16)[:, None] * np.array((.7, 1, 1), np.float32)
    done = unlit(sheet, src) * w + under * (1 + grain) * (1 - w)
    blood = ease(.012, .004, where["eye"])[:, None] * (home[:, 2] > MARK[42:48, 2].mean())[:, None]
    done = done * (1 - blood * np.array((0, .07, .09)))    # an upper lid is thin: it is redder than the skin about it
    if src.painted:
        lid = ease(.0014, .0002, where["eye"])[:, None]
        done = done * (1 - lid * np.array((.22, .38, .38)))
    done = done * src.gain * (1 + TONE["red"] * np.array((.10, -.10, -.08))) * TONE["light"]
    if k == 0:    # a photograph under soft light, and a source's own make-up, leave lips pale: they are redder and deeper than the skin about them, on everybody
        inner = where["lips"] > .8
        gain = np.clip(src.tone * src.gain * TONE["light"] * np.array((.84, .60, .64)) / np.maximum(np.median(done[inner], 0), 1e-3), .4, 1.15) ** .65
        done = done * (1 + where["lips"][:, None] * (gain - 1))
        over = np.minimum(1, .72 * grey(src.tone) * src.gain * TONE["light"] / np.maximum(grey(done), 1e-3)) ** .75    # and the lower one, which caught the light, not brighter than the rest
        done = done * (1 + where["lips"] * (over - 1))[:, None]
        told("lips", "by", gain.round(2))
    # The surface.
    s, normal = src.corners, n
    if src.normal is not None:
        sn, st = unit(sheet.take(s["normal"])), sheet.take(s["tangent"])
        bump = sample(src.normal, sheet.source_uv) * 2 - 1
        full = sn * bump[:, 2:] + st * bump[:, :1] + np.cross(sn, st) * s["bitangent_sign"][sheet.tri * 3][:, None] * bump[:, 1:2]
        normal = unit(n + (unit(full) - n) * w * np.clip(TONE["lines"], 0, 1.5))
    t = unit(sheet.t - n * (n * sheet.t).sum(1, keepdims=True))
    side = np.cross(n, t) * np.sign(sheet.sign)
    slope = np.stack([(normal * t).sum(1), (normal * side).sum(1)], 1) / np.maximum((normal * n).sum(1), .3)[:, None]
    slope = np.clip(slope, -1.2, 1.2)
    oily = np.maximum(where["nose"], np.exp(-((np.abs(home[:, 0]) - .035) / .02) ** 2 - ((home[:, 2] - .002) / .02) ** 2)) if k == 0 else 0 * where["nose"]
    height = np.zeros(len(home), np.float32)
    if src.normal is None:    # wrinkles as they are painted
        light_ = sheet.back(np.log(np.maximum(grey(done), 1e-3)), src.level)
        lines = np.clip(blur(light_, sheet.pixels(1.2)) - blur(light_, sheet.pixels(9)), -.35, .2)[sheet.seen]
        height += lines * .0009 * min(1, grey(src.tone) / .25) ** .5 * TONE["lines"] * w[:, 0] * (1 - .8 * where["lips"]) * ease(.006, .012, where["brow"])
    much = TONE["pores"] * (1 if src.normal is None else .35 * w[:, 0] + (1 - w[:, 0])) * (1 - .7 * where["lips"])
    height += (np.minimum(pits - .52, 0) * (.00011 + .00012 * oily) + creased * .00009) * much
    slope = slope + paint.slopes(sheet.back(height), sheet.back(sheet.at), sheet.seen)[sheet.seen]
    slope = slope * (1 - share * .7)
    # Gloss: the source's own where it has it, else what skin does.
    plain_rough = .52 - .09 * oily - .12 * where["lips"] + .10 * (sheet.slow(.02, 31, 2) - .5) + .10 * fine
    rough = plain_rough
    if src.rough is not None:
        own = np.clip(sample(src.rough, sheet.source_uv)[:, 1], .42, .75)
        if k == 0:
            src.gloss = np.median(own[sure > .9]) - .52
        rough = own * w[:, 0] + (plain_rough + src.gloss) * (1 - w[:, 0])
    rough = np.where(where["lips"] > 0, rough + where["lips"] * (np.minimum(rough, .40 + .10 * fine) - rough), rough)    # never dry
    rough = rough - .22 * ease(.0016, .0004, where["eye"])    # the wet edge of the lids
    rough = rough * (1 - share[:, 0]) + .56 * share[:, 0]
    if TONE["freckles"] and k == 0:
        spot = ease(.68, .80, noise(home, .0032, 51, 2)) * ease(.35, .65, sheet.slow(.025, 52, 2)) * np.exp(-((home[:, 2] - .010) / .028) ** 2) * (home[:, 1] < -.04) * TONE["freckles"]
        done = done * (1 - spot[:, None] * np.array((.22, .40, .50)))
    done = done * (1 - share) + theirs * (1 + grain * .6) * share
    done = done * (1 - deep[:, None] * np.array((.62, .74, .76)))
    save_tile(("face", "back")[k], sheet, done, slope, np.stack([np.clip(rough, .2, .9), .75 * (1 - .8 * deep), 1 - .8 * deep], 1).astype(np.float32))
    told("tile", k, "painted")


def save_tile(name, sheet, colour, slope, masks):
    back, seen = sheet.back, sheet.seen
    paint.save(OUT, f"{WHO}_{name}_colour", spread(paint.to_srgb(back(colour)), seen, 16))
    paint.save(OUT, f"{WHO}_{name}_normal", spread(paint.packed(back(slope)), seen, 16))
    m = spread(back(masks), seen, 16)
    paint.save(OUT, f"{WHO}_{name}_masks", m if len(m) <= 2048 else (m[::2, ::2] + m[1::2, ::2] + m[::2, 1::2] + m[1::2, 1::2]) / 4)


def toned(skin, tone, P, skins, uv):
    """The body's picture brought to the face's tone, its own spots and veins kept. Done twice it changes nothing more."""
    size = len(skin)
    at, seen = draw((uv.reshape(-1, 2) * size).astype(np.float32), np.arange(skins.size).reshape(-1, 3), (size, size), P[skins].reshape(-1, 3).astype(np.float32))
    slow = blur(np.concatenate([skin * seen[..., None], seen[..., None]], 2).astype(np.float32), size / 2048 * 40)
    slow = slow[..., :3] / np.maximum(slow[..., 3:], 1e-3)
    want = tone * (1 - ease(.25, .65, np.abs(at[..., 0]))[..., None] * np.array((.07, .08, .08)))    # hands and arms see more sun than a throat
    done = np.where(seen[..., None], skin * (want / np.maximum(slow, 1e-3)) * (np.maximum(slow, 1e-3) / np.median(slow[seen], 0)) ** .15, skin).astype(np.float32)
    return spread(done, seen, 16)    # or its old colour shines through at every seam


# --- Eyes, lashes, mouth ------------------------------------------------------------------------------------------------------------------

def paint_eye(size=1024):
    """One sheet for both eyes: white with veins, an iris with threads, a pupil. Measured on the plain head, in millimetres from the middle of the pupil."""
    f = np.nonzero(SLOT == SLOTS.index("eye"))[0]
    f = f[V[F[f][:, 0], 0] > 0]
    tri = np.concatenate([np.stack([F[f][:, j], *(F[f][:, k] for k in ks)], 1) for j, ks in ((0, (1, 2)),)] + [F[f][F[f][:, 3] >= 0][:, [0, 2, 3]]])
    uv = np.concatenate([UV[f][:, :3], UV[f][F[f][:, 3] >= 0][:, [0, 2, 3]]]).reshape(-1, 2)
    mid = pupils_of(V)[0]
    got, seen = draw((uv * size).astype(np.float32), np.arange(len(uv)).reshape(-1, 3), (size, size), V[tri.reshape(-1)].astype(np.float32))
    x, z = (got[..., 0] - mid[0]) * 1000, (got[..., 2] - mid[2]) * 1000
    r, turn = np.hypot(x, z), np.arctan2(z, x)
    rng = np.random.default_rng(9)
    threads = sum(rng.uniform(.5, 1) * np.sin(turn * k + rng.uniform(0, 6.28) + .35 * r * rng.uniform(-1, 1)) for k in rng.integers(18, 150, 26)) / 5
    threads = np.clip(threads, -1.4, 1.4)[..., None]
    base = np.array(SPEC["eyes"]["colour"])
    inner = ease(3.4, 2.2, r)[..., None]
    iris = base * (1 + .45 * threads) * (1 + .5 * ease(2.6, 4.8, r)[..., None]) * (1 - inner * .35) + inner * base * (.6, .35, .1)
    iris *= (1 - .82 * ease(4.6, 5.7, r))[..., None]
    white = np.array((.80, .725, .67)) * SPEC["eyes"]["white"] * (1 - .45 * ease(6.5, 12, r))[..., None]
    q = np.stack([x, z, 0 * x], 2).reshape(-1, 3) * .001
    veins = ease(.035, .0, np.abs(noise(q, .0045, 3, 3) - .5)).reshape(size, size) * ease(6.5, 11, r) * noise(q, .006, 4, 1).reshape(size, size)
    white = white * (1 - veins[..., None] * np.array((.10, .42, .42)))
    rim = ease(5.35, 6.15, r + .12 * threads[..., 0])[..., None]
    out = (iris * (1 - rim) + white * rim) * (.02 + .98 * ease(1.75, 2.05, r)[..., None])
    paint.save(OUT, WHO + "_eye_colour", spread(paint.to_srgb(out.astype(np.float32)), seen, 12))


def paint_lash(size=1024):
    """Six rows of lashes, each from its lid downwards: the three upper rows of both eyes, then the three lower."""
    a, rng = np.zeros((size, size), np.float32), np.random.default_rng(5)
    f = F[SLOT == SLOTS.index("lash")]
    uv = UV[SLOT == SLOTS.index("lash")][f >= 0]
    rows = np.floor((uv[:, 1] - .001) * 6).astype(int)
    yy = np.arange(size)
    for row in range(6):
        high, low = uv[rows == row, 1].max() * size, uv[rows == row, 1].min() * size
        upper = row >= 3
        for u0 in np.arange(4, size - 4, 9. if upper else 15.):
            long = rng.uniform(.55, .98) * (high - low)
            u, lean, wide = u0 + rng.normal(0, 2.5), rng.normal(0, 7), rng.uniform(1.0, 1.5) * (1 if upper else .8)
            pull = 6 * math.sin(u0 / 13 + row)    # they stand in small bunches
            for y in yy[int(max(0, high - long)):int(high) + 1]:
                g = (high - y) / long
                x = u + lean * g * g + pull * g * (1 if upper else .5)
                w = wide * max(0, 1 - g) ** .6
                xs = np.arange(int(x - w - 1), int(x + w + 2)).clip(0, size - 1)
                a[y, xs] = np.maximum(a[y, xs], np.clip(w + .5 - np.abs(xs + .5 - x), 0, 1) * min(1, 2.4 * (1 - g)))
    hair = SPEC["hair"].get("hair") or {}
    dark = np.array((.016, .011, .009)) * (1 + 2 * (hair.get("white") or 0))
    paint.save(OUT, WHO + "_lash_colour", np.concatenate([np.broadcast_to(paint.to_srgb(dark), (size, size, 3)), a[..., None]], 2).astype(np.float32))


def paint_mouth():
    """Gums and tongue on the left half of a sheet, the dark inside of the cheeks on the right; and the teeth."""
    for name, size in (("mouth", 1024), ("teeth", 512)):
        f = np.nonzero(SLOT == SLOTS.index(name))[0]
        tri = np.concatenate([F[f][:, :3], F[f][F[f][:, 3] >= 0][:, [0, 2, 3]]])
        uv = np.concatenate([UV[f][:, :3], UV[f][F[f][:, 3] >= 0][:, [0, 2, 3]]]).reshape(-1, 2)
        got, seen = draw((uv * size).astype(np.float32), np.arange(len(uv)).reshape(-1, 3), (size, size), V[tri.reshape(-1)].astype(np.float32))
        q = got[seen]
        deep = ease(-.095, -.060, q[:, 1])
        if name == "mouth":
            inside = np.nonzero(seen)[1] > size * .5
            c = np.where(inside[:, None], (.22, .055, .050), (.40, .125, .115)) * (1 + .3 * (noise(q, .003, 6, 2) - .5))[:, None]
            rough, light_ = np.full(len(q), .34), .8
        else:
            edge = ease(.006, .0, np.abs(q[:, 2] + .034))[:, None]    # clearer towards their edge
            c = np.array((.62, .545, .44)) * (1 - .10 * edge) * (1 + .10 * (noise(q, (.004, .004, .001), 6, 2) - .5))[:, None]
            rough, light_ = np.full(len(q), .26), .5
        shade = 1 - .75 * deep
        back = lambda v: (lambda a: (a.__setitem__(seen, v), a)[1])(np.zeros((size, size, v.shape[1]), np.float32))
        paint.save(OUT, f"{WHO}_{name}_colour", spread(paint.to_srgb(back(c * (.35 + .65 * shade)[:, None])), seen, 12))
        paint.save(OUT, f"{WHO}_{name}_masks", spread(back(np.stack([rough, np.full(len(q), light_), shade], 1)), seen, 12))
    y, x = np.mgrid[0:256, 0:256] / 255.
    return x, y


def paint_shade(size=256):
    """The soft shadow of the lids on the eye, on a strip that lies over it: dark at the lids, clear in the middle."""
    f = SLOT == SLOTS.index("shade")
    v, uv = F[f][F[f] >= 0], UV[f][F[f] >= 0]
    lid = np.linalg.norm(V[v][:, None] - V[:FACE][np.linalg.norm(V[:FACE, None] - MARK[36:48][None], axis=2).min(1) < .003][None], axis=2).min(1)
    f3 = np.concatenate([F[f][:, :3], F[f][F[f][:, 3] >= 0][:, [0, 2, 3]]])
    far = np.zeros(N, np.float32)
    far[v] = lid
    uv3 = np.concatenate([UV[f][:, :3], UV[f][F[f][:, 3] >= 0][:, [0, 2, 3]]]).reshape(-1, 2)
    got, seen = draw((uv3 * size).astype(np.float32), np.arange(len(uv3)).reshape(-1, 3), (size, size), far[f3.reshape(-1)][:, None])
    a = np.where(seen, .60 * ease(.0024, .0, got[..., 0]), 0)
    paint.save(OUT, WHO + "_shade_colour", np.concatenate([np.broadcast_to(paint.to_srgb(np.array((.10, .03, .025))), (size, size, 3)), spread(a[..., None].astype(np.float32), seen, 8)], 2).astype(np.float32))


# --- Expressions --------------------------------------------------------------------------------------------------------------------------

LOOKS_AT = dict(eyeLookUp=(20, 0), eyeLookDown=(-24, 0), eyeLookIn=(0, -26), eyeLookOut=(0, 26))    # degrees up, and out from the nose: as far as the lids go with them


def expressions(p, s, R, still):
    """How far each of the 53 moves every point. The kit moves the lids when the eyes turn, but not the eyes: they are turned here."""
    out = s * (E @ R.T)
    out[:, :SKIN] *= (1 - still)[None, :, None]    # the seam to the body stands still
    lash = of("lash")
    out[:, lash] = out[:, ROOT[lash]] + (out[:, lash] - out[:, ROOT[lash]]) * .8    # they are shorter now
    eyes = balls(p)
    for i, name in enumerate(KIT["names"]):
        kind, _, side = name.partition("_")
        if kind in LOOKS_AT:
            own, c, _ = eyes[side == "R"]
            up, away = (math.radians(a) for a in LOOKS_AT[kind])
            away *= 1 if side == "L" else -1
            Rx = np.array(((1, 0, 0), (0, math.cos(up), math.sin(up)), (0, -math.sin(up), math.cos(up))))
            Rz = np.array(((math.cos(away), -math.sin(away), 0), (math.sin(away), math.cos(away), 0), (0, 0, 1)))
            out[i, own] = (p[own] - c) @ (Rz @ Rx).T - (p[own] - c)
    return out


# --- On to the body -----------------------------------------------------------------------------------------------------------------------

def zipped(a, b, p):
    """Triangles between two rings of points about the neck, each in order round it."""
    turn = lambda ring: np.unwrap(np.arctan2(p[ring, 0], -(p[ring, 1] - p[a, 1].mean())))
    ways = []
    for ring in (a, b):
        t = turn(ring)
        if t[-1] < t[0]:
            ring, t = ring[::-1], t[::-1]
        first = int(np.argmin(np.abs((t + np.pi) % (2 * np.pi) - np.pi)))    # both start in front
        ring = np.concatenate([ring[first:], ring[:first]])
        t = turn(ring)
        ring, t = np.append(ring, ring[0]), np.append(t, t[0] + 2 * np.pi)
        ways.append((ring, np.maximum.accumulate(t)))
    (a, ta), (b, tb) = ways
    i = j = 0
    out = []
    while i < len(a) - 1 or j < len(b) - 1:
        if j == len(b) - 1 or i < len(a) - 1 and ta[i + 1] <= tb[j + 1]:
            out.append((a[i], b[j], a[i + 1]))
            i += 1
        else:
            out.append((a[i], b[j], b[j + 1]))
            j += 1
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    her, skeleton = the_body()
    P = places(her).astype(float) / 100
    slots = [m.name.split(".")[0] for m in her.data.materials]
    T, L = triangles(her)
    of_slot = np.empty(len(T), int)
    her.data.loop_triangles.foreach_get("material_index", of_slot)
    skins, cloths = T[of_slot == slots.index("skin")], T[of_slot != slots.index("skin")]
    skin_uv = corners(her, "UVMap")[L[of_slot == slots.index("skin")]]    # per corner of each triangle: at a seam one point has two places
    cloth_tree = BVHTree.FromPolygons([Vector(v) for v in P], [list(map(int, t)) for t in cloths]) if len(cloths) else BVHTree.FromPolygons([Vector((0, 0, -9)), Vector((1, 0, -9)), Vector((0, 1, -9))], [(0, 1, 2)])

    # The shape.
    src = the_source()
    src.colour, src.normal, src.rough = (src.picture(k) for k in ("colour", "normal", "rough"))
    want = np.array(((LOOK["apart"], 0, 0), (-LOOK["apart"], 0, 0))) + EYES
    w, s, R, t = bent(src.at, src.tris, src.normals, src.hairy, want, np.arange(0, FACE, 2), 28)
    lying = laid(s * (V + np.tensordot(w, I, 1)) @ R.T + t, src)
    told("the source is measured")
    like = like_their_body(P, skins) if LOOK["like_body"] else None
    p = somebody(w, s, R, t, lying, like)
    p, theirs, rim = necked(p, P, skins, cloth_tree)
    told("the shape is made")

    # The colours. First the face, then the body in its tone, then the neck, which goes over from one to the other.
    size = 4096 if src.colour.shape[0] >= 4096 else 2048
    plain = object_of(lying, np.nonzero(SLOT < 2)[0], "plain")
    src.corners = corners_of(src.o, "src")
    surveyed(plain, src)
    path = os.path.join(OUT, WHO + "_skin_colour.png")
    jaw = src.tone / grey(src.tone) * (grey(src.jaw) * grey(src.tone)) ** .5 * .5 + src.jaw * .5    # the jaw alone has beard and shade in it: arms came out greyer than the face
    skin = toned(paint.to_light(pixels(path)), jaw * src.gain * TONE["light"], P, skins, skin_uv)
    paint.save(OUT, WHO + "_skin_colour", paint.to_srgb(skin))
    tri, b, _ = nearest(P.astype(np.float32), skins.astype(np.int32), p[:SKIN].astype(np.float32))
    beside = sample(blur(skin, 8), (skin_uv[tri] * b[..., None]).sum(1))
    fade = theirs.copy()
    fade[rim] = 1
    blend = np.pad(np.concatenate([beside, fade[:, None]], 1), ((0, N - SKIN), (0, 0)))
    hollow = hollows(p)
    for k in (0, 1):
        tile(k, plain, src, size if k == 0 else 2048, blend, hollow)
    paint_eye()
    paint_lash()
    paint_mouth()
    paint_shade()
    for o in (plain, src.o):
        bpy.data.objects.remove(o)
    told("the pictures are painted")

    # One mesh: the body without its old head, the new one, and a ring of triangles between them.
    names = [g.name for g in her.vertex_groups]
    pull_old = np.zeros((len(P), len(names)))
    for v in her.data.vertices:
        for g in v.groups:
            pull_old[v.index, g.group] = g.weight
    tree = KDTree(len(np.unique(skins)))
    for n in np.unique(skins):
        tree.insert(P[n], int(n))
    tree.balance()
    pull = np.zeros((N, len(names)))
    for n in range(SKIN):
        near = tree.find_n(p[n], 4)
        k = np.array([1 / (d + .002) for *_, d in near])
        pull[n] = (pull_old[[j for _, j, _ in near]] * k[:, None]).sum(0) / k.sum()
    pull[:SKIN] = soft(pull[:SKIN], NET, 4)
    whole = np.ones(N)
    whole[:SKIN] = ease(-.030, .010, p[:SKIN, 2] - (1.558 + .25 * np.clip(p[:SKIN, 1], -.1, .05)))
    pull *= 1 - whole[:, None]
    pull[:, names.index("head")] += whole
    pull = limit(pull / np.maximum(pull.sum(1, keepdims=True), 1e-6))

    outfit = her.copy()
    outfit.data = her.data.copy()
    bpy.context.scene.collection.objects.link(outfit)
    outfit.name = outfit.data.name = WHO + "_outfit"

    def only(o, wanted):
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if (slots[f.material_index] in ("clothes", "shoes")) != wanted], context="FACES")
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        bm.to_mesh(o.data)
        bm.free()
        for i in reversed(range(len(o.data.materials))):
            if (slots[i] in ("clothes", "shoes")) != wanted:
                o.data.materials.pop(index=i)
    only(outfit, True)
    only(her, False)

    q = places(her).astype(float) / 100
    tri, b, off = nearest(p[:SKIN].astype(np.float32), SKIN_TRI, q.astype(np.float32))
    on_rim = np.isin(SKIN_TRI[tri], rim)
    beside_rim = np.min([np.linalg.norm(q - p[i], axis=1) for i in rim], axis=0) < .010    # nor slivers along the seam
    under = ((b * ~on_rim).sum(1) > .02) & (off < .05) | beside_rim | (q[:, 2] > 1.58)
    bm = bmesh.new()
    bm.from_mesh(her.data)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.verts[i] for i in np.nonzero(under & (q[:, 2] > 1.38) & (np.abs(q[:, 0]) < .16))[0]], context="VERTS")
    for _ in range(20):    # where the edge touches itself it cannot be sewn
        bad = [v for v in bm.verts if v.co.z > 130 and (not v.link_faces or sum(e.is_boundary for e in v.link_edges) > 2)]
        if not bad:
            break
        bmesh.ops.delete(bm, geom=bad, context="VERTS")
    islands = sorted(pieces(bm), key=len)
    bmesh.ops.delete(bm, geom=[v for i in islands[:-1] if min(v.co.z for v in i) > 130 for v in i], context="VERTS")
    bm.to_mesh(her.data)
    bm.free()
    count = len(her.data.vertices)

    head = object_of(p, np.arange(len(F)), "head")
    put(head, p * 100)
    morphs = expressions(p, s, R, theirs)
    head.shape_key_add(name="Basis")
    for name, d in zip(KIT["names"], morphs):
        key = head.shape_key_add(name=name)
        key.data.foreach_set("co", ((p + d) * 100).astype(np.float32).ravel())
        key.value = 0
    for j, n in enumerate(names):
        g = head.vertex_groups.new(name=n)
        for v in np.nonzero(pull[:, j] > .004)[0]:
            g.add([int(v)], float(pull[v, j]), "REPLACE")
    n = normals(p)
    parts = np.tile((0., 0, 0, 1), (N, 1))
    low = np.nonzero(p[:SKIN, 2] < 1.56)[0]
    parts[low, 0] = covered(p[low], n[low], cloth_tree)
    head.data.color_attributes.new("Parts", "FLOAT_COLOR", "POINT").data.foreach_set("color", parts.astype(np.float32).ravel())
    her.shape_key_add(name="Basis")
    custom = np.empty(len(her.data.loops) * 3, np.float32)
    her.data.corner_normals.foreach_get("vector", custom)
    alone(head, her)
    bpy.ops.object.join()
    q = places(her).astype(float) / 100
    new = np.arange(N) + count
    assert np.allclose(q[new], p, atol=1e-4), "the head's points have moved in the list"
    body_tri = triangles(her)[0]
    body_tri = body_tri[(body_tri < count).all(1)]
    loops = [l for l in rim_of(body_tri, count) if q[l, 2].mean() > 1.36 and np.abs(q[l, 0]).max() < .25]
    if not loops:
        raise SystemExit("STOP: the body has no open neck to sew the head to")
    ring = np.array(max(loops, key=len))
    band = zipped(new[rim], ring, q)
    bm = bmesh.new()
    bm.from_mesh(her.data)
    bm.verts.ensure_lookup_table()
    uv, slot = bm.loops.layers.uv["UVMap"], [m.name.split(".")[0] for m in her.data.materials].index("skin")
    middle = np.array([q[list(v)].mean(0) for v in band])
    under_it = nearest(P.astype(np.float32), skins.astype(np.int32), middle.astype(np.float32))[0]

    def on_sheet(v, t):
        """Places on the body's sheet for a triangle beside one of the body's own: the same shape, shrunk until it lies inside that one. Past its edge may lie another part of the sheet."""
        A, B, C = P[skins[t]]
        shares = np.linalg.lstsq(np.stack([B - A, C - A], 1), (q[list(v)] - A).T, rcond=None)[0].T
        off = shares - shares.mean(0)
        shares = 1 / 3 + off / max(1e-9, 3.2 * max(-off.min(), off.sum(1).max()))
        return dict(zip(v, skin_uv[t, 0] + shares @ (skin_uv[t, 1:] - skin_uv[t, 0])))
    for v, tri in zip(band, under_it):
        c = np.cross(q[v[1]] - q[v[0]], q[v[2]] - q[v[0]])
        v = v if c @ (q[list(v)].mean(0) - (0, 0, 1.36)) > 0 else v[::-1]
        try:
            f = bm.faces.new([bm.verts[int(i)] for i in v])
        except ValueError:
            continue
        f.material_index, f.smooth = slot, True
        spots = on_sheet(v, tri)
        for l in f.loops:
            l[uv].uv = spots[l.vert.index]
    bm.to_mesh(her.data)
    bm.free()
    print("SEWN", len(rim), "points to", len(ring), "with", len(band), "triangles")

    # The body keeps the shading it had, the head its own, and at the seam it is one surface.
    her.data.update()
    flat = np.empty(len(her.data.vertices) * 3, np.float32)
    her.data.vertices.foreach_get("normal", flat)
    flat = flat.reshape(-1, 3)
    at = np.empty(len(her.data.loops), int)
    her.data.loops.foreach_get("vertex_index", at)
    shading = flat[at].copy()
    first = len(custom) // 3
    old = np.ones(len(at), bool)
    old[first:] = False
    near_ring = np.isin(at, ring)
    shading[:first] = np.where(near_ring[:first, None], shading[:first], custom.reshape(-1, 3))
    her.data.normals_split_custom_set(unit(shading))
    for key in her.data.shape_keys.key_blocks:
        key.value = 0

    order = ["skin", *SLOTS]
    mats = [m.name.split(".")[0] for m in her.data.materials]
    index = np.empty(len(her.data.polygons), np.int32)
    her.data.polygons.foreach_get("material_index", index)
    index = np.array([order.index(m) for m in mats])[index]
    her.data.materials.clear()
    for n in order:
        her.data.materials.append(bpy.data.materials.get(n) or bpy.data.materials.new(n))
    her.data.polygons.foreach_set("material_index", index.astype(np.int32))
    for o in (her, outfit):
        o.parent = skeleton
        o.modifiers.clear()
        o.modifiers.new("Armature", "ARMATURE").object = skeleton

    region = zone(V[:SKIN])
    region = np.stack([region["scalp"], ease(.009, .004, region["brow"]), region["lips"], region["ear"], ease(.005, .001, region["eye"])], 1)
    np.savez_compressed(os.path.join(OUT, WHO + "_face.npz"), P=p.astype(np.float32), F=F, UV=UV, tile=np.where(SLOT < 2, SLOT, -1), part=SLOT, names=SLOTS, region=region.astype(np.float32), regions=("scalp", "brows", "lips", "ears", "lids"),
                        plain=V.astype(np.float32), normal=normals(p).astype(np.float32))
    export(OUT, WHO + "_outfit", outfit, skeleton)
    os.remove(os.path.join(OUT, WHO + "_outfit.blend"))
    export(OUT, WHO, her, skeleton)
    tris = {m: 0 for m in order}
    for f in her.data.polygons:
        tris[order[f.material_index]] += len(f.vertices) - 2
    told("FACE", WHO, "head", sum(v for k, v in tris.items() if k != "skin"), "triangles", tris, "expressions", len(her.data.shape_keys.key_blocks) - 1)


if __name__ == "__main__":
    main()

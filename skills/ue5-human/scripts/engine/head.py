"""A photoreal head from one AI-made person, on the body body.py made.

The source's head is stood upright (sources.py), scaled and put where the person's own eyes are, reshaped, and joined to a neck of our own that is laid on their body
and runs down into the collar: the two are filled as one solid, so there is no seam between them. Its hair is the source's own. All of it is then made light, baked to
one sheet and coloured to match their hands.

Run by human.py: blender -b --factory-startup -P head.py -- <assets folder> <out folder> <person file>
Reads <out>/<who>_body.blend. Writes <who>.blend, <who>.fbx and <who>_head_{colour,normal,masks}.png.
"""
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(line_buffering=True)
import paint
import person
import sources
from mesh import alone, corners_of, covered, edges, export, gpu, limit, note, noted, part, pieces, pixels, places, put, soft, tree_from
from raster import draw, noise, sample, spread

FOLDER, OUT, FILE = sys.argv[sys.argv.index("--") + 1:]
WHO, SPEC = person.load(FILE)
KIT = SPEC["head"]
scene = bpy.context.scene

ease = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
bump = lambda q, at, wide: np.exp(-(((q - np.array(at)) / np.array(wide)) ** 2).sum(1))
light = lambda a: np.where(a <= .04045, a / 12.92, ((np.maximum(a, 0) + .055) / 1.055) ** 2.4).astype(np.float32)
srgb = lambda a: np.where(a <= .0031308, a * 12.92, 1.055 * np.maximum(a, 1e-6) ** (1 / 2.4) - .055)
grey = lambda a: a @ np.array((.2126, .7152, .0722), np.float32)
SIZE = 2048

LONG = bool(KIT.get("long"))    # hair that hangs below the cut
LINES = bool(KIT.get("lines"))    # the lines of a face of fifty or more
EYES = person.EYES

# --- The person as they are ---------------------------------------------------------------------------------------------------------------
bpy.ops.wm.open_mainfile(filepath=os.path.join(OUT, WHO + "_body.blend"))
scene = bpy.context.scene
her, skeleton = bpy.data.objects[WHO], bpy.data.objects["root"]
if "fine" in bpy.data.objects:
    bpy.data.objects.remove(bpy.data.objects["fine"])
P = places(her).astype(float) / 100
slots = [m.name.split(".")[0] for m in her.data.materials]
tris_of = lambda k: [tuple(f.vertices) for f in her.data.polygons if slots[f.material_index] == k]
skins, cloths = tris_of("skin"), tris_of("clothes")
V_ = [Vector(v) for v in P]
old_skin, cloth_tree = BVHTree.FromPolygons(V_, skins), BVHTree.FromPolygons(V_, cloths)
body_tree_ = BVHTree.FromPolygons(V_, skins + cloths)
skin_points = np.unique(np.concatenate([np.array(f) for f in skins]))
names = [g.name for g in her.vertex_groups]
old = np.zeros((len(P), len(names)))
for v in her.data.vertices:
    for g in v.groups:
        old[v.index, g.group] = g.weight

# --- The source, brought to their size and place --------------------------------------------------------------------------------------------
folder = os.path.join(FOLDER, "sources", SPEC["source"])
src, S, e, hairy, waste, throat, nape = sources.fitted(folder, KIT)
X, Y, Z = S.T
hairy = soft(1. * (hairy if LONG else hairy & ~waste), e, 14)    # a cropped head's edge fades over a centimetre
note(src, "hairy", np.stack([hairy, np.maximum(waste, soft(1. * waste, e, 2)), 0 * hairy], 1))

# --- Reshaped: nobody keeps the source's face quite as it was ----------------------------------------------------------------------------------
F = np.stack([np.abs(X), Y, Z], 1)
out_ = np.stack([np.sign(X), 0 * X, 0 * X], 1)
move = np.zeros_like(S)
nose = S[(np.abs(X) < .02) & (Z > EYES[2] - .075) & (Z < EYES[2] - .015)]
nose = nose[np.argmin(nose[:, 1])]
near = lambda dx, dy, dz, wide: bump(F, (dx, nose[1] + dy, nose[2] + dz), wide)[:, None]
for (o_, b_, u_), at_, wide_ in KIT.get("moves", ()):
    move += (out_ * o_ + np.array((0, b_, u_))) * near(*at_, wide_)
S = S + soft(move, e, 2)
if KIT.get("close"):    # an open smile closed: the lips meet over the teeth, the corners come down and in
    xs_, over_, under_, meet_ = KIT["close"]
    x_, z_ = S[:, 0], S[:, 2]
    up_, lo_ = np.interp(x_, xs_, over_), np.interp(x_, xs_, under_)
    here_ = ease(-.055, -.070, S[:, 1]) * ease(.050, .036, np.abs(x_))
    move = np.zeros_like(S)
    move[:, 2] = np.where(z_ > up_, (meet_ - up_) * ease(.013, .001, z_ - up_), np.where(z_ < lo_, (meet_ - lo_) * ease(.026, .002, lo_ - z_), meet_ - z_)) * here_
    move[:, 2] -= .0013 * ease(.010, .027, np.abs(x_)) * ease(.012, .003, np.abs(z_ - (up_ + lo_) / 2)) * here_    # corners below the middle
    puff_ = np.exp(-((np.abs(x_) - .040) / .016) ** 2 - ((z_ - EYES[2] + .038) / .016) ** 2) * ease(-.030, -.055, S[:, 1])    # the cheeks a smile pushes up, let down
    move += np.stack([-np.sign(x_) * .0015, 0 * x_ + .0042, 0 * x_ - .0050], 1) * puff_[:, None]
    move[:, 0] += -x_ * .12 * ease(.022, .004, np.abs(z_ - (up_ + lo_) / 2)) * here_
    move[:, 1] += .004 * ((z_ < up_) & (z_ > lo_)) * here_ - .0022 * (np.exp(-((z_ - up_ - .004) / .004) ** 2) + 1.2 * np.exp(-((z_ - lo_ + .005) / .005) ** 2)) * ease(.026, .012, np.abs(x_)) * here_
    S = S + soft(move, e, 1)
    fold_ = ease(.017, .023, np.abs(x_)) * ease(.052, .044, np.abs(x_)) * ease(meet_ - .020, meet_ - .012, z_) * ease(meet_ + .034, meet_ + .024, z_) * ease(-.045, -.060, S[:, 1])    # the folds a smile leaves from nose to mouth
    S = S + (soft(S, e, 14) - S) * fold_[:, None] * .8
if KIT.get("comb"):    # lumpy curls combed out into a smooth bob
    S = soft(S, e, KIT["comb"], still=~((hairy > .6) & (S[:, 2] < EYES[2] + .035) & ((S[:, 1] > -.045) | (np.abs(S[:, 0]) > .056))))
if not KIT.get("comb"):    # the source's crop sits proud of the bald crown: the ledge between them is smoothed away
    ledge_ = (Z > EYES[2] + .02) & (hairy > .03) & (hairy < .97)
    S = soft(S, e, 40, still=soft(1. * ledge_, e, 4) < .05)
# and so is his nape, which flared out over the collar; and a lump beside it, pulled in to a round neck
free_ = 1 - hairy if KIT.get("down") else 1    # long hair hangs straight on past the neck
S[:, 1] -= np.maximum(0, S[:, 1] - .010) * .30 * ease(1.66, 1.60, S[:, 2]) * free_
low_ = ease(EYES[2] - .060, EYES[2] - .080, S[:, 2]) * ease(-.045, -.020, S[:, 1]) * free_
r = np.hypot(S[:, 0], S[:, 1] + .010)
most = np.interp(S[:, 2], (1.50, 1.56, 1.60), (.056, .059, .066))
S[:, :2] = np.array((0, -.010)) + (S[:, :2] - np.array((0, -.010))) * (1 + (np.minimum(1, (most + .25 * np.maximum(0, r - most)) / np.maximum(r, .01)) - 1) * low_)[:, None]
S = soft(S, e, 10, still=low_ < .05)

# --- The neck: a tube laid on the old one, that takes the shape of the source's where that is cut off ---------------------------------------------------
if KIT.get("drape"):    # long hair lies on the shoulders, chest and back, outside the clothes
    for turn_ in range(3):
        for i in np.nonzero((hairy > .5) & (S[:, 2] < 1.545) & (S[:, 2] > KIT.get("down", 1.44) - .03))[0]:
            at_, out_v, _, far_ = body_tree_.find_nearest(Vector(S[i]))
            if at_ is None or far_ > .12:
                continue
            up_ = (Vector(S[i]) - at_).dot(out_v)
            if up_ < .010:
                S[i] = np.array(at_ + out_v * .012)
        S = soft(S, e, 6, still=~((hairy > .5) & (S[:, 2] < 1.56)))
put(src, S)
tree = tree_from(src)
axis = lambda z_: np.interp(z_, (1.36, 1.40, 1.50, 1.56, 1.60), (.0, -.005, -.015, -.022, -.025))
cut_z = lambda y_: np.interp(y_, (throat[1], nape[1]), (throat[2], nape[2]))    # beyond the two points it goes on level


def rim(q_):
    """How low the new neck reaches: below the edge of the collar."""
    r = np.interp(np.abs(q_[:, 0]), (0, .03, .05, .075, .10), (1.392, 1.395, 1.405, 1.450, 1.50)) + KIT["low"]
    return np.where(q_[:, 1] > .02, np.interp(q_[:, 1], (.02, .05), (1.475, 1.495)) + (KIT["low"] * .3), r)


ROUND, UP = 180, 70
grid_ = np.zeros((UP, ROUND, 3))
for j in range(ROUND):
    t_ = math.tau * j / ROUND
    d = np.array((math.sin(t_), -math.cos(t_), 0))

    def body_at(z_):
        o_ = np.array((0, axis(z_), z_))
        hit = old_skin.ray_cast(Vector(o_ + d * .032), Vector(d), .3)[0]    # past the gullet
        return np.linalg.norm(np.array(hit) - o_) if hit is not None else np.nan

    def source_at(z_):
        o_ = np.array((0, axis(z_), z_))
        got = []
        at_ = Vector(o_)
        for _ in range(6):
            hit, n_, _, far = tree.ray_cast(at_, Vector(d), .16)
            if hit is None:
                break
            got.append(np.linalg.norm(np.array(hit) - o_))
            at_ = hit + Vector(d) * 1e-4
        got = [g for g in got if (KIT).get("neck", (.035, .112))[0] < g < (KIT).get("neck", (.035, .112))[1]]
        return got[0] if got else np.nan
    low_ = 1.40
    for _ in range(12):
        low_ = float(rim((np.array((0, axis(low_), 0)) + d * min(.14, np.nan_to_num(body_at(low_), nan=.14)))[None])[0])
    high_ = 1.52
    for _ in range(12):
        r = np.nan_to_num(source_at(high_), nan=.055)
        high_ = float(cut_z(axis(high_) + d[1] * r))
    zs = np.linspace(low_, high_ + .008 + (0), UP)
    mine = np.array([body_at(z_) for z_ in zs])
    zz = np.arange(UP)
    ok = ~np.isnan(mine) & (mine < (.15 if d[1] < .2 or not (LONG) else .080))    # not the shoulders
    mine = np.interp(zz, zz[ok], mine[ok]) if ok.any() else np.full(UP, .06)
    theirs = np.array([source_at(z_) for z_ in zs])
    ok = ~np.isnan(theirs)
    theirs = np.interp(zz, zz[ok], theirs[ok]) if ok.any() else mine
    share_ = ease(high_ - (.045), high_ - .002, zs)
    r = mine * (1 - share_) + theirs * share_
    grid_[:, j] = np.stack([d[0] * r, axis(zs) + d[1] * r, zs], 1)
for _ in range(6):    # no jumps from one ray to the next
    grid_ = grid_ * .5 + (np.roll(grid_, 1, 1) + np.roll(grid_, -1, 1)) * .25
    grid_[1:-1] = grid_[1:-1] * .5 + (grid_[:-2] + grid_[2:]) * .25
room_ = np.full((UP, ROUND), .5)    # and never out through the collar
for i in range(UP):
    for j in range(ROUND):
        t_, z_ = math.tau * j / ROUND, grid_[i, j, 2]
        d, o_ = Vector((math.sin(t_), -math.cos(t_), 0)), Vector((0, axis(z_), z_))
        hit = cloth_tree.ray_cast(o_ + d * .03, d, .1)[0]
        if hit is not None:
            room_[i, j] = (hit - o_).length - ((.005))
r_now = np.hypot(grid_[..., 0], grid_[..., 1] - axis(grid_[..., 2]))
less = np.minimum(0, room_ - r_now)
low_less = less.copy()
for _ in range(10):
    low_less = np.minimum(less, low_less * .5 + (np.roll(low_less, 1, 1) + np.roll(low_less, -1, 1) + np.vstack([low_less[:1], low_less[:-1]]) + np.vstack([low_less[1:], low_less[-1:]])) * .125)
low_less[-6:] = 0
k_in = (r_now + low_less) / r_now
grid_[..., 0] *= k_in
grid_[..., 1] = axis(grid_[..., 2]) + (grid_[..., 1] - axis(grid_[..., 2])) * k_in
print("COLLAR takes in", (low_less < -.001).sum(), "by", (-low_less).max().round(4))
v = [tuple(q) for q in grid_.reshape(-1, 3)] + [tuple(grid_[0].mean(0) + (0, 0, .01)), tuple(grid_[-1].mean(0))]
f = [(i * ROUND + j, i * ROUND + (j + 1) % ROUND, (i + 1) * ROUND + (j + 1) % ROUND, (i + 1) * ROUND + j) for i in range(UP - 1) for j in range(ROUND)]
f += [((j + 1) % ROUND, j, UP * ROUND) for j in range(ROUND)] + [((UP - 1) * ROUND + j, (UP - 1) * ROUND + (j + 1) % ROUND, UP * ROUND + 1) for j in range(ROUND)]
me = bpy.data.meshes.new("tube")
me.from_pydata(v, [], f)
tube = bpy.data.objects.new("tube", me)
scene.collection.objects.link(tube)
tube_tree = tree_from(tube)
print("NECK", grid_[0, 0].round(3), grid_[-1, 0].round(3), "back", grid_[0, ROUND // 2].round(3), grid_[-1, ROUND // 2].round(3))

# --- What of the source stays: the head down to the cut, and hair that hangs below it --------------------------------------------------------------
below = S[:, 2] - cut_z(S[:, 1])
if LONG:
    ends_ = np.arctan2(S[:, 0], -S[:, 1])    # `ends`: locks of uneven length, not one straight cut
    ends_ = (KIT).get("ends", 0) * (np.sin(ends_ * 7) + .8 * np.sin(ends_ * 17 + 1))
    lock = (hairy > .5) & (S[:, 2] > (KIT.get("down", 1.44)) + ends_)
    keep = (below > 0) | lock
else:
    keep = below > 0
wide_ok = np.hypot(S[:, 0], S[:, 1] + .02) < (.21 if LONG else .165)
keep &= wide_ok & ~waste
if not LONG:    # not the shoulders of his shirt
    keep &= (S[:, 2] > EYES[2] - .095) | (np.abs(S[:, 0]) < (.082))
if KIT.get("tail"):    # a ponytail's loose wisps, thinner than this, are cut off: they stand out as wires
    tris_ = [tuple(f.vertices) for f in src.data.polygons]
    all_ = BVHTree.FromPolygons([Vector(v) for v in S], tris_)
    out_n = np.zeros_like(S)
    for f in tris_:
        a_ = np.cross(S[f[1]] - S[f[0]], S[f[2]] - S[f[0]])
        out_n[list(f)] += a_
    out_n /= np.maximum(1e-12, np.linalg.norm(out_n, axis=1, keepdims=True))
    thin_ = np.zeros(len(S))
    for i in np.nonzero(keep & ((S[:, 1] > .060) | (S[:, 1] > .035) & (S[:, 2] < EYES[2] - .07)) & (S[:, 2] < EYES[2] + .06))[0]:
        far_ = all_.ray_cast(Vector(S[i] - out_n[i] * .0002), Vector(-out_n[i]), KIT["tail"])[3]
        thin_[i] = far_ is not None
    thin_ = soft(thin_, e, 6) > .3
    print("WISPS cut", thin_.sum())
    keep &= ~thin_
solid = part(src, keep, "solid")
if not LONG:    # a level edge
    bm = bmesh.new()
    bm.from_mesh(solid.data)
    slope_ = (throat[2] - nape[2]) / (nape[1] - throat[1])
    n_ = Vector((0, slope_, 1)).normalized()
    bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=Vector((0, *throat[1:])) + n_ * .0015, plane_no=n_, clear_inner=True)
    bm.to_mesh(solid.data)
    bm.free()
bm = bmesh.new()
bm.from_mesh(solid.data)
lumps = sorted(pieces(bm), key=len)
for lump in lumps[:-1]:
    if len(lump) < 300:
        bmesh.ops.delete(bm, geom=list(lump), context="VERTS")
bmesh.ops.holes_fill(bm, edges=[d for d in bm.edges if d.is_boundary], sides=0)
left = {d for d in bm.edges if d.is_boundary}    # what that could not close is closed as a fan
while left:
    todo, loop = [left.pop()], []
    while todo:
        d = todo.pop()
        loop.append(d)
        for v in d.verts:
            for d2 in v.link_edges:
                if d2 in left:
                    left.remove(d2)
                    todo.append(d2)
    ends_ = {v for d in loop for v in d.verts}
    hub = bm.verts.new(sum((v.co for v in ends_), Vector()) / len(ends_))
    for d in loop:
        bm.faces.new((*d.verts, hub))
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
bmesh.ops.triangulate(bm, faces=[x for x in bm.faces if len(x.verts) > 4])
print("SOLID", len(bm.verts), "open edges", sum(d.is_boundary for d in bm.edges))
bm.to_mesh(solid.data)
bm.free()
alone(tube, solid)
bpy.ops.object.join()
new = bpy.context.view_layer.objects.active
new.name = "new"
alone(new)
new.data.remesh_voxel_size = .0014
new.data.remesh_voxel_adaptivity = 0
new.data.use_remesh_fix_poles = False
bpy.ops.object.voxel_remesh()
q, e = places(new).astype(float), edges(new)
print("REMESH", len(q), q.min(0).round(3), q.max(0).round(3))

# Back on to the source and the tube themselves, which are finer than the filling.
src_tree = tree_from(src)
was = q.copy()
kind_ = np.zeros(len(q))    # 1 where it is the source's skin or hair
for n in range(len(q)):
    a_, _, _, da = src_tree.find_nearest(Vector(q[n]))
    b_, _, _, db = tube_tree.find_nearest(Vector(q[n]))
    if q[n, 2] < cut_z(q[n, 1]) + .002 and db < .003:
        q[n] = b_
    elif da < .0025:
        q[n], kind_[n] = a_, 1
kind_ = np.where((q[:, 2] > cut_z(q[:, 1]) + .001) | (kind_ > .5), 1, 0)
q = was + soft(q - was, e, 1)
seam = ease(.012, .003, np.abs(q[:, 2] - cut_z(q[:, 1]))) * (np.hypot(q[:, 0], q[:, 1] - .01) < .09)
q = q + (soft(q, e, 30, still=seam < .02) - q) * seam[:, None]

calm = 1 - ease(-.040, -.060, q[:, 1]) * ease(EYES[2] - .135, EYES[2] - .115, q[:, 2])    # what is not face or ear needs no finer shape than the light one can hold
calm *= 1 - ease(.064, .068, np.abs(q[:, 0])) * (q[:, 1] > -.05) * (q[:, 1] < .035) * (q[:, 2] > EYES[2] - .08) * (q[:, 2] < EYES[2] + .04)
q = q + (soft(q, e, 8 if not LONG else 2) - q) * soft(calm, e, 4)[:, None]
put(new, q)

# The bottom of the filling goes: only the outside of the neck stays.
new.data.update()
nn = np.empty(len(q) * 3, np.float32)
new.data.vertices.foreach_get("normal", nn)
nn = nn.reshape(-1, 3)
lowest = rim(q)
inner = (q[:, 2] < lowest + .004) | (nn[:, 2] < -.75) & (q[:, 2] < lowest + .014) & (np.hypot(q[:, 0], q[:, 1]) < .13)
if KIT.get("ends"):    # hair past the collar is no neck: it is not cut off with it
    for n in np.nonzero(inner)[0]:
        inner[n] = tube_tree.find_nearest(Vector(q[n]))[3] < .012
note(new, "from", np.repeat(kind_[:, None], 3, 1))
trimmed = part(new, ~inner, "trimmed")
bpy.data.objects.remove(new)
new = trimmed
bm = bmesh.new()
bm.from_mesh(new.data)
for lump in sorted(pieces(bm), key=len)[:-1]:
    bmesh.ops.delete(bm, geom=list(lump), context="VERTS")
bm.to_mesh(new.data)
bm.free()

# --- The light one and its sheet ------------------------------------------------------------------------------------------------------------------
sheet = part(new, np.ones(len(new.data.vertices), bool), "sheet")
alone(sheet)
q = places(sheet).astype(float)
g = sheet.vertex_groups.new(name="plain")
faceish = ease(-.045, -.075, q[:, 1]) * ease(EYES[2] - .135, EYES[2] - .115, q[:, 2]) * ease(EYES[2] + .05, EYES[2] + .03, q[:, 2])
earish = (np.abs(q[:, 0]) > .066) & (q[:, 1] > -.03) & (q[:, 1] < .06) & (q[:, 2] > EYES[2] - .07) & (q[:, 2] < EYES[2] + .03)
for n, v in enumerate(np.maximum(faceish, .7 * earish * (not LONG))):
    g.add([n], float(1 - .40 * v), "REPLACE")
m = sheet.modifiers.new("d", "DECIMATE")
m.ratio, m.use_collapse_triangulate = KIT["tris"] / sum(len(f.vertices) - 2 for f in sheet.data.polygons), True
m.vertex_group, m.vertex_group_factor = "plain", 1
bpy.ops.object.modifier_apply(modifier="d")
sheet.vertex_groups.clear()
bm = bmesh.new()
bm.from_mesh(sheet.data)
bmesh.ops.dissolve_degenerate(bm, dist=.0006, edges=bm.edges[:])
bmesh.ops.triangulate(bm, faces=[x for x in bm.faces if len(x.verts) > 3])
for _ in range(3):    # slivers and flipped faces show as dark scratches
    bm.normal_update()
    bad = [x for x in bm.faces if x.calc_area() < .06 * max(d.calc_length() for d in x.edges) ** 2 or any(x.normal.dot(y_.normal) < -.2 for d in x.edges for y_ in d.link_faces)]
    near_bad = {y_ for x in bad for v in x.verts for y_ in v.link_faces}
    bmesh.ops.beautify_fill(bm, faces=list(near_bad), edges=[d for d in {d for x in near_bad for d in x.edges} if len(d.link_faces) == 2 and all(y_ in near_bad for y_ in d.link_faces)], method="ANGLE")
    bm.normal_update()
    flipped = {v for x in bm.faces if any(x.normal.dot(y_.normal) < -.2 for d in x.edges for y_ in d.link_faces) for v in x.verts if not v.is_boundary}
    bmesh.ops.smooth_vert(bm, verts=list(flipped), factor=.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
print("SLIVERS left", len(bad), "flipped", len(flipped))
bm.to_mesh(sheet.data)
bm.free()
sheet.data.materials.clear()
while sheet.data.uv_layers:
    sheet.data.uv_layers.remove(sheet.data.uv_layers[0])
sheet.data.uv_layers.active = sheet.data.uv_layers.new(name="UVMap")
mid_ = np.array([f.center for f in sheet.data.polygons])
group = np.where((mid_[:, 1] < -.02) & (mid_[:, 2] > EYES[2] - .14) & (mid_[:, 2] < EYES[2] + .06), 0, 1)
for k_ in range(2):
    bpy.ops.object.mode_set(mode="OBJECT")
    sheet.data.polygons.foreach_set("select", group == k_)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=.003, area_weight=.3)
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.select_all(action="SELECT")
bpy.ops.uv.average_islands_scale()
bpy.ops.object.mode_set(mode="OBJECT")
flat_uv = np.empty(len(sheet.data.loops) * 2, np.float32)
sheet.data.uv_layers.active.data.foreach_get("uv", flat_uv)
size_ = np.repeat(np.array((1.7, 1))[group], [len(f.vertices) for f in sheet.data.polygons])
sheet.data.uv_layers.active.data.foreach_set("uv", (flat_uv.reshape(-1, 2) * size_[:, None]).astype(np.float32).ravel())
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.select_all(action="SELECT")
bpy.ops.uv.pack_islands(margin=.003)
bpy.ops.object.mode_set(mode="OBJECT")
sheet.data.shade_smooth()


def take(o, spots, folder, more=()):
    """Colour, roughness and bumped normal of the nearest place on o, any notes it carries, and how far off it was."""
    pics = {}
    for k, plain in (("baseColor", None), ("normal", (.5, .5, 1)), ("metallicRoughness", (0, .55, 0))):    # many scans have only the first
        f = next((f for f in os.listdir(folder) if k in f), None)
        pics[k] = pixels(os.path.join(folder, f)) if f else np.tile(np.array(plain, np.float32), (4, 4, 1))
    k_ = corners_of(o, "src")
    tree = BVHTree.FromPolygons([Vector(v) for v in k_["at"]], np.arange(len(k_["at"])).reshape(-1, 3).tolist())
    hit = [tree.find_nearest(v) for v in spots.tolist()]
    tri, q_, off = np.array([x[2] for x in hit]) * 3, np.array([x[0] for x in hit]), np.array([x[3] for x in hit])
    A, B, C = (k_["at"][tri + j].astype(float) for j in range(3))
    n_ = np.cross(B - A, C - A)
    d = np.maximum((n_ * n_).sum(1), 1e-18)
    u, v = np.clip((np.cross(C - B, q_ - B) * n_).sum(1) / d, 0, 1), np.clip((np.cross(A - C, q_ - C) * n_).sum(1) / d, 0, 1)
    w_ = np.stack([u, v, np.clip(1 - u - v, 0, 1)], 1)
    w_ /= w_.sum(1, keepdims=True)
    get = lambda a_: sum(a_[tri + j] * w_[:, j, None] for j in range(3))
    uv, normal, t_ = get(k_["uv"]) % 1, get(k_["normal"]), get(k_["tangent"])
    b = sample(pics["normal"], uv) * 2 - 1
    normal = normal * b[:, 2:] + t_ * b[:, :1] + np.cross(normal, t_) * k_["bitangent_sign"][tri][:, None] * b[:, 1:2]
    notes = [get(noted(o, k)[k_["vertex_index"]]) for k in more]
    return light(sample(pics["baseColor"], uv)), sample(pics["metallicRoughness"], uv)[:, 1], normal, notes, off


k_ = corners_of(sheet, "UVMap")
got, seen = draw(k_["uv"] * SIZE, np.arange(len(k_["uv"])).reshape(-1, 3), (SIZE, SIZE), np.concatenate([k_["at"], k_["normal"], k_["tangent"], k_["bitangent_sign"][:, None]], 1).astype(np.float32))
spots = got[seen]
place = spots[:, :3].astype(float)
col, rough, normal, (hair_,), off = take(src, place, os.path.join(folder, "textures"), ("hairy",))
hair_, gone_ = hair_[:, 0], ease(.05, .5, hair_[:, 1]) * (not LONG)    # what was dropped leaves no colour behind on a bare neck, such as a collar's. Under long hair it is hair that lies there
hair_ = hair_ * (1 - gone_)

# --- Colours: one skin over all of it, the person's own -----------------------------------------------------------------------------------------
x, y, z = place.T


if LONG and not (KIT.get("ears")):    # an ear's tip that shows among the hair; `ears`: hers do show
    hair_ = np.maximum(hair_, ease(.062, .068, np.abs(x)) * (z > 1.60) * (y > -.07))
if KIT.get("ends"):    # and what hangs beside the neck is hair, not the source's shoulder
    hair_ = np.maximum(hair_, ease(.061, .067, np.hypot(x, y + .010)) * (np.abs(x) > .045) * (z < 1.575))
over_cut = z - cut_z(y)
trust = ease(.000, .030, over_cut) * ease(.006, .003, off) * (1 - gone_)
hair_ = hair_ if KIT.get("ends") else hair_ * (np.maximum(ease(.008, .004, off), (z > EYES[2] + .03) | (y > .030) & (z > 1.60)) if LONG else ease(.008, .004, off))
skinny = (hair_ < .05) & (gone_ < .05) & (col[:, 0] > col[:, 1] * 1.10) & (grey(col) > .02)
flat = lambda a, ok: np.median(a[ok], 0)
was_hair = hair_
if KIT.get("close"):    # no teeth, a soft line where the lips meet, and lips
    meet_ = KIT["close"][3]
    at_ = (y < -.07) * ease(.0290, .0250, np.abs(x))
    full_ = np.maximum(ease(.0084, .0054, np.abs(z - meet_ - .0022 + .0015 * (np.abs(x) / .024) ** 2)) * (z >= meet_), ease(.0108, .0076, np.abs(z - meet_)) * (z < meet_)) * (1 - .45 * (np.abs(x) / .026).clip(0, 1) ** 2)
    skin_ = np.median(col[(np.abs(np.abs(x) - .042) < .014) & (np.abs(z - EYES[2] + .035) < .02) & (y < -.05)], 0)
    lip_ = skin_ * np.array((.86, .60, .58)) * (1 + .10 * (noise(place, (.0009, .004, .006), 77, 1) - .5))[:, None]
    white_ = ease(.40, .28, (col.max(1) - col.min(1)) / np.maximum(col.max(1), .01)) * (np.abs(z - meet_) < .008)
    k_ = (np.maximum(.72 * full_, white_) * at_)[:, None]
    col = col * (1 - k_) + lip_ * k_
    old_ = (ease(.0235, .0275, np.abs(x)) * ease(.044, .038, np.abs(x)) * ease(.012, .007, np.abs(z - meet_ - .001)) * (y < -.06) * .85)[:, None]    # the shade of the old corners
    col = col * (1 - old_) + skin_ * .97 * old_
    fold_ = (ease(.019, .026, np.abs(x)) * ease(.054, .044, np.abs(x)) * ease(meet_ - .020, meet_ - .010, z) * ease(meet_ + .036, meet_ + .024, z) * (y < -.05) * .6)[:, None]    # and their shade
    col = col * (1 - fold_) + np.maximum(col, skin_ * .95) * fold_
    line_ = (ease(.0011, .0002, np.abs(z - meet_ + .0006 * np.cos(x / .0055) + .0013 * ease(.010, .027, np.abs(x)))) * ease(.0285, .0245, np.abs(x)) * (y < -.07) * .46)[:, None]
    col = col * (1 - line_) + skin_ * np.array((.30, .15, .14)) * line_
cheek = (np.abs(np.abs(x) - .042) < .014) & (np.abs(z - nose[2]) < .018) & (y < -.05) & skinny
low = (over_cut > .004) & (over_cut < .035) & skinny & (z < EYES[2] - .08) & (off < .003)
print("TONE spots", cheek.sum(), low.sum(), "cheek", srgb(flat(col, cheek)).round(2), "neck", srgb(flat(col, low)).round(2) if low.sum() > 50 else "none")
tone_c = flat(col, cheek)
tone_l = flat(col, low) if low.sum() > 500 else tone_c * np.array((.92, .88, .86))
pic = light(pixels(os.path.join(OUT, WHO + "_skin_colour.png")))
uv_of = {}
layer = her.data.uv_layers["UVMap"].data
for f in her.data.polygons:
    if slots[f.material_index] == "skin":
        for li in f.loop_indices:
            uv_of[her.data.loops[li].vertex_index] = layer[li].uv[:]
chest = [n for n in skin_points if 1.44 < P[n, 2] < 1.53 and P[n, 1] < 0 and abs(P[n, 0]) < .05]
arm_ = [n for n in skin_points if abs(P[n, 0]) > .33 and P[n, 2] < 1.45]
K = SPEC["dark"] * np.array((1, .97, .94))
on_body = lambda at_: np.median(sample(pic, np.array([uv_of[n] for n in at_])), 0) * K
hers, hands = on_body(chest), on_body(arm_)
print("BODY chest", srgb(hers).round(2), "arms", srgb(hands).round(2))
want = hers * .5 + hands * .5
gain_l, gain_c = want / tone_l, want / tone_c
gain_c = gain_c * .7 + .3 * gain_l
up = ease(cut_z(y) + .01, EYES[2] - .06, z)[:, None]
gain = gain_l * (1 - up) + gain_c * up
blotch, pores = noise(place, .03, 1) - .5, noise(place, .0011, 2, 2) - .5
plain_skin = want * (1 + blotch * .16 + pores * .10)[:, None] * (1 - np.array((0, .06, .06)) * np.clip(noise(place, .05, 9), 0, 1)[:, None])
features = np.clip(1.5 - grey(col) / grey(tone_c) * 1.7, 0, 1)[:, None] * (z > EYES[2] - .02)[:, None] * (z < EYES[2] + .04)[:, None] * (y < -.06)[:, None]
whole_gain = gain * (1 - features * .5) + features * .5 * grey(gain)[:, None]
skin_col = col * whole_gain
eye_d = np.minimum(np.hypot((x - KIT["apart"]) / 1.45, z - EYES[2]), np.hypot((x + KIT["apart"]) / 1.45, z - EYES[2]))
sat_ = (col.max(1) - col.min(1)) / np.maximum(col.max(1), .01)
white = ease(.0125, .009, eye_d) * ease(.45, .28, sat_) * (grey(col) > .10) * (y < -.08)
skin_col = skin_col * (1 - white[:, None]) + np.minimum(col * np.array((.86, .82, .78)), (.22, .20, .19)) * white[:, None]    # a photograph's whites are brighter than an eye: they glowed in the sun
done = plain_skin * (1 - trust[:, None]) + skin_col * trust[:, None]
if KIT.get("gaze"):    # a source that looks to one side: its eyes painted again, looking ahead
    for side in (1, -1):
        dx_, dz_ = x - side * KIT["apart"], z - EYES[2]
        lid_ = np.where(dz_ > 0, .0058, .0050) * np.clip(1 - (dx_ / .0132) ** 2, 0, 1)
        open_ = (ease(1.05, .85, np.abs(dz_) / np.maximum(lid_, 1e-5)) * (np.abs(dx_) < .0130) * (y < -.075))[:, None]
        round__ = np.hypot(dx_, dz_ - .0004)
        ball_ = np.array((.20, .18, .17)) * (1 - .45 * ease(.0015, .0058, dz_) - .30 * ease(.007, .0125, np.abs(dx_)))[:, None]
        iris_ = np.array(KIT["gaze"]) * (.65 + .8 * noise(np.stack([np.arctan2(dz_, dx_) * .01, round__ * .2, 0 * x], 1), .0009, 31) + .4 * ease(0, -.005, dz_))[:, None]
        iris_ = iris_ * (1 - .75 * ease(.0046, .0058, round__))[:, None]
        in_, pupil_, spark_ = (ease(b, a, d)[:, None] for b, a, d in ((.0062, .0056, round__), (.0026, .0021, round__), (.0011, .0006, np.hypot(dx_ + .0016, dz_ - .0024))))
        eye__ = ball_ * (1 - in_) + iris_ * in_
        eye__ = eye__ * (1 - pupil_) + .004 * pupil_
        eye__ = eye__ * (1 - spark_) + .75 * spark_
        done = done * (1 - open_) + eye__ * open_
if KIT.get("liner"):    # eyeliner: along the upper lid and out into a wing
    side_, up_ = np.abs(x) - KIT["apart"], z - EYES[2]
    line_ = np.zeros(len(x))
    path_ = ((-.009, .0050, .0004), (0, .0062, .0008), (.008, .0048, .0011), (.0135, .0026, .0012), (.0205, .0070, .0002))    # out, up, half its width
    for (a0, b0, w0), (a1, b1, w1) in zip(path_, path_[1:]):
        t_ = np.clip(((side_ - a0) * (a1 - a0) + (up_ - b0) * (b1 - b0)) / ((a1 - a0) ** 2 + (b1 - b0) ** 2), 0, 1)
        line_ = np.maximum(line_, ease(1.5, .7, np.hypot(side_ - a0 - t_ * (a1 - a0), up_ - b0 - t_ * (b1 - b0)) / (w0 + t_ * (w1 - w0))))
    line_ = (line_ * (y < -.055) * .92)[:, None]
    done = done * (1 - line_) + line_ * np.array((.012, .010, .010))

if KIT.get("gloss"):    # lipstick: where the source's lips are redder than its skin
    red_ = ease(.94, .80, (col[:, 1] / np.maximum(col[:, 0], .01)) / (tone_c[1] / tone_c[0])) * ease(-.054, -.062, z - EYES[2]) * ease(-.092, -.084, z - EYES[2]) * (y < -.07) * ease(.034, .026, np.abs(x))
    red_ = red_[:, None] * .7
    done = done * (1 - red_) + np.array(KIT["gloss"]) * np.clip(grey(done) / np.median(grey(done)[red_[:, 0] > .4]) if (red_ > .4).any() else 1, .5, 1.6)[:, None] * red_

# Hair: the source's own strands in the person's colour.
h = ((ease(.20, .80, hair_ + .35 * (noise(place, (.0012, .0012, .006), 5, 2) - .5))))[:, None]    # a kit head's thins out in strands
if not LONG:    # his nape is not cut off in a line: it fades out over two centimetres, unevenly
    back_ = (y > .02) & (h[:, 0] > .5)
    low_ = np.percentile(z[back_], 3) if back_.sum() > 100 else 1.6
    h = h * ease(low_ - .004, low_ + .018, z + .008 * (noise(place, (.006, .006, .02), 34, 2) - .5) + .004 * (noise(place, (.0009, .0009, .006), 35, 1) - .5))[:, None] ** np.where(y > -.02, 1, 0)[:, None]
lum = grey(col)
strand = noise(place, (.0016, .0016, .010), 6, 2)
patch_, streak = noise(place, (.018, .018, .030), 6, 2), noise(place, (.0007, .0007, .011), 7, 2)
if not LONG:    # Walt gone grey, Greg dark as he always was with some grey in the beard, Arlis dark grey going pale at the temples and in the moustache
    beard_ = ease(EYES[2] - .03, EYES[2] - .08, z) * ease(.03, .0, y)
    dark_, pale_, much_ = (((KIT["hair"][0], KIT["hair"][1], KIT["hair"][2] + 0 * beard_)))    # a kit head's own
    rel = np.clip(lum / np.median(lum[hair_ > .8]), .2, 1.7)
    rel = np.clip(rel, .75, 1.25) if KIT.get("even") else rel
    rel = rel[:, None]
    old_ = np.clip(much_ + .9 * (patch_ - .5) + .8 * (streak - .5), 0, 1)[:, None]
    its = (np.array(dark_) * (1 - old_) + np.array(pale_) * old_) * rel ** (.9)
else:
    cell_ = np.floor((place - place.min(0)) / .006).astype(int)    # her photograph's own highlights are evened out: only the strands stay, softened: at full strength they read as wood grain
    room_n = tuple(cell_.max(0) + 1)
    total_, many_ = np.zeros(room_n), np.zeros(room_n)
    np.add.at(total_, tuple(cell_.T), lum * (hair_ > .5))
    np.add.at(many_, tuple(cell_.T), 1. * (hair_ > .5))
    for ax_ in (0, 1, 2) * 2:
        total_, many_ = ((a_ * 2 + np.roll(a_, 1, ax_) + np.roll(a_, -1, ax_)) / 4 for a_ in (total_, many_))
    near_lum = np.maximum((total_ / np.maximum(many_, 1e-6))[tuple(cell_.T)], 1e-3)
    rel = (np.clip(lum / near_lum, .3, 1.9) ** .6 * np.clip(near_lum / np.median(near_lum[hair_ > .8]), .3, 3) ** .25)[:, None]
    old_ = np.clip(.15 + .9 * (patch_ - .5) + 1.1 * (streak - .5), 0, 1)[:, None]    # going grey
    dark_, pale_, much_ = KIT["hair"]
    old_ = np.clip(much_ + .9 * (patch_ - .5) + 1.1 * (streak - .5), 0, 1)[:, None]
    if KIT.get("strands"):    # a source painted too smooth: long fine strands of our own
        round_ = np.stack([np.arctan2(x, -(y - .01)) * .09, 0 * x, np.hypot(np.hypot(x, y - .01), z - 1.60) + (1.60 - z).clip(0, 1)], 1)    # they run down from the crown
        long_ = noise(round_, (.0011, 1, .05), 61, 2) - .5 + .8 * (noise(round_, (.0035, 1, .10), 62, 2) - .5)
        rel = rel * np.clip(1 + 2 * KIT["strands"] * long_, .35, 2)[:, None]
        rel = rel * (1 - (ease(.12, .30, lum) * (1 - .5 * strand))[:, None]) + .45 * ease(.12, .30, lum)[:, None]    # over the source's bare skin the first hairs are dark, not glowing
    its = (np.array(dark_) * (1 - old_) + np.array(pale_) * old_) * rel
if KIT.get("even"):    # the source's darker stubble does not show where the white thins out over the nape
    bare_ = (ease(.02, .25, was_hair) * ease(-.01, .01, y) * ease(EYES[2], EYES[2] - .02, z))[:, None]
    done = done * (1 - bare_) + want * bare_
if KIT.get("brows"):    # the source's drawn-on brows, made softer and lighter
    brow_ = (bump(np.stack([np.abs(x), z], 1), (.036, EYES[2] + .021), (.030, .014)) * (y < -.05) * ease(.80, .45, grey(done) / grey(want)))[:, None]
    done = done * (1 - brow_ * .65) + np.array(KIT["brows"]) * brow_ * .65
done = done * (1 - h) + its * h


if LINES:    # a woman of fifty: the lines of her face, as a height in metres; they darken the skin here and turn the light below
    def lines_of(q_):
        up_, wave = q_[:, 2] - EYES[2], .0025 * (noise(q_, .018, 21, 2) - .5)
        x_ = np.abs(q_[:, 0]) + .6 * wave
        groove = lambda off__, wide: np.exp(-(off__ / wide) ** 2)
        broken = ease(.25, .55, noise(q_, .013, 22, 1))
        face_, tall = q_[:, 1] < -.05, 0
        for k_, a_ in enumerate((.038, .0475, .0585)):    # across the forehead
            tall = tall + .00016 * groove(up_ - a_ + 6 * x_ ** 2 - 2.2 * wave, .0012) * ease(.040, .020, x_) * ease(.25, .60, noise(q_, .014, 27 + k_, 1))
        tall = tall + .00016 * groove(x_ - .0062 - .10 * (up_ - .012), .0011) * ease(.006, .012, up_) * ease(.030, .020, up_)    # between the brows
        for a_ in (-.62, -.30, .02, .36):    # crow's feet
            tall = tall + .00021 * groove(up_ - .001 - a_ * (x_ - .047), .0008) * ease(.0475, .051, x_) * ease(.066, .057, x_)
        eye_ = ease(.022, .012, np.abs(x_ - KIT["apart"] + .002))
        low_ = lambda a_: up_ + a_ - 7 * (x_ - KIT["apart"]) ** 2
        tall = tall + (.00050 * groove(low_(.0165), .0014) + .00024 * groove(low_(.0125), .0009) - .00055 * groove(low_(.0128), .0030)) * eye_    # bags
        tall = tall + .00090 * groove(x_ - np.interp(up_, (-.074, -.050, -.034), (.0305, .0250, .0165)), .0020) * ease(-.080, -.068, up_) * ease(-.030, -.040, up_)    # nose to mouth
        tall = tall + .00048 * groove(x_ - np.interp(up_, (-.104, -.080), (.0315, .0275)), .0018) * ease(-.108, -.098, up_) * ease(-.076, -.083, up_)    # mouth to jaw
        for a_ in (-.128, -.142):    # round the neck
            tall = tall + .00055 * groove(up_ - a_ - 1.5 * wave - .10 * (q_[:, 1] + .05), .0018) * (q_[:, 1] < .0) * broken
        return -(tall * (face_ | (up_ < -.12)) + .00005 * noise(q_, (.0022, .0022, .0014), 23, 2) * face_)

    on_skin = (1 - h[:, 0]) * (1 - np.clip(white, 0, 1)) * ease(.0085, .0110, eye_d)
    deep = lines_of(place)
    tilt = np.stack([(lines_of(place + d_) - deep) / .0003 for d_ in np.eye(3) * .0003], 1) * on_skin[:, None]
    done = done * (1 - (np.clip(-deep / .0009, 0, 1) * .34 * on_skin)[:, None] * np.array((.75, 1, 1.05)))
    spots_ = ease(.66, .80, noise(place, .0065, 24, 2)) * ease(.40, .60, noise(place, .03, 25)) * on_skin * (y < -.0)    # and uneven skin, paler lips
    done = done * (1 - spots_[:, None] * np.array((.13, .20, .26)))
    done = done * (1 + .10 * on_skin * (noise(place, .011, 26, 2) - .5))[:, None]
    lips_ = (bump(np.stack([x, z], 1), (0, EYES[2] - .072), (.024, .009)) * (y < -.07) * .40)[:, None]
    done = done * (1 - lips_) + (grey(done)[:, None] * .45 + done * .55) * 1.08 * lips_
    brow_ = (bump(np.stack([np.abs(x), z], 1), (.034, EYES[2] + .020), (.026, .010)) * (y < -.07) * ease(.80, .45, grey(done) / grey(want)) * ease(.0085, .0110, eye_d))[:, None]
    done = done * (1 - brow_ * .40) + np.array((.140, .112, .090)) * brow_ * .40
ruddy = bump(np.stack([np.abs(x), z], 1), (.042, nose[2]), (.018, .018)) * (y < -.05) + .8 * bump(place, nose, (.012, .02, .010))
done *= 1 - (ruddy * (1 - h[:, 0]))[:, None] * np.array((.0, .10, .09))

n_, t_ = spots[:, 3:6], spots[:, 6:9]
n_ = n_ / np.linalg.norm(n_, axis=1, keepdims=True)
sure = np.maximum(trust, h[:, 0])[:, None]
n_new = normal * sure + n_ * (1 - sure)
if LINES:
    n_new = n_new - (tilt - n_new * (tilt * n_new).sum(1, keepdims=True))
    n_new /= np.linalg.norm(n_new, axis=1, keepdims=True)
t_ = t_ - n_ * (n_ * t_).sum(1, keepdims=True)
t_ /= np.maximum(1e-6, np.linalg.norm(t_, axis=1, keepdims=True))
b2 = np.cross(n_, t_) * np.sign(spots[:, 9:10])
turned = np.stack([(n_new * k).sum(1) for k in (t_, b2, n_)], 1)
turned[:, 2] = np.maximum(turned[:, 2], .25)
turned /= np.linalg.norm(turned, axis=1, keepdims=True)
iris = ease(.0072, .0058, np.minimum(np.hypot(x - KIT["apart"], z - EYES[2]), np.hypot(x + KIT["apart"], z - EYES[2]))) * (y < -.08)
r_ = np.clip(rough * trust + .52 * (1 - trust), .45, .66)
r_ = r_ * (1 - h[:, 0]) + np.clip(.62 + .22 * (1 - strand), 0, 1) * h[:, 0]
r_ = np.where((iris > .5) | (white > .5), .24, r_)
wet = np.maximum(ease(.0125, .0095, eye_d) * (y < -.08), 0)

# --- On to the body -------------------------------------------------------------------------------------------------------------------------
gone = {n for n in skin_points if P[n, 2] > 1.60 or P[n, 2] > rim(P[n][None])[0] + .012 and np.hypot(P[n, 0], P[n, 1]) < .14 or P[n, 2] > 1.52 and abs(P[n, 0]) < .075}    # with the old mouth and chin
drop_slots = {k for k, s in enumerate(slots) if s in ("eyes", "hair", "brows", "lashes", "beard")}
bm = bmesh.new()
bm.from_mesh(her.data)
bm.verts.ensure_lookup_table()
skin_slot = slots.index("skin")
tuck = [v for v in bm.verts if v.index in gone]
bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index in drop_slots or f.material_index == skin_slot and all(v.index in gone for v in f.verts)], context="FACES")
bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
for v in tuck:    # what still hangs on to his old neck is tucked under the new one
    if v.is_valid:
        at_ = tube_tree.find_nearest(v.co / 100)[0]
        v.co = (at_ + (Vector((0, axis(at_.z), at_.z)) - at_).normalized() * .003) * 100
mark = bm.verts.layers.float_color.get("Parts") or bm.verts.layers.color.get("Parts")
for f in {f for v in tuck if v.is_valid for f in v.link_faces if max(d.calc_length() for d in f.edges) > 2.5}:    # long ones could show past the collar: hidden while they are dressed
    for v in f.verts:
        c_ = v[mark]
        v[mark] = (1, *c_[1:])
bm.to_mesh(her.data)
bm.free()
q = places(sheet).astype(float)
tree = KDTree(len(skin_points))
for n in skin_points:
    tree.insert(P[n], int(n))
tree.balance()
pull = np.zeros((len(q), len(names)))
for n, v in enumerate(q):
    near_ = tree.find_n(v, 4)
    k = np.array([1 / (d + .002) for *_, d in near_])
    pull[n] = (old[[j for _, j, _ in near_]] * k[:, None]).sum(0) / k.sum()
e = edges(sheet)
pull = soft(pull, e, 4)
if LONG:    # locks that hang free of the neck go with it and the head, not with the shoulders
    hang_ = np.array([tube_tree.find_nearest(Vector(v))[3] for v in q])
    loose = soft(1. * (hang_ > .010), e, 6) * (q[:, 2] < 1.60)
    loose = np.maximum(loose, ease(1.46, 1.42, q[:, 2])) if KIT.get("down") else loose    # all of it below the shoulders
    to = np.zeros((len(q), len(names)))
    to[:, names.index("neck_01")] = 1
    if KIT.get("down"):    # hair that lies on the back and the chest goes with them
        low_ = ease(1.50, 1.42, q[:, 2])
        to[:, names.index("neck_01")] -= low_
        to[:, names.index("spine_05")] += low_
    pull = pull * (1 - loose[:, None]) + to * loose[:, None]
whole = ease(-.030, .010, q[:, 2] - (1.558 + .25 * np.clip(q[:, 1], -.1, .05)))
if LONG:
    whole = np.maximum(whole, loose * ease(1.50, 1.58, q[:, 2]))
pull *= 1 - whole[:, None]
pull[:, names.index("head")] += whole
pull = limit(pull / np.maximum(pull.sum(1, keepdims=True), 1e-6))
for o in [o for o in bpy.data.objects if o not in (her, skeleton, sheet)]:
    bpy.data.objects.remove(o)
sheet.vertex_groups.clear()
for j, n in enumerate(names):
    g = sheet.vertex_groups.new(name=n)
    for v in np.nonzero(pull[:, j] > .004)[0]:
        g.add([int(v)], float(pull[v, j]), "REPLACE")

# How open each spot is to the sky, with the clothes about it.
put(sheet, q * 100)
for a in [a.name for a in sheet.data.attributes if a.name in ("from", "hairy", "rest")]:
    sheet.data.attributes.remove(sheet.data.attributes[a])
mat = bpy.data.materials.new("head")
mat.use_nodes = True
sheet.data.materials.clear()
sheet.data.materials.append(mat)
aim = mat.node_tree.nodes.new("ShaderNodeTexImage")
mat.node_tree.nodes.active = aim
im = bpy.data.images.new("bake", SIZE, SIZE, alpha=True, float_buffer=True, is_data=True)
aim.image = im
her.modifiers.clear()
her.hide_render = sheet.hide_render = False
if scene.world is None:
    scene.world = bpy.data.worlds.new("w")
scene.world.light_settings.distance = 30
scene.render.engine = "CYCLES"
gpu(scene, 128)
alone(sheet)
bpy.ops.object.bake(type="AO", use_selected_to_active=False, margin=0, use_clear=True)
ao = np.empty(SIZE * SIZE * 4, np.float32)
im.pixels.foreach_get(ao)
ao = ao.reshape(SIZE, SIZE, 4)[..., 0][seen]
aim.image = None
bpy.data.images.remove(im)
mat.node_tree.nodes.remove(aim)
ao = np.maximum(ao, .72 * ease(1.545, 1.515, z))    # not the whole shade of the collar: the neck is also seen without it
done = done * (np.clip(ao, .25, 1) ** .45)[:, None]


def save(kind, values):
    a = np.zeros((SIZE, SIZE, values.shape[1]), np.float32)
    a[seen] = values
    a = spread(a, seen, 12)
    paint.save(OUT, WHO + "_head_" + kind, a)


save("colour", srgb(np.clip(done, 0, 1)))
save("normal", turned * .5 + .5)
save("masks", np.stack([r_, .75 * (1 - h[:, 0]) * (1 - wet), ao * (1 - .6 * h[:, 0])], 1))    # roughness, how far light goes in, shade

a = sheet.data.color_attributes.new("Parts", "FLOAT_COLOR", "POINT")
parts_ = np.tile((0., 0, 0, 1), (len(q), 1))
low_ones = np.nonzero(q[:, 2] < 1.54)[0]
nn = np.empty(len(q) * 3, np.float32)
sheet.data.vertices.foreach_get("normal", nn)
parts_[low_ones, 0] = covered(q[low_ones], nn.reshape(-1, 3)[low_ones].astype(float), cloth_tree)    # hidden while they are dressed
a.data.foreach_set("color", parts_.astype(np.float32).ravel())
for o in (sheet, her):
    if "Old" in o.data.uv_layers:
        o.data.uv_layers.remove(o.data.uv_layers["Old"])
alone(sheet, her)
bpy.ops.object.join()
used = {f.material_index for f in her.data.polygons}
for k in reversed(range(len(her.data.materials))):
    if k not in used:
        her.active_material_index = k
        her.data.materials.pop(index=k)
# The game dyes the first two slots: they have to be skin and clothes.
order_ = sorted(range(len(her.data.materials)), key=lambda k_: ("skin", "clothes", "shoes", "head").index(her.data.materials[k_].name.split(".")[0]))
mats_, was_ = [her.data.materials[k_] for k_ in order_], np.array([f.material_index for f in her.data.polygons])
for k_, m_ in enumerate(mats_):
    her.data.materials[k_] = m_
her.data.polygons.foreach_set("material_index", np.argsort(order_)[was_].astype(np.int32))
her.parent = skeleton
her.modifiers.new("Armature", "ARMATURE").object = skeleton
export(OUT, WHO, her, skeleton)
print("HEAD", WHO, len(her.data.vertices), "points", sum(len(f.vertices) - 2 for f in her.data.polygons), "triangles", [m.name for m in her.data.materials])

"""Finds the faults a machine can find in a finished person. No opinion on looks: that is the reviewer's.

blender -b -P measure.py -- <out folder> <person file> <most triangles>
Writes measured.json: [{what, ok, says}].
"""
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import person
import poses
from paint import load

SLOTS = ["skin", "clothes", "shoes", "head"]    # the materials go on by place, so this order is a promise
MAPS = {"skin": "colour normal masks", "clothes": "colour normal masks", "shoes": "colour", "head": "colour normal masks"}
DEEP = .0015    # metres of skin outside the cloth that count as seen
MOST_THROUGH = 4.    # square centimetres, in any one pose


def corners(me):
    me.calc_loop_triangles()
    n = len(me.loop_triangles)
    v, s, a = np.empty(n * 3, np.int32), np.empty(n, np.int32), np.empty(n, np.float32)
    me.loop_triangles.foreach_get("vertices", v)
    me.loop_triangles.foreach_get("material_index", s)
    me.loop_triangles.foreach_get("area", a)
    return v.reshape(-1, 3), s, a


def points(me):
    p, n = np.empty(len(me.vertices) * 3, np.float32), np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", p)
    me.vertices.foreach_get("normal", n)
    return p.reshape(-1, 3), n.reshape(-1, 3)


def tree(p, v):
    return BVHTree.FromPolygons([Vector(x) for x in p], v.tolist())


def open_edges(v):
    """Edges with one triangle, as pairs of points."""
    e = np.sort(np.concatenate([v[:, [0, 1]], v[:, [1, 2]], v[:, [2, 0]]]), 1)
    e, n = np.unique(e, axis=0, return_counts=True)
    return e[n == 1]


def hair(o, head, masks):
    """Points of the head that are hair, which may lie on the clothes: its sheet lets no light into them (green)."""
    sheet, layer = load(masks)[..., 1], o.data.uv_layers.active.data
    size, on, out = sheet.shape[0], set(np.unique(head).tolist()), np.zeros(len(o.data.vertices), bool)
    for l in o.data.loops:
        if l.vertex_index in on:
            u, v = layer[l.index].uv
            out[l.vertex_index] |= sheet[min(int(v * size), size - 1), min(int(u * size), size - 1)] < .5
    return out


def through(o, rig, hidden):
    """Skin that shows where cloth should cover it, outside the cloth and close over it: {pose: (square centimetres, where)}."""
    out, ours = {}, None
    bones = [g.name for g in o.vertex_groups]
    for pose in poses.POSES:
        me, _ = poses.posed(o, rig, pose)
        v, s, area = corners(me)
        p, n = points(me)
        cloth, skin = tree(p, v[s == 1]), v[(s == 0) | (s == 3)]
        if ours is None:    # skin that is drawn, away from the cloth's edges at rest: at a cuff or a collar it may come and go
            rim = np.unique(open_edges(v[s == 1]))
            near = KDTree(len(rim))
            for i in rim:
                near.insert(p[i], int(i))
            near.balance()
            ours = [int(i) for i in np.unique(skin) if not hidden[i] and near.find(p[i])[2] > .035]
        bad = np.zeros(len(p), bool)
        for i in ours:
            here, up = Vector(p[i]), Vector(n[i])
            _, way, _, far = cloth.ray_cast(here, -up, .03)
            bad[i] = way is not None and far > DEEP and way.dot(up) > .3 and cloth.ray_cast(here + up * 1e-4, up, .08)[0] is None
        seen = bad[skin].all(1)
        cm2 = float(area[(s == 0) | (s == 3)][seen].sum() * 1e4)
        where = ""
        if seen.any():
            most = {}
            for i in np.unique(skin[seen]):
                g = max(o.data.vertices[int(i)].groups, key=lambda g: g.weight)
                most[bones[g.group]] = most.get(bones[g.group], 0) + 1
            where = max(most, key=most.get)
        out[pose] = (round(cm2, 1), where)
        bpy.data.meshes.remove(me)
    return out


def see_through(p, n, v, s, hidden):
    """Hidden skin of the trunk and legs with no cloth over it, in square centimetres: a hole through the person."""
    worn, skin = tree(p, v[(s == 1) | (s == 2)]), v[s == 0]
    skin = skin[hidden[skin].all(1) & (p[skin][:, :, 2] > .30).all(1) & (p[skin][:, :, 2] < 1.30).all(1) & (np.abs(p[skin][:, :, 0]) < .24).all(1)]
    mid, way = p[skin].mean(1), n[skin].mean(1)
    clear = np.array([worn.ray_cast(Vector(a), Vector(b), .12)[0] is None and worn.ray_cast(Vector(a), -Vector(b), .02)[0] is None for a, b in zip(mid, way)], bool)
    a, b, c = (p[skin[clear]][:, k] for k in range(3))
    return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2 * 1e4)


OPEN_MAPS = {"skin": "colour normal masks", "face": "colour normal masks", "back": "colour normal masks", "mouth": "colour", "teeth": "colour", "eye": "colour", "lash": "colour"}


def as_one(who):
    """An open person's body, head and clothes in one mesh, with everything of the head as one part: what the checks below read.
    Gives how many edges of the skin lie open between collar and chin: head and body are sewn together there."""
    her, outfit = bpy.data.objects[who], bpy.data.objects.get(who + "_outfit")
    her.shape_key_clear()
    if outfit:
        bpy.ops.object.select_all(action="DESELECT")
        for x in (outfit, her):
            x.hide_set(False)
            x.select_set(True)
        bpy.context.view_layer.objects.active = her
        bpy.ops.object.join()
    was = [m.name.split(".")[0] for m in her.data.materials]
    v, s, _ = corners(her.data)
    p = points(her.data)[0] / 100
    edge = open_edges(v[np.isin(s, [was.index(n) for n in ("skin", "face", "back")])])
    z = p[edge].mean(1)[:, 2]
    gaps = int(((z > person.EYES[2] - .26) & (z < person.EYES[2] - .12)).sum())
    now = np.array([SLOTS.index(n) if n in SLOTS else 3 for n in was])
    at = np.empty(len(her.data.polygons), np.int32)
    her.data.polygons.foreach_get("material_index", at)
    her.data.materials.clear()
    for n in SLOTS:
        her.data.materials.append(bpy.data.materials.new(n + ".one"))
    her.data.polygons.foreach_set("material_index", now[at].astype(np.int32))
    her.data.update()
    return gaps


def main():
    out, path, most = sys.argv[sys.argv.index("--") + 1:]
    who, spec = person.load(path)
    bpy.ops.wm.open_mainfile(filepath=os.path.join(out, who + ".blend"))
    opened = "face" in spec
    if opened:
        gaps = as_one(who)
    o, rig, found = bpy.data.objects[who], bpy.data.objects["root"], []

    def tell(what, ok, says):
        found.append(dict(what=what, ok=bool(ok), says=says))
        print("MEASURED", what, "ok" if ok else "BAD", says)
    v, s, area = corners(o.data)
    p = points(o.data)[0] / 100
    slots = [m.name.split(".")[0] for m in o.data.materials]
    count = {n: int((s == i).sum()) for i, n in enumerate(slots)}
    tell("triangles", len(v) <= int(most), f"{len(v):,} of at most {int(most):,}: " + ", ".join(f"{n} {k:,}" for n, k in count.items()))
    tell("material order", slots == SLOTS, " ".join(slots) + ("" if slots == SLOTS else ", but it has to be " + " ".join(SLOTS)))
    if slots != SLOTS:    # the rest reads them by number
        return found

    # The skeleton: each point pulled by one to eight of the mannequin's own bones, which is what Unreal holds, all of it.
    names = {b.name for b in rig.data.bones}
    w = [[g.weight for g in x.groups if g.weight > 0] for x in o.data.vertices]
    total, many = np.array([sum(x) for x in w]), np.array([len(x) for x in w])
    odd = [g.name for g in o.vertex_groups if g.name not in names]
    loose = int((abs(total - 1) > .02).sum())
    tell("weights", not odd and not loose and many.max() <= 8, f"{loose} points not fully held, at most {many.max()} bones a point" + (f", bones the mannequin lacks: {odd[:4]}" if odd else ""))
    low, high = float(p[:, 2].min()), float(p[:, 2].max())
    tell("stands on the floor", abs(low) < .012 and 1.55 < high < 2.05, f"{high:.2f} m tall, soles {low * 100:+.1f} cm from the floor")

    # The head is one closed skin down to its neck: no hole above it.
    if opened:
        tell("sewn to the body", not gaps, f"{gaps} open edges between collar and chin")
    else:
        edge = open_edges(v[s == 3])
        gap = p[edge].mean(1)[:, 2] > person.EYES[2] - .10 if len(edge) else np.zeros(0, bool)
        tell("no holes in the head", gap.sum() <= 12, f"{int(gap.sum())} open edges above the chin")
    thin = float(area[s == 3].min())
    tell("no broken triangles", np.isfinite(p).all() and np.isfinite(area).all(), f"smallest on the head {thin * 1e2:.4f} mm2")    # areas are in square centimetres

    # Maps: there, square, and not one flat colour.
    lacking, flat = [], []
    worn = [k for k, on in (("clothes", spec["shirt"] or spec["trousers"]), ("shoes", spec["shoes"])) if on]
    for slot, kinds in ({**OPEN_MAPS, **{k: MAPS[k] for k in worn}} if opened else MAPS).items():
        for kind in kinds.split():
            f = os.path.join(out, f"{who}_{slot}_{kind}.png")
            if not os.path.exists(f):
                lacking.append(os.path.basename(f))
            elif kind == "colour" and load(f)[::8, ::8, :3].std() < .01:
                flat.append(os.path.basename(f))
    tell("maps", not lacking and not flat, "all there" if not lacking and not flat else " ".join(["missing:"] * bool(lacking) + lacking + ["one flat colour:"] * bool(flat) + flat))

    # How far the face is from its source is for eyes to judge; that nothing was done to it is not.
    if opened:
        own = spec["face"]["own"]
        tell("a face of their own", own <= .7, f"{own:.0%} of the source's shape is left (at most 70%)")
    else:
        tell("face reshaped", len(spec["head"]["moves"]) >= 2, f"{len(spec['head']['moves'])} moves; with fewer than 2 it is still the source's face")
    if opened and not worn:
        return found

    c = np.empty(len(o.data.vertices) * 4, np.float32)
    o.data.color_attributes["Parts"].data.foreach_get("color", c)
    covered = c.reshape(-1, 4)[:, 0] > .97
    gap = see_through(p, points(o.data)[1], v, s, covered)
    tell("no holes in the clothes", gap <= 2, f"{gap:.1f} cm2 where one looks through the person (at most 2)")
    got = through(o, rig, covered if opened else covered | hair(o, v[s == 3], os.path.join(out, f"{who}_head_masks.png")))
    worst = max(got, key=lambda k: got[k][0])
    tell("skin under the clothes", got[worst][0] <= MOST_THROUGH, "; ".join(f"{k} {a} cm2" + (f" at {b}" if b else "") for k, (a, b) in got.items()) + f" (at most {MOST_THROUGH:g})")
    return found


result = main()
with open(os.path.join(sys.argv[sys.argv.index("--") + 1], "measured.json"), "w", encoding="utf-8") as f:
    json.dump(result, f, indent=1)

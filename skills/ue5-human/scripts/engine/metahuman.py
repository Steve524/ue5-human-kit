"""Lets body.py dress a MetaHuman. Its bare body is stood exactly as the mannequin, so that clothes are cut, hung and painted on it as on anybody;
the finished clothes are carried back to how the MetaHuman rests, and go with its own bones.
"""
import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree

from mesh import limit, places, tree_of

SPINE = ("pelvis", "spine_01", "spine_02", "spine_03", "spine_04", "spine_05", "neck_01", "neck_02", "head")
LIMBS = (("clavicle", "upperarm"), ("upperarm", "lowerarm"), ("lowerarm", "hand"), ("hand", "middle_01"), ("thigh", "calf"), ("calf", "foot"))
OVER = .003    # metres that cloth lies over the skin at least
NEAR = .025    # and how far round a place that is lifted the cloth goes along


def bring(path):
    """The bare body of an Unreal export, as (mesh, armature): only its finest level."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    rig = next(o for o in new if o.type == "ARMATURE")
    body = max((o for o in new if o.type == "MESH"), key=lambda o: len(o.data.vertices))
    for o in new:
        if o not in (rig, body):
            bpy.data.objects.remove(o)
    bpy.context.view_layer.update()
    worlds = body.matrix_world.copy(), rig.matrix_world.copy()
    high = max((worlds[1] @ b.head_local).z for b in rig.data.bones)
    unit = Matrix.Scale(.01 if high > 10 else 1, 4)    # the same file comes in as metres or centimetres, by the scene it comes into
    body.parent = None
    body.modifiers.clear()
    for o, m in zip((body, rig), worlds):
        o.data.transform(unit @ m)
        o.matrix_world = Matrix()
    return body, rig


def joints(rig, scale=1.):
    return {b.name: b.head_local * scale for b in rig.data.bones}


def way(here, there):
    """What takes each bone from one skeleton's rest to the other's: {bone: 4x4}. Turned with the limb, and as long as it is there."""
    def along(a, b):
        d, g = here[b] - here[a], there[b] - there[a]
        u, long = np.array(d.normalized()), g.length / d.length
        thick = (long + size) / 2
        grow = Matrix((np.eye(3) * thick + np.outer(u, u) * (long - thick)).tolist())
        return Matrix.Translation(there[a]) @ (d.rotation_difference(g).to_matrix() @ grow).to_4x4() @ Matrix.Translation(-here[a])
    size = there["head"].z / here["head"].z
    out = {a: along(a, b) for a, b in zip(SPINE, SPINE[1:])}
    out["head"] = Matrix.Translation(there["head"]) @ Matrix.Scale(size, 4) @ Matrix.Translation(-here["head"])
    for s in ("_l", "_r"):
        out.update({a + s: along(a + s, b + s) for a, b in LIMBS})
        foot, ball = "foot" + s, "ball" + s    # soles stay flat on the floor
        d, g = here[ball] - here[foot], there[ball] - there[foot]
        turn = Matrix.Rotation(math.atan2(g.y, g.x) - math.atan2(d.y, d.x), 4, "Z")
        long = math.hypot(g.x, g.y) / math.hypot(d.x, d.y)
        out[foot] = out[ball] = Matrix.Translation((there[foot].x, there[foot].y, 0)) @ turn @ Matrix.Scale(long, 4) @ Matrix.Translation((-here[foot].x, -here[foot].y, 0))
    return out


def pulls(o):
    w = np.zeros((len(o.data.vertices), len(o.vertex_groups)), np.float32)
    for v in o.data.vertices:
        for g in v.groups:
            w[v.index, g.group] = g.weight
    return w / np.maximum(w.sum(1, keepdims=True), 1e-9), [g.name for g in o.vertex_groups]


def carriers(names, moves, parents):
    """A 4x4 for every name. A bone that has no move of its own goes with the next one up that has."""
    def of(n):
        while n and n not in moves:
            n = parents.get(n)
        return np.array(moves[n or "pelvis"], np.float32)
    return np.stack([of(n) for n in names])


def ups(rig):
    return {b.name: b.parent and b.parent.name for b in rig.data.bones}


def tree(p):
    t = KDTree(len(p))
    for i, v in enumerate(p):
        t.insert(v, i)
    t.balance()
    return t


class Meta:
    """A MetaHuman standing as the mannequin: `flesh` is its skin there, in metres."""

    def __init__(s, path, skeleton):
        s.body, s.rig = bring(path)
        s.skeleton = skeleton
        s.rest = places(s.body)
        s.w, s.names = pulls(s.body)
        s.flesh = s.body.copy()
        s.flesh.data = s.body.data.copy()
        s.flesh.name = "flesh"
        bpy.context.scene.collection.objects.link(s.flesh)
        s.moved = carriers(s.names, way(joints(s.rig), joints(skeleton, .01)), ups(s.rig))
        p = np.einsum("vb,bij,vj->vi", s.w, s.moved, np.c_[s.rest, np.ones(len(s.rest))])[:, :3]
        s.flesh.data.vertices.foreach_set("co", p.astype(np.float32).ravel())
        s.flesh.data.update()
        s.body.hide_set(True)

    def shift(s, body):
        """How far MakeHuman's body is from this one, all over it: garments cut for the one move by it to fit the other."""
        p, skin = places(body), tree_of(s.flesh)
        move = np.zeros_like(p)
        for i, v in enumerate(p):
            q, _, _, d = skin.find_nearest(Vector(v))
            if d < .08 and v[2] < 1.52:
                move[i] = np.array(q) - v
        e = np.array([x.vertices for x in body.data.edges])
        count = np.maximum(np.bincount(e.ravel(), minlength=len(p)), 1)[:, None]
        for _ in range(20):    # its breadth, not its every muscle
            t = np.zeros_like(p)
            np.add.at(t, e[:, 0], move[e[:, 1]])
            np.add.at(t, e[:, 1], move[e[:, 0]])
            move = .5 * move + .5 * t / count
        s.moves, s.near = move, tree(p)
        print("META the body is off by", round(float(np.linalg.norm(move, axis=1).mean()), 4), "m on average, at most", round(float(np.linalg.norm(move, axis=1).max()), 3))

    def follow(s, q):
        out = q.copy()
        for i, v in enumerate(q):
            n = s.near.find_n(v, 16)
            d = np.array([x[2] for x in n])
            a = np.exp(-(d / (d[0] + .02)) ** 2)
            out[i] += (a[:, None] * s.moves[[x[1] for x in n]]).sum(0) / a.sum()
        return out

    def shoe(s, p, shoes):
        """Shoes the size of these feet: as long and as wide as the foot and a little more."""
        at = joints(s.rig)
        for t, sign in (("_l", 1), ("_r", -1)):
            d = at["ball" + t] - at["foot" + t]
            ahead = np.array((d.x, d.y)) / math.hypot(d.x, d.y)
            axes = np.stack([ahead, (-ahead[1], ahead[0])], 1)
            foot = s.rest[(s.rest[:, 0] * sign > 0) & (s.rest[:, 2] < .05), :2] @ axes
            mine = shoes & (p[:, 0] * sign > 0)
            q = p[mine, :2] @ axes
            sole = q[p[mine, 2] < .05]
            low, high = foot.min(0) - (.008, .005), foot.max(0) + (.012, .005)
            size = (high - low) / (sole.max(0) - sole.min(0))
            print("META shoe" + t, "by", size.round(3).tolist())
            fit = low + (q - sole.min(0)) * size
            p[mine, :2] = fit @ axes.T

    def back(s, whole):
        """From the joined person (centimetres, on the mannequin) only what is worn, resting as the MetaHuman rests and on its bones. Centimetres again."""
        slots = [m.name for m in whole.data.materials]
        slot = np.zeros(len(whole.data.vertices), int)
        for f in whole.data.polygons:
            slot[list(f.vertices)] = f.material_index
        shoes, worn = slot == slots.index("shoes"), slot != slots.index("skin")
        # Cloth goes with the skin beside it: by the same bones, and back by the very way that skin came.
        p, near = places(whole) * .01, tree(places(s.flesh))
        own = np.zeros((len(p), len(s.names)), np.float32)
        for i in np.nonzero(worn)[0]:
            n = near.find_n(p[i], 8)
            a = 1 / (np.array([x[2] for x in n]) + .004)
            own[i] = (a[:, None] * s.w[[x[1] for x in n]]).sum(0) / a.sum()
        feet = [s.names.index("foot_l"), s.names.index("foot_r")]
        for j, sign in zip(feet, (1, -1)):
            mine = shoes & (p[:, 0] * sign > 0)
            own[mine] = 0
            own[mine, j] = 1
        there = np.einsum("vb,bij->vij", own[worn], s.moved)
        p[worn] = np.linalg.solve(there, np.c_[p[worn], np.ones(worn.sum())][..., None])[:, :3, 0]
        s.shoe(p, shoes)
        cloth, skin = np.nonzero(worn & ~shoes)[0], tree_of_points(s.rest, s.body)
        lift = np.zeros((len(cloth), 3))
        for k, i in enumerate(cloth):    # what lies too deep
            q, n, _, _ = skin.find_nearest(Vector(p[i]))
            over = (Vector(p[i]) - q).dot(n)
            if -.03 < over < OVER:
                lift[k] = np.array(n) * (OVER - over)
        low = np.nonzero(lift.any(1))[0]
        if len(low):    # takes the cloth round it along, both sides of a hem alike: single points would make a frill
            deep = tree(p[cloth[low]])
            for k, i in enumerate(cloth):
                near = deep.find_n(p[i], 12)
                if near[0][2] < NEAR:
                    a = np.array([max(0, 1 - x[2] / NEAR) for x in near])
                    push = lift[low[[x[1] for x in near]]]
                    up = (a[:, None] * push).sum(0)
                    far = (a * np.linalg.norm(push, axis=1)).max()
                    p[i] += up / max(np.linalg.norm(up), 1e-9) * far
        print("META points of cloth too near the skin:", len(low), "of", len(cloth))
        there = joints(s.rig)
        for t, sign in (("_l", 1), ("_r", -1)):    # a shoe bends in one place only
            mine = shoes & (p[:, 0] * sign > 0) & (p[:, 2] < .10)
            toe = np.clip((there["ball" + t].y + .01 - p[mine, 1]) / .03, 0, 1)
            own[mine] = 0
            own[mine, s.names.index("foot" + t)], own[mine, s.names.index("ball" + t)] = 1 - toe, toe
        own = limit(own, 8)
        whole.parent = None
        whole.modifiers.clear()
        whole.vertex_groups.clear()
        whole.data.vertices.foreach_set("co", (p * 100).astype(np.float32).ravel())
        for j in np.nonzero((own > .004).any(0))[0]:
            g = whole.vertex_groups.new(name=s.names[j])
            for i in np.nonzero(own[:, j] > .004)[0]:
                g.add([int(i)], float(own[i, j]), "REPLACE")
        bm = bmesh.new()
        bm.from_mesh(whole.data)
        bm.verts.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.verts[i] for i in np.nonzero(~worn)[0]], context="VERTS")
        bm.to_mesh(whole.data)
        bm.free()
        whole.data.materials.pop(index=slots.index("skin"))
        for o in (s.rig, s.body):
            o.data.transform(Matrix.Scale(100, 4))
        whole.parent = s.rig
        whole.modifiers.new("Armature", "ARMATURE").object = s.rig
        bpy.data.objects.remove(s.flesh)
        bpy.data.objects.remove(s.skeleton)
        s.rig.name = s.rig.data.name = "root"
        s.body.hide_set(False)
        return whole


def tree_of_points(p, o):
    from mathutils.bvhtree import BVHTree
    return BVHTree.FromPolygons(p.tolist(), [tuple(f.vertices) for f in o.data.polygons])

"""Shared tools for meshes in Blender: numpy in, numpy out."""
import math
import os

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

import bake


def places(o):
    """Where every point is, (n, 3)."""
    a = np.empty(len(o.data.vertices) * 3, np.float32)
    o.data.vertices.foreach_get("co", a)
    return a.reshape(-1, 3)


def triangles(o):
    """Vertices and corners of every triangle."""
    o.data.calc_loop_triangles()
    n = len(o.data.loop_triangles)
    v, l = np.empty(n * 3, np.int32), np.empty(n * 3, np.int32)
    o.data.loop_triangles.foreach_get("vertices", v)
    o.data.loop_triangles.foreach_get("loops", l)
    return v.reshape(-1, 3), l.reshape(-1, 3)


def corners(o, layer):
    a = np.empty(len(o.data.loops) * 2, np.float32)
    o.data.uv_layers[layer].data.foreach_get("uv", a)
    return a.reshape(-1, 2)


def read(o, name):
    a = o.data.attributes[name]
    wide = {"FLOAT": 1, "FLOAT2": 2, "FLOAT_VECTOR": 3}[a.data_type]
    out = np.empty(len(a.data) * wide, np.float32)
    a.data.foreach_get("value" if wide == 1 else "vector", out)
    return out if wide == 1 else out.reshape(-1, wide)


def attribute(o, name, values, domain="POINT"):
    values = np.asarray(values, np.float32)
    kind = {1: "FLOAT", 2: "FLOAT2", 3: "FLOAT_VECTOR"}[1 if values.ndim == 1 else values.shape[1]]
    a = o.data.attributes.new(name, kind, domain)
    a.data.foreach_set("value" if kind == "FLOAT" else "vector", values.ravel())


def tree_of(o):
    return BVHTree.FromPolygons([v.co for v in o.data.vertices], [f.vertices for f in o.data.polygons])


def limit(w, most=4):
    order = np.argsort(-w, 1)[:, most:]
    np.put_along_axis(w, order, 0, 1)
    return w / np.maximum(1e-6, w.sum(1, keepdims=True))


def pieces(bm):
    left, out = set(bm.verts), []
    while left:
        island, edge = set(), [left.pop()]
        while edge:
            v = edge.pop()
            island.add(v)
            for e in v.link_edges:
                w = e.other_vert(v)
                if w in left:
                    left.discard(w)
                    edge.append(w)
        out.append(island)
    return out


def export(folder, name, whole, skeleton):
    bpy.context.scene.unit_settings.scale_length = 0.01
    bpy.ops.object.select_all(action="DESELECT")
    whole.select_set(True)
    skeleton.select_set(True)
    bpy.context.view_layer.objects.active = skeleton
    bpy.ops.export_scene.fbx(filepath=os.path.join(folder, name + ".fbx"), use_selection=True, object_types={"MESH", "ARMATURE"}, mesh_smooth_type="FACE", add_leaf_bones=False, bake_anim=False, colors_type="LINEAR", use_armature_deform_only=False)
    bpy.context.scene.unit_settings.scale_length = 1
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(folder, name + ".blend"), copy=True, compress=True)


def pixels(path):
    im = bpy.data.images.load(path)
    im.colorspace_settings.name = "Non-Color"
    a = np.empty(im.size[0] * im.size[1] * 4, np.float32)
    im.pixels.foreach_get(a)
    return a.reshape(im.size[1], im.size[0], 4)[:, :, :3]


def point_colour(o, folder):
    """The colour of the picture at every point."""
    pic = pixels(os.path.join(folder, next(f for f in os.listdir(folder) if "baseColor" in f)))
    n = len(o.data.loops)
    at, uv = np.empty(n, int), np.empty(n * 2, np.float32)
    o.data.loops.foreach_get("vertex_index", at)
    o.data.uv_layers[0].data.foreach_get("uv", uv)
    uv = (uv.reshape(-1, 2) * pic.shape[0]).astype(int) % pic.shape[0]
    c = pic[uv[:, 1], uv[:, 0]]
    k = np.maximum(1, np.bincount(at, minlength=len(o.data.vertices)))
    return np.stack([np.bincount(at, c[:, j], len(k)) / k for j in range(3)], 1)


def edges(o):
    e = np.empty(len(o.data.edges) * 2, int)
    o.data.edges.foreach_get("vertices", e)
    return e.reshape(-1, 2)


def soft(a, e, times, much=.5, still=None):
    """Evens out values over a mesh, with some points held."""
    if bake.LIB:
        out = np.array(a, float, order="C")
        bake.call("bake_soft", out, out[0].size if len(out) else 1, bake.of(e, np.int32).ravel(), bake.of(still if still is not None else (), np.uint8), int(times), float(much))
        return out
    count = np.maximum(1, np.bincount(e.ravel(), minlength=len(a)))
    flat = a.ndim == 1
    a = a[:, None].astype(float) if flat else a.astype(float)
    for _ in range(times):
        total = np.stack([np.bincount(e[:, 0], a[e[:, 1], j], len(a)) + np.bincount(e[:, 1], a[e[:, 0], j], len(a)) for j in range(a.shape[1])], 1)
        new = a + (total / count[:, None] - a) * much
        a = new if still is None else np.where(still[:, None], a, new)
    return a[:, 0] if flat else a


def put(o, q):
    o.data.vertices.foreach_set("co", q.astype(np.float32).ravel())
    o.data.update()


def note(o, name, values):
    if name in o.data.attributes:
        o.data.attributes.remove(o.data.attributes[name])
    a = o.data.attributes.new(name, "FLOAT_COLOR", "POINT")
    a.data.foreach_set("color", np.concatenate([values, np.ones((len(values), 1))], 1).astype(np.float32).ravel())


def noted(o, name):
    a = np.empty(len(o.data.vertices) * 4, np.float32)
    o.data.attributes[name].data.foreach_get("color", a)
    return a.reshape(-1, 4)[:, :3]


def part(o, keep, name):
    """A copy with only the points in keep."""
    new = o.copy()
    new.data = o.data.copy()
    new.name = new.data.name = name
    bpy.context.scene.collection.objects.link(new)
    new.modifiers.clear()
    new.parent = None
    bm = bmesh.new()
    bm.from_mesh(new.data)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.verts[int(i)] for i in np.nonzero(~keep)[0]], context="VERTS")
    bm.to_mesh(new.data)
    bm.free()
    return new


def alone(*objects):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objects:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objects[-1]


def tree_from(o):
    return BVHTree.FromPolygons([Vector(v) for v in places(o)], [list(f.vertices) for f in o.data.polygons])


def nearest(p, corners, spots):
    """The triangle nearest to each spot, the shares of its three corners in the nearest place on it, and how far off that is."""
    if bake.LIB:
        out = np.empty((len(spots), 4), np.float32)
        bake.call("bake_nearest", bake.of(p), bake.of(corners, np.int32), bake.of(spots), out)
        v, w = out[:, 1].astype(float), out[:, 2].astype(float)
        return out[:, 0].astype(int), np.stack([1 - v - w, v, w], 1), out[:, 3]
    tree = BVHTree.FromPolygons(p.tolist(), corners.tolist())
    hit = [tree.find_nearest(v) for v in spots.tolist()]
    tri, q, off = np.array([x[2] for x in hit]), np.array([x[0] for x in hit]), np.array([x[3] for x in hit])
    A, B, C = (p[corners[tri, j]].astype(float) for j in range(3))
    n = np.cross(B - A, C - A)
    d = np.maximum((n * n).sum(1), 1e-18)
    u, v = np.clip((np.cross(C - B, q - B) * n).sum(1) / d, 0, 1), np.clip((np.cross(A - C, q - C) * n).sum(1) / d, 0, 1)
    w = np.stack([u, v, np.clip(1 - u - v, 0, 1)], 1)
    return tri, w / w.sum(1, keepdims=True), off


def onto(p, corners, spots):
    """The place on a mesh nearest to each spot, and how far off it is."""
    tri, w, off = nearest(p, corners, spots)
    return (p[corners[tri]] * w[..., None]).sum(1), off


def corners_of(o, uv):
    """Every corner of every triangle: its point, its place on the sheet, and the turn of the surface there."""
    me = o.data
    me.calc_loop_triangles()
    me.calc_tangents(uvmap=uv)
    n = len(me.loops)
    a = np.empty(len(me.loop_triangles) * 3, int)
    me.loop_triangles.foreach_get("loops", a)
    got = {}
    for name, wide_ in (("normal", 3), ("tangent", 3), ("bitangent_sign", 1), ("vertex_index", 1)):
        x = np.empty(n * wide_, np.float32 if wide_ == 3 or "sign" in name else int)
        me.loops.foreach_get(name, x)
        got[name] = x.reshape(n, wide_)[a] if wide_ > 1 else x[a]
    x = np.empty(n * 2, np.float32)
    me.uv_layers[uv].data.foreach_get("uv", x)
    got["uv"] = x.reshape(-1, 2)[a]
    got["at"] = places(o)[got["vertex_index"]]
    x = np.empty(len(me.loop_triangles), int)
    me.loop_triangles.foreach_get("material_index", x)
    got["part"] = x
    return got


def covered(spots, normals, cloth, reach=.15):
    """Which spots cannot be seen from any side past the cloth over them, all in metres."""
    out = np.zeros(len(spots), bool)
    for k_, (v, n_) in enumerate(zip(spots, normals)):
        a_ = np.cross(n_, (0, 0, 1) if abs(n_[2]) < .9 else (1, 0, 0))
        a_ /= max(np.linalg.norm(a_), 1e-6)
        b_ = np.cross(n_, a_)
        ways = [n_] + [n_ * math.cos(t_) + (a_ * math.cos(r_) + b_ * math.sin(r_)) * math.sin(t_) for t_ in (.6, 1.15) for r_ in np.arange(0, math.tau, math.tau / 10)]
        out[k_] = all(cloth.ray_cast(Vector(v), Vector(w_), reach)[0] is not None for w_ in ways)
    return out


def gpu(scene, samples):
    """Cycles on the graphics card, if Blender can use one here."""
    scene.render.engine = "CYCLES"
    scene.cycles.samples, scene.cycles.device = samples, "CPU"
    cards = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            cards.compute_device_type = kind
        except TypeError:  # not in this build of Blender
            continue
        cards.get_devices()
        if any(d.type == kind for d in cards.devices):
            for d in cards.devices:
                d.use = d.type == kind
            scene.cycles.device = "GPU"
            return

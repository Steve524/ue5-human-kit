"""Loads the head of a downloaded person and stands it upright. face.py takes its skin, marks.py draws it."""
import json
import math
import os

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from mesh import edges, places, point_colour, tree_from
from person import EYES

STEP = .0004    # metres to a pixel


def load(folder, turn=(0, 0, 0), below=1.36):
    """The part of a person above a height, at 1.80 m tall, facing -Y after a turn in degrees (yaw, pitch, roll). Its picture lies by the layer "src"."""
    was = set(bpy.data.objects)
    path = os.path.join(folder, "scene.gltf")
    bpy.ops.import_scene.gltf(filepath=path)
    bpy.context.view_layer.update()
    new = set(bpy.data.objects) - was
    found = [o for o in new if o.type == "MESH"]
    shift = json.load(open(path, encoding="utf-8"))["materials"][0].get("pbrMetallicRoughness", {}).get("baseColorTexture", {}).get("extensions", {}).get("KHR_texture_transform")
    for o in found:
        o.data.transform(o.matrix_world)
        o.parent = None
        o.matrix_world = Matrix()
        if shift:    # Blender leaves this to the material; the maps are read without one here
            (sx, sy), (ox, oy) = shift["scale"], shift.get("offset", (0, 0))
            layer = o.data.uv_layers[0].data
            a = np.empty(len(layer) * 2, np.float32)
            layer.foreach_get("uv", a)
            a = a.reshape(-1, 2)
            layer.foreach_set("uv", np.stack([ox + sx * a[:, 0], 1 - (oy + sy * (1 - a[:, 1]))], 1).astype(np.float32).ravel())
        while len(o.data.uv_layers) > 1:
            o.data.uv_layers.remove(o.data.uv_layers[1])
        o.data.uv_layers[0].name = "src"
    for o in new - set(found):
        bpy.data.objects.remove(o)
    bpy.ops.object.select_all(action="DESELECT")
    for o in found:
        o.select_set(True)
    bpy.context.view_layer.objects.active = found[0]
    if len(found) > 1:
        bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    p = np.empty(len(o.data.vertices) * 3, np.float32)
    o.data.vertices.foreach_get("co", p)
    p = p.reshape(-1, 3)
    low, high = p.min(0), p.max(0)
    if min(high[:2] - low[:2]) > .5 * (high[2] - low[2]):    # it is taken to be 1.80 m tall
        raise SystemExit("STOP: this model is a bust or a sitting person. Pick somebody who stands, shown from head to toe")
    o.data.transform(Matrix.Scale(1.80 / (high[2] - low[2]), 4) @ Matrix.Translation((-(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2, -low[2])))
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z < below], context="VERTS")
    top = [v.co for v in bm.verts if v.co.z > 1.68]
    mid = Vector([(min(c[k] for c in top) + max(c[k] for c in top)) / 2 for k in (0, 1)] + [1.65])
    yaw, pitch, roll = (math.radians(a) for a in turn)
    bm.transform(Matrix.Translation((0, 0, 1.65)) @ Matrix.Rotation(roll, 4, "Y") @ Matrix.Rotation(pitch, 4, "X") @ Matrix.Rotation(yaw, 4, "Z") @ Matrix.Translation(-mid))
    bm.to_mesh(o.data)
    bm.free()
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    bpy.ops.mesh.customdata_custom_splitnormals_clear()
    o.data.shade_smooth()
    return o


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


def marked(folder, marks, apart):
    """A whole figure where its person's eyes are: the mesh, its points there, and which of them are hair and which are waste."""
    src = load(folder, marks["turn"])
    S, tree = places(src).astype(float), tree_from(src)

    def ahead(px, pz):
        hit = tree.ray_cast(Vector(((px - 500) * STEP, -1, 1.62 + (500 - pz) * STEP)), Vector((0, 1, 0)))[0]
        if hit is None:
            raise SystemExit(f"STOP: the eye at {px, pz} is not on the face: read it off marks_front.jpg again")
        return np.array(hit)
    a, b = (ahead(*m) for m in marks["eyes"])
    k = 2 * apart / np.linalg.norm(b - a)
    if not .75 < k < 1.35:    # a whole person 1.80 m tall has their eyes about 63 mm apart
        raise SystemExit(f"STOP: the eyes are {2000 * apart / k:.0f} mm apart on somebody 1.80 m tall. Mark them again")
    S = (S - (a + b) / 2) * k + EYES
    c = point_colour(src, os.path.join(folder, "textures"))
    top, sat = c.max(1), (c.max(1) - c.min(1)) / np.maximum(c.max(1), .01)
    hairy, waste = (marks[k](top, sat, *S.T) if k in marks else np.zeros(len(S), bool) for k in ("hairy", "waste"))
    return src, S, hairy, waste

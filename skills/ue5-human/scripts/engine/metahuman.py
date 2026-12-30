"""Lets body.py dress a MetaHuman. Its bare body is stood exactly as the mannequin, so that clothes are cut, hung and painted on it as on anybody;
the finished clothes are carried back to how the MetaHuman rests, and go with its own bones. The dressing itself is wear.py's.
"""
import math

import bpy
import numpy as np
from mathutils import Matrix

from mesh import corners, triangles
from raster import draw
from wear import Wearer, booted, fit, joints

SPINE = ("pelvis", "spine_01", "spine_02", "spine_03", "spine_04", "spine_05", "neck_01", "neck_02", "head")
LIMBS = (("clavicle", "upperarm"), ("upperarm", "lowerarm"), ("lowerarm", "hand"), ("hand", "middle_01"), ("thigh", "calf"), ("calf", "foot"))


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


def way(here, there):
    """What takes each bone from one skeleton's rest to the other's: {bone: 4x4}. Turned with the limb, and as long as it is there."""
    def along(a, b):
        d, g = here[b] - here[a], there[b] - there[a]
        u, long = np.array(d.normalized()), g.length / d.length
        thick = (long + size) / 2
        grow = Matrix((np.eye(3) * thick + np.outer(u, u) * (long - thick)).tolist())
        return Matrix.Translation(there[a]) @ (d.rotation_difference(g).to_matrix() @ grow).to_4x4() @ Matrix.Translation(-here[a])
    size = there["head"].z / here["head"].z
    # The two divide the back differently (one joint lies 7 cm higher in the mannequin, which made a hump): only its ends go to the mannequin's, and the rest in between.
    there, low, high = dict(there), "pelvis", "neck_01"
    ends = [there[n] - here[n] * size for n in (low, high)]
    for n in SPINE[1:SPINE.index(high)]:
        there[n] = here[n] * size + ends[0].lerp(ends[1], (here[n].z - here[low].z) / (here[high].z - here[low].z))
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


class Meta(Wearer):
    def __init__(s, path, skeleton):
        body, rig = bring(path)
        super().__init__(body, rig, skeleton, way(joints(rig), joints(skeleton, .01)))

    def back(s, whole):
        whole = super().back(whole)
        s.hide, feet = sheet(s.body, s.unseen), booted(s.body, whole)
        s.feet = sheet(s.body, feet[triangles(s.body)[0]].all(1)) if feet.any() else None
        s.fit = fit(s.rig, s.body, whole, unseen=s.unseen)
        for pose, x in s.fit["poses"].items():
            print("WEAR fit", pose, {k: v for k, v in x.items() if v}, "of", s.fit["covered"])
        return whole


def sheet(body, gone, size=2048):
    """For Unreal, as a picture (its BodyHiddenFaceMap): black where the body may be cut away under this outfit. White is what stays, and a little round it."""
    tri, corner = triangles(body)
    uv = corners(body, 0)[corner]
    skin = uv[..., 0].min(1) >= 1    # the face has the first square, the body the second
    stays = uv[skin & ~gone]
    _, white = draw((stays.reshape(-1, 2) - (1, 0)) * size, np.arange(len(stays) * 3).reshape(-1, 3), (size, size), np.ones((len(stays) * 3, 1), np.float32))
    for _ in range(3):
        white = white | np.roll(white, 1, 0) | np.roll(white, -1, 0) | np.roll(white, 1, 1) | np.roll(white, -1, 1)
    return np.repeat(white[..., None].astype(np.float32), 3, 2)

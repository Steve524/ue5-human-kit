"""Poses a finished person, for the measurements and the pictures. Turns are in degrees about the world's axes: x to her left, y back, z up."""
import math

import bpy
from mathutils import Matrix, Quaternion

# How the arms hang when people stand in the game (the middle of Unreal's MM_Idle, both sides evened out): the left side's turns, seen from the chest.
ARMS_DOWN = dict(clavicle=(.9985, -.0381, -.0349, -.0151), upperarm=(.9687, .0735, .1354, -.1947), lowerarm=(.9684, .1577, .1220, -.1504), hand=(.9524, .1568, .2512, .0723))
POSES = {
    "rest": {},
    "stand": {},
    "walk": {"thigh_l": (-28, 0, 0), "calf_l": (12, 0, 0), "foot_l": (5, 0, 0), "thigh_r": (18, 0, 0), "calf_r": (32, 0, 0), "foot_r": (25, 0, 0),
             "upperarm_l": (22, 0, 0), "upperarm_r": (-22, 0, 0), "lowerarm_r": (-12, 0, 0)},
    "sit": {"thigh_l": (-82, 0, 0), "thigh_r": (-82, 0, 0), "calf_l": (84, 0, 0), "calf_r": (84, 0, 0), "upperarm_l": (-22, 0, 0), "upperarm_r": (-22, 0, 0), "lowerarm_l": (-32, 0, 0), "lowerarm_r": (-32, 0, 0)},
    "reach": {"clavicle_l": (0, -18, 0), "clavicle_r": (0, 18, 0), "upperarm_l": (0, -95, 0), "upperarm_r": (0, 95, 0), "lowerarm_l": (0, -10, 0), "lowerarm_r": (0, 10, 0)},
    "look": {"neck_01": (0, 0, 18), "neck_02": (0, 0, 14), "head": (-8, 0, 22)},
}
MORE = {    # for a MetaHuman's clothes only (metahuman.py): measure.py goes through all of POSES
    "run": {"thigh_l": (-58, 0, 0), "calf_l": (28, 0, 0), "foot_l": (10, 0, 0), "thigh_r": (24, 0, 0), "calf_r": (100, 0, 0), "foot_r": (30, 0, 0),
            "upperarm_l": (38, 0, 0), "upperarm_r": (-30, 0, 0), "lowerarm_l": (-40, 0, 0), "lowerarm_r": (-105, 0, 0)},
}
HANGING = ("stand", "walk", "run", "sit", "look")    # those with the arms at the sides


def turned(way):
    x, y, z = (math.radians(a) for a in way)
    return Quaternion((0, 0, 1), z) @ Quaternion((1, 0, 0), x) @ Quaternion((0, 1, 0), y)


def bend(rig, pose):
    """Puts the skeleton into a pose. Returns what that does to the head, in centimetres."""
    turns = {**POSES, **MORE}[pose]
    turn, down, at = {}, {}, {}    # each bone's swing, how far it hangs, and where that puts it
    for b in rig.pose.bones:    # parents come first
        rest, up = b.bone.matrix_local, b.parent
        q = turn[up.name].copy() if up else Quaternion()
        hang = down.get(up.name, Quaternion()) if up else Quaternion()
        here = (at[up.name] @ up.bone.matrix_local.inverted() @ rest).translation if up else rest.translation.copy()
        if b.name in turns:
            q = q @ turned(turns[b.name])
        if pose in HANGING and b.name[:-2] in ARMS_DOWN:
            w, x, y, z = ARMS_DOWN[b.name[:-2]]
            hang = Quaternion((w, x, y, z) if b.name.endswith("_l") else (w, x, -y, -z))
        down[b.name] = hang
        m = (q @ hang @ rest.to_quaternion()).to_matrix().to_4x4()
        m.translation = here
        turn[b.name], at[b.name] = q, m
    for b in rig.pose.bones:
        rest, up = b.bone.matrix_local, b.parent
        local = rest.inverted() @ at[b.name] if not up else (up.bone.matrix_local.inverted() @ rest).inverted() @ at[up.name].inverted() @ at[b.name]
        b.rotation_mode = "QUATERNION"
        b.location, b.rotation_quaternion, b.scale = local.to_translation(), local.to_quaternion(), (1, 1, 1)
    bpy.context.view_layer.update()
    return at["head"] @ rig.data.bones["head"].matrix_local.inverted()


def posed(o, rig, pose):
    """The mesh in that pose, as a mesh of its own, in metres. And what the pose does to the head."""
    head = bend(rig, pose)
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    me.transform(Matrix.Scale(.01, 4))
    head.translation /= 100
    return me, head

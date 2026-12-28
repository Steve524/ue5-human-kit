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
# Unreal's own way to stand (MM_Idle), and both ends of the longest step in its walk and run (MF_Unarmed_Walk_Fwd, MF_Unarmed_Jog_Fwd): how far each bone is turned from its rest, seen from the world.
# For wear.py, which fits clothes; measure.py goes through all of POSES.
GAME = {
    "idle": {"pelvis": (.981, .009, -.011, -.191), "spine_01": (.980, .064, .011, -.189), "spine_02": (.980, .074, .002, -.188), "spine_03": (.979, .088, -.006, -.186),
             "spine_04": (.978, .094, -.011, -.184), "spine_05": (.978, .094, -.013, -.185), "clavicle_l": (.980, .074, -.006, -.186), "clavicle_r": (.985, .081, .011, -.154),
             "upperarm_l": (.922, .174, .142, -.315), "upperarm_r": (.962, .172, -.203, .069), "lowerarm_l": (.919, .281, .101, -.259), "lowerarm_r": (.949, .245, -.194, .037),
             "hand_l": (.942, .285, .172, -.041), "hand_r": (.890, .217, -.312, -.251), "thigh_l": (.987, -.131, -.038, -.080), "thigh_r": (.977, .008, .038, -.209),
             "calf_l": (.999, -.002, -.036, -.008), "calf_r": (.954, .107, .009, -.281), "foot_l": (.994, .017, .018, -.102), "foot_r": (.940, .018, .002, -.340)},
    "stride": {"pelvis": (.998, -.022, .016, .062), "spine_01": (.998, .038, .027, .043), "spine_02": (.997, .075, .018, .028), "spine_03": (.997, .081, .009, .015),
               "spine_04": (.994, .106, -.000, .001), "spine_05": (.994, .106, -.001, .004), "clavicle_l": (.991, .113, -.068, -.037), "clavicle_r": (.993, .110, .004, .032),
               "upperarm_l": (.980, -.020, .118, -.158), "upperarm_r": (.940, .258, -.162, -.155), "lowerarm_l": (.940, -.196, .129, -.249), "lowerarm_r": (.824, .475, -.165, -.261),
               "hand_l": (.923, -.219, .249, -.195), "hand_r": (.728, .653, -.164, -.130), "thigh_l": (.970, .238, .036, .032), "thigh_r": (.935, -.344, -.040, .071),
               "calf_l": (.885, .462, .055, .028), "calf_r": (.991, -.098, -.046, .082), "foot_l": (.808, .577, .090, .076), "foot_r": (.999, -.037, -.017, -.001)},
    "stride_on": {"pelvis": (.990, -.044, .019, -.132), "spine_01": (.994, .026, .023, -.106), "spine_02": (.994, .077, .003, -.075), "spine_03": (.995, .093, -.006, -.046),
                  "spine_04": (.992, .124, -.013, -.015), "spine_05": (.992, .124, -.019, -.011), "clavicle_l": (.991, .130, .028, -.026), "clavicle_r": (.988, .127, .072, .059),
                  "upperarm_l": (.928, .332, .133, .103), "upperarm_r": (.971, .003, -.072, .226), "lowerarm_l": (.830, .508, .118, .199), "lowerarm_r": (.955, -.078, -.085, .273),
                  "hand_l": (.814, .496, .113, .281), "hand_r": (.961, -.073, -.168, .210), "thigh_l": (.936, -.344, .034, -.072), "thigh_r": (.971, .227, -.030, -.062),
                  "calf_l": (.977, -.203, .025, -.059), "calf_r": (.924, .375, -.046, -.064), "foot_l": (.988, -.136, .071, -.016), "foot_r": (.965, .248, -.071, -.041)},
    "run": {"pelvis": (.993, .077, .081, .030), "spine_01": (.991, .126, .053, -.011), "spine_02": (.982, .183, .028, -.045), "spine_03": (.976, .204, .009, -.077),
            "spine_04": (.965, .238, -.013, -.107), "spine_05": (.965, .239, -.014, -.107), "clavicle_l": (.958, .194, -.116, -.175), "clavicle_r": (.955, .265, .111, -.074),
            "upperarm_l": (.897, -.144, .045, -.415), "upperarm_r": (.730, .669, -.066, -.125), "lowerarm_l": (.516, -.578, .158, -.613), "lowerarm_r": (.905, .397, -.149, .029),
            "hand_l": (.403, -.628, .438, -.501), "hand_r": (.965, .088, -.245, -.021), "thigh_l": (.931, .361, .061, -.002), "thigh_r": (.862, -.486, -.033, .141),
            "calf_l": (.886, .460, .059, -.002), "calf_r": (.964, .220, -.034, .144), "foot_l": (.735, .660, .130, .087), "foot_r": (.985, .142, .087, .035)},
    "run_on": {"pelvis": (.997, .063, -.031, .033), "spine_01": (.990, .116, -.030, .071), "spine_02": (.979, .174, -.021, .108), "spine_03": (.970, .197, -.014, .143),
               "spine_04": (.957, .230, -.002, .177), "spine_05": (.957, .229, -.011, .176), "clavicle_l": (.929, .297, -.138, .170), "clavicle_r": (.930, .159, .218, .249),
               "upperarm_l": (.816, .551, .025, .172), "upperarm_r": (.908, -.024, -.106, .404), "lowerarm_l": (.978, .180, .082, -.068), "lowerarm_r": (.622, -.475, -.235, .577),
               "hand_l": (.957, -.064, .281, .017), "hand_r": (.465, -.661, -.413, .418), "thigh_l": (.893, -.450, .009, .006), "thigh_r": (.942, .307, -.117, .064),
               "calf_l": (.994, .017, .070, -.082), "calf_r": (.768, .622, -.123, .093), "foot_l": (.982, -.049, .154, -.096), "foot_r": (.605, .785, -.124, -.046)},
}
HANGING = ("stand", "walk", "sit", "look")    # those with the arms at the sides


def turned(way):
    x, y, z = (math.radians(a) for a in way)
    return Quaternion((0, 0, 1), z) @ Quaternion((1, 0, 0), x) @ Quaternion((0, 1, 0), y)


def bend(rig, pose):
    """Puts the skeleton into a pose. Returns what that does to the head, in centimetres.
    rig["narrow"]: how far its arms were set in from the mannequin's, in centimetres. When it moves, the game puts them back out."""
    narrow = rig.get("narrow", 0) if pose != "rest" else 0
    turns, whole = POSES.get(pose, {}), GAME.get(pose, {})
    turn, down, at = {}, {}, {}    # each bone's swing, how far it hangs, and where that puts it
    for b in rig.pose.bones:    # parents come first
        rest, up = b.bone.matrix_local, b.parent
        if narrow and b.name in ("upperarm_l", "upperarm_r"):
            rest = Matrix.Translation(((narrow if b.name.endswith("_l") else -narrow), 0, 0)) @ rest
        q = turn[up.name].copy() if up else Quaternion()
        hang = down.get(up.name, Quaternion()) if up else Quaternion()
        here = (at[up.name] @ up.bone.matrix_local.inverted() @ rest).translation if up else rest.translation.copy()
        if b.name in turns:
            q = q @ turned(turns[b.name])
        if b.name in whole:
            q = Quaternion(whole[b.name])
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

"""Speech as files of the project: the sound, and an animation that moves the face to it. meta_picture.py imports this, and films the result.

An open person's animation is for the part Body of BP_<who>: they stand in the mannequin's idle, and the curves drive the face's morph targets.
A MetaHuman's is for the part Face, and has nothing but the curves of Epic's rig: whatever the body does goes on.
"""
import json

import unreal

# What engine/talk.py calls a move: the morph targets of an open face, and the controls of Epic's rig
BOTH = lambda n, a="_L", b="_R": (n + a, n + b)
FOUR = lambda n: tuple(n + q for q in ("UL", "UR", "DL", "DR"))
OPEN = dict(jaw=("jawOpen",), funnel=("mouthFunnel",), pucker=("mouthPucker",), stretch=BOTH("mouthStretch"), smile=BOTH("mouthSmile"), upper=BOTH("mouthUpperUp"), lower=BOTH("mouthLowerDown"), press=BOTH("mouthPress"),
            roll_lower=("mouthRollLower",), roll_upper=("mouthRollUpper",), blink=BOTH("eyeBlink"), brow_inner=BOTH("browInnerUp"), brow_outer=BOTH("browOuterUp"),
            eyes_left=("eyeLookOut_L", "eyeLookIn_R"), eyes_right=("eyeLookIn_L", "eyeLookOut_R"), eyes_down=BOTH("eyeLookDown"))
EPIC = dict(jaw=("jawOpen",), funnel=FOUR("mouthFunnel"), pucker=FOUR("mouthLipsPurse"), stretch=BOTH("mouthStretch", "L", "R"), smile=BOTH("mouthCornerPull", "L", "R"), upper=BOTH("mouthUpperLipRaise", "L", "R"),
            lower=BOTH("mouthLowerLipDepress", "L", "R"), press=BOTH("mouthLipsPress", "L", "R"), roll_lower=BOTH("mouthLowerLipRollIn", "L", "R"), roll_upper=BOTH("mouthUpperLipRollIn", "L", "R"), blink=BOTH("eyeBlink", "L", "R"),
            brow_inner=BOTH("browRaiseIn", "L", "R"), brow_outer=BOTH("browRaiseOuter", "L", "R"), eyes_left=BOTH("eyeLookLeft", "L", "R"), eyes_right=BOTH("eyeLookRight", "L", "R"), eyes_down=BOTH("eyeLookDown", "L", "R"))
FURTHER = dict(funnel=1.5, pucker=1.8)    # Epic's lips round less for the same number
tools, lib = unreal.AssetToolsHelpers.get_asset_tools(), unreal.EditorAssetLibrary


def need(what, why):
    if not what:
        raise RuntimeError(why)
    return what


def sound(file, home, name):
    t = unreal.AssetImportTask()
    t.filename, t.destination_path, t.destination_name, t.automated, t.replace_existing, t.save = file, home, name, True, True, False
    tools.import_asset_tasks([t])
    a = need(lib.load_asset(f"{home}/{name}"), f"Unreal did not import {file}")
    need(lib.save_loaded_asset(a, False), f"could not save {name}: is the project open in the editor?")
    return a


def animation(said, skeleton, home, name, epic, stands=None):
    """said: what talk.py wrote. stands: the animation the body stands in, round and round."""
    path = f"{home}/{name}"
    if lib.does_asset_exist(path):
        lib.delete_asset(path)
    make = unreal.AnimSequenceFactory()
    make.set_editor_property("target_skeleton", skeleton)
    a = need(tools.create_asset(name, home, unreal.AnimSequence, make), f"could not make {path}")
    fps, rows = said["fps"], said["frames"]
    how = a.get_editor_property("controller")
    how.open_bracket("speech", False)
    how.set_frame_rate(unreal.FrameRate(fps, 1), False)
    how.set_number_of_frames(unreal.FrameNumber(len(rows) - 1), False)
    if stands:
        long, options = stands.get_play_length(), unreal.AnimPoseEvaluationOptions()
        turn = max(round(long * fps), 1)
        poses = [unreal.AnimPoseExtensions.get_anim_pose_at_time(stands, long * k / turn, options) for k in range(turn)]
        for bone in unreal.AnimPoseExtensions.get_bone_names(poses[0]):
            at = [unreal.AnimPoseExtensions.get_bone_pose(p, bone, unreal.AnimPoseSpaces.LOCAL) for p in poses]
            keys = [at[k % turn] for k in range(len(rows))]
            how.add_bone_curve(bone, False)
            how.set_bone_track_keys(bone, [t.translation for t in keys], [t.rotation for t in keys], [t.scale3d for t in keys], False)
    times, tell = [k / fps for k in range(len(rows))], unreal.AnimationLibrary
    for i, move in enumerate(said["moves"]):
        for n in (EPIC if epic else OPEN)[move]:
            n = "CTRL_expressions_" + n if epic else n
            tell.add_curve(a, n, unreal.RawCurveTrackTypes.RCT_FLOAT, False)
            tell.add_float_curve_keys(a, n, times, [min(r[i] * (FURTHER.get(move, 1) if epic else 1), 1) for r in rows])
    how.close_bracket(False)
    need(lib.save_loaded_asset(a, False), f"could not save {name}: is the project open in the editor?")
    return a


def moves(mesh, name):
    """Whether curves move the morph targets of this mesh: it says so itself, or its skeleton does."""
    own = mesh.has_asset_user_data_of_class(unreal.load_class(None, "/Script/Engine.AnimCurveMetaData")) if hasattr(mesh, "has_asset_user_data_of_class") else False
    return own or hasattr(mesh.skeleton, "get_curve_meta_data_morph_target") and mesh.skeleton.get_curve_meta_data_morph_target(name)


def made(file, says, who, body, face, stands):
    """The two files of one speech, in /Game/Humans/<who>. file: without its ending, a .json of talk.py's and a .wav beside it. Gives the animation."""
    with open(file + ".json", encoding="utf-8") as f:
        said = json.load(f)
    home = f"/Game/Humans/{who}"
    need(face or moves(body, "jawOpen"), f"{who} was made by an older kit, and no animation moves their face. Run `human.py check {who}` and `import {who}` again")
    sound(file + ".wav", home, f"S_{who}_{says}")
    a = animation(said, (face or body).skeleton, home, f"A_{who}_{says}", bool(face), None if face else stands)
    unreal.log(f"HUMAN speech {says}: {len(said['frames'])} frames")
    return a

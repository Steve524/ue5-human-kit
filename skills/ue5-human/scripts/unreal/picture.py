"""Takes an imported person's picture inside Unreal, playing the mannequin's own animations. Run by `human.py import` in a windowless editor, which it closes.

Writes <HUMAN_FROM>/unreal_<view>.png. Nothing is saved to the project: the level is a new one that is never kept.
"""
import os
import traceback

import unreal

FROM, WHO = os.environ["HUMAN_FROM"], os.environ["HUMAN_WHO"]
ANIMS = "/Game/Characters/Mannequins/Anims/Unarmed/"
# view: (animation, seconds into it, camera from, camera to, field of view), in centimetres; the person faces +Y
VIEWS = {"face": ("MM_Idle", .5, (18, 95, 166), (0, 0, 161), 32), "stand": ("MM_Idle", .5, (60, 330, 120), (0, 0, 92), 36), "walk": ("Walk/MF_Unarmed_Walk_Fwd", .35, (-210, 270, 120), (0, 0, 92), 36), "run": ("Jog/MF_Unarmed_Jog_Fwd", .30, (300, 170, 120), (0, 0, 92), 38)}
WAIT = 90    # frames for the first picture's textures and shaders to settle, and a few for each after it


def need(what):
    if not what:
        raise RuntimeError(f"/Game/Humans/{WHO}/{WHO} is not in this project")
    return what


def spawn(kind, at=(0, 0, 0), turn=(0, 0, 0)):
    return unreal.get_editor_subsystem(unreal.EditorActorSubsystem).spawn_actor_from_class(kind, unreal.Vector(*at), unreal.Rotator(roll=turn[0], pitch=turn[1], yaw=turn[2]))


class Shoot:
    def __init__(s):
        unreal.EditorLoadingAndSavingUtils.new_blank_map(False)
        s.world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
        unreal.SystemLibrary.execute_console_command(s.world, "r.TextureStreaming 0")    # whole textures at once: half-loaded ones look like cracked skin
        sun = spawn(unreal.DirectionalLight, turn=(0, -38, -60)).light_component
        sun.set_intensity(1.8)
        sun.set_editor_property("atmosphere_sun_light", True)
        spawn(unreal.SkyAtmosphere)
        sky = spawn(unreal.SkyLight).light_component
        sky.set_editor_property("source_type", unreal.SkyLightSourceType.SLS_SPECIFIED_CUBEMAP)    # the shadow side needs light too, and a sky captured in this short a life is black
        sky.set_editor_property("cubemap", unreal.load_asset("/Engine/MapTemplates/Sky/DaylightAmbientCubemap"))
        sky.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
        sky.set_intensity(1.1)
        floor = spawn(unreal.StaticMeshActor).static_mesh_component
        floor.set_static_mesh(unreal.load_asset("/Engine/BasicShapes/Plane"))
        floor.set_world_scale3d(unreal.Vector(60, 60, 1))
        s.actor = None
        s.target = unreal.RenderingLibrary.create_render_target2d(s.world, 1000, 1200, unreal.TextureRenderTargetFormat.RTF_RGBA8_SRGB)
        s.eye = spawn(unreal.SceneCapture2D).capture_component2d
        s.eye.set_editor_property("texture_target", s.target)
        s.eye.set_editor_property("capture_source", unreal.SceneCaptureSource.SCS_FINAL_COLOR_LDR)
        fixed = unreal.PostProcessSettings()    # the same exposure for every person, or a white shirt darkens a face
        for k, v in dict(auto_exposure_min_brightness=1., auto_exposure_max_brightness=1.).items():
            fixed.set_editor_property("override_" + k, True)
            fixed.set_editor_property(k, v)
        s.eye.set_editor_property("post_process_settings", fixed)
        s.eye.set_editor_property("always_persist_rendering_state", True)    # eyes adapt and light settles over frames
        s.left, s.now, s.wait = list(VIEWS.items()), None, 0
        s.hook = unreal.register_slate_post_tick_callback(s.tick)

    def stand(s, anim, when):
        """A fresh one for every view: the editor takes a still pose only from the first animation a body is given."""
        if s.actor:
            s.actor.destroy_actor()
        s.actor = spawn(unreal.SkeletalMeshActor)
        body = s.actor.skeletal_mesh_component
        body.set_skinned_asset_and_update(need(unreal.load_asset(f"/Game/Humans/{WHO}/{WHO}")))
        body.set_forced_lod(1)
        body.set_update_animation_in_editor(True)
        a = unreal.load_asset(ANIMS + anim)
        if a:
            body.override_animation_data(a, False, False, when, 0)
        else:    # a project may lack the animations: then as they rest
            unreal.log(f"HUMAN no {anim} in this project")

    def tick(s, _):
        try:
            s.step()
        except Exception:
            unreal.log_error(traceback.format_exc())
            s.end()

    def step(s):
        if s.now is None:
            if not s.left:
                unreal.log(f"HUMAN pictures of {WHO} done")
                return s.end()
            s.now, (anim, when, at, to, wide) = s.left.pop(0)
            s.stand(anim, when)
            at, to = unreal.Vector(*at), unreal.Vector(*to)
            s.eye.get_owner().set_actor_location_and_rotation(at, unreal.MathLibrary.find_look_at_rotation(at, to), False, False)
            s.eye.set_editor_property("fov_angle", wide)
            s.wait = WAIT if len(s.left) == len(VIEWS) - 1 else 30
        s.eye.capture_scene()
        s.wait -= 1
        if s.wait <= 0:
            unreal.RenderingLibrary.export_render_target(s.world, s.target, FROM, f"unreal_{s.now}.png")
            s.now = None

    def end(s):
        unreal.unregister_slate_post_tick_callback(s.hook)
        unreal.EditorPythonScripting.set_keep_python_script_alive(False)    # and with that it closes


unreal.EditorPythonScripting.set_keep_python_script_alive(True)    # or the editor closes before it has drawn a frame
Shoot()

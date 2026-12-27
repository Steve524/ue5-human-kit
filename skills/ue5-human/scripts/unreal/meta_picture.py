"""Takes a MetaHuman's stills and moving pictures in play. Run by `human.py import` in a windowless editor, which it closes.

In play, because outside it the editor lets a MetaHuman's head part from the neck. Every frame is one thirtieth of a second
of the person's time, however long the computer needs for it, and a clip is a whole turn of its animation: it loops.

HUMAN_WHO, HUMAN_FROM (their folder) and HUMAN_BLUEPRINT (/Game/.../BP_who). HUMAN_ONLY may name some of: stills, walk, run, turn.
Writes <HUMAN_FROM>/unreal_<view>.png, <HUMAN_FROM>/frames/<clip>_<view>_0000.png and on, and film.json, which video.py reads.
Nothing is saved to the project: the level and the floor's material are new ones that are never kept.
"""
import glob
import json
import os
import re
import time
import traceback

import unreal

FROM, WHO, BLUEPRINT = (os.environ["HUMAN_" + k].replace("\\", "/") for k in ("FROM", "WHO", "BLUEPRINT"))
ONLY = os.environ.get("HUMAN_ONLY", "stills walk run turn").replace(",", " ").split()
ANIMS = "/Game/Characters/Mannequins/Anims/Unarmed/"
IDLE = "MM_Idle"
FPS, WIDE, HIGH = 30, 960, 1200
SETTLE = 2.    # seconds of their time before the first frame, for hair to come to rest and light to gather
# view: (camera from, camera to, field of view), in centimetres; the person faces +Y
STILLS = {"face": ((18, 95, 160), (0, 5, 153), 28), "near": ((60, 150, 165), (0, 0, 138), 34), "front": ((50, 520, 115), (0, 0, 85), 20), "back": ((-70, -520, 125), (0, 0, 85), 20)}
LAYERS = {"body": "body", "hair": "body hair", "clothes": "clothes", "all": "body hair clothes"}    # picture: what is seen in it
CLIPS = {"walk": ("Walk/MF_Unarmed_Walk_Fwd", {"quarter": ((-300, 430, 125), (0, 0, 85), 20), "side": ((-520, 0, 105), (0, 0, 85), 20)}),
         "run": ("Jog/MF_Unarmed_Jog_Fwd", {"quarter": ((-300, 430, 125), (0, 0, 84), 23), "side": ((-520, 0, 105), (0, 0, 84), 23)}),
         "turn": (IDLE, {"front": ((0, 520, 115), (0, 0, 85), 20)})}
GROUND = """float2 at = abs(frac(P.xy * SIZE / Every + .5) - .5) * Every;
float2 soft = max(fwidth(P.xy * SIZE), .01);
float2 line2 = 1 - smoothstep(.35, .35 + soft, at);
return lerp(float3(.20, .195, .185), float3(.13, .127, .12), max(line2.x, line2.y)) * (1 - Far);"""
BACKDROP = (.21, .215, .22)
FLOOR = 400    # metres
STIFF = .15    # how hard hair is to bend; MetaHumans come with .01


def spawn(kind, at=(0, 0, 0), turn=(0, 0, 0), tag=None):
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    make = actors.spawn_actor_from_class if isinstance(kind, type) else actors.spawn_actor_from_object
    a = make(kind, unreal.Vector(*at), unreal.Rotator(roll=turn[0], pitch=turn[1], yaw=turn[2]))
    if tag:
        a.set_editor_property("tags", [tag])    # play makes a copy of everything: this finds it again
    return a


def material(name, build, **props):
    m = unreal.AssetToolsHelpers.get_asset_tools().create_asset(name, "/Game/Humans/Film", unreal.Material, unreal.MaterialFactoryNew())
    for k, v in props.items():
        m.set_editor_property(k, v)
    mel = unreal.MaterialEditingLibrary

    def node(kind, **props):
        x = mel.create_material_expression(m, getattr(unreal, "MaterialExpression" + kind), -600, 0)
        for k, v in props.items():
            x.set_editor_property(k, v)
        return x
    for x, to in build(node, mel.connect_material_expressions):
        mel.connect_material_property(x, "", getattr(unreal.MaterialProperty, to))
    mel.recompile_material(m)
    return m


def ground(node, link):
    """Plain paving, which melts into the backdrop with distance: no horizon."""
    def custom(code, **inputs):
        names = [unreal.CustomInput() for _ in inputs]
        for i, k in zip(names, inputs):
            i.set_editor_property("input_name", k)
        x = node("Custom", code=code, output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT3, inputs=names)
        for k, v in inputs.items():
            link(v, "", x, k)
        return x
    far = custom("return smoothstep(500., 2200., D);", D=node("PixelDepth"))
    yield custom(GROUND.replace("SIZE", f"{FLOOR}."), P=node("LocalPosition"), Every=node("ScalarParameter", parameter_name="Every", default_value=150), Far=far), "MP_BASE_COLOR"
    yield custom("return Far * C;", Far=far, C=node("Constant3Vector", constant=unreal.LinearColor(*BACKDROP))), "MP_EMISSIVE_COLOR"
    yield node("Constant", r=.9), "MP_ROUGHNESS"
    yield node("Constant", r=.1), "MP_SPECULAR"


def backdrop(node, link):
    yield node("Constant3Vector", constant=unreal.LinearColor(*BACKDROP)), "MP_EMISSIVE_COLOR"


def calm(person):
    """Hair as MetaHumans have it is so limp that a walk throws it about and a run lays it over the face. Stiffer, it swings.

    Before play only: in play the hair would vanish. Leaves alone hair that does not move, is stiffer already, or was set by somebody."""
    for n in range(len(person.get_components_by_class(unreal.GroomComponent))):
        hair = person.get_components_by_class(unreal.GroomComponent)[n]
        asset, now = hair.get_editor_property("groom_asset"), hair.get_editor_property("simulation_settings").copy()
        groups = [g.export_text() for g in asset.get_editor_property("hair_groups_physics")] if asset else []    # their values are closed to Python, but not their text
        limp = [g for g in groups if "EnableSimulation=True" in g and float(re.search(r"BendStiffness=([\d.]+)", g)[1]) < STIFF]
        if not limp or now.get_editor_property("override_settings"):
            continue
        own = {k: float(re.search(rf"\b{v}=([\d.]+)", limp[0])[1]) for k, v in dict(stretch_damping="StretchDamping", stretch_stiffness="StretchStiffness", static_friction="StaticFriction", kinetic_friction="KineticFriction", strands_viscosity="StrandsViscosity", collision_radius="CollisionRadius").items()}
        for part, values in dict(simulation_setup=dict(linear_velocity_scale=.3, angular_velocity_scale=.3), solver_settings=dict(enable_simulation=True), material_constraints=dict(own, bend_stiffness=STIFF, bend_damping=.1)).items():
            x = now.get_editor_property(part).copy()
            for k, v in values.items():
                x.set_editor_property(k, v)
            now.set_editor_property(part, x)
        now.set_editor_property("override_settings", True)
        hair.set_editor_property("simulation_settings", now)


def scene():
    """Soft daylight, the same for everybody."""
    unreal.EditorLoadingAndSavingUtils.new_blank_map(False)
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    for command in ("r.TextureStreaming 0", "t.MaxFPS 0"):    # whole textures at once: half-loaded ones look like cracked skin
        unreal.SystemLibrary.execute_console_command(world, command)
    clock = world.get_world_settings()
    clock.set_editor_property("min_undilated_frame_time", 1 / FPS)    # not less and not more: every frame is as long as the last
    clock.set_editor_property("max_undilated_frame_time", 1 / FPS)
    sun = spawn(unreal.DirectionalLight, turn=(0, -42, -65)).light_component
    sun.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
    sun.set_intensity(1.15)
    sun.set_light_color(unreal.LinearColor(1, .95, .88))
    sun.set_editor_property("light_source_angle", 6.)    # a thin haze before it: soft edges to the shadows
    sky = spawn(unreal.SkyLight).light_component
    sky.set_editor_property("source_type", unreal.SkyLightSourceType.SLS_SPECIFIED_CUBEMAP)    # a sky captured in this short a life is black
    sky.set_editor_property("cubemap", unreal.load_asset("/Engine/MapTemplates/Sky/DaylightAmbientCubemap"))
    sky.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
    sky.set_intensity(.6)
    for shape, size, look, tag in (("Plane", FLOOR, material("M_ground", ground), "ground"), ("Sphere", 700, material("M_backdrop", backdrop, shading_model=unreal.MaterialShadingModel.MSM_UNLIT, two_sided=True), None)):
        mesh = spawn(unreal.StaticMeshActor, tag=tag).static_mesh_component
        mesh.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
        mesh.set_static_mesh(unreal.load_asset("/Engine/BasicShapes/" + shape))
        mesh.set_material(0, look)
        mesh.set_world_scale3d(unreal.Vector(size, size, size))
        mesh.set_cast_shadow(False)
        mesh.set_editor_property("affect_dynamic_indirect_lighting", tag == "ground")
    fixed = unreal.PostProcessSettings()    # the same exposure for every person, or a white shirt darkens a face
    for k, v in dict(auto_exposure_min_brightness=1., auto_exposure_max_brightness=1., vignette_intensity=0.).items():
        fixed.set_editor_property("override_" + k, True)
        fixed.set_editor_property(k, v)
    for n in range(max(len(STILLS), *(len(v) for _, v in CLIPS.values()))):
        eye = spawn(unreal.SceneCapture2D, tag=f"eye{n}").capture_component2d
        film = unreal.RenderingLibrary.create_render_target2d(world, WIDE, HIGH, unreal.TextureRenderTargetFormat.RTF_RGBA8_SRGB)
        for k, v in dict(texture_target=film, capture_source=unreal.SceneCaptureSource.SCS_FINAL_COLOR_LDR, post_process_settings=fixed, capture_every_frame=False, capture_on_movement=False,
                         always_persist_rendering_state=True).items():    # light and edges settle over frames
            eye.set_editor_property(k, v)
    blueprint = unreal.load_asset(BLUEPRINT)
    if not blueprint:
        raise RuntimeError(f"{BLUEPRINT} is not in this project")
    person = spawn(blueprint, tag="person")
    calm(person)
    # Now and not in play: every property set on a blueprint's part builds all its parts anew, and those in hand are rubbish from then on
    for kind, k, v in ((unreal.SkeletalMeshComponent, "visibility_based_anim_tick_option", unreal.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES),    # a hidden body still has to lead the clothes
                       (unreal.LODSyncComponent, "forced_lod", 0)):
        for i in range(len(person.get_components_by_class(kind))):
            person.get_components_by_class(kind)[i].set_editor_property(k, v)


class Film:
    def __init__(s):
        s.began, s.files, s.clips = time.time(), [], {}
        s.reel = s.roll()    # every `yield` in it lets the engine go on by one frame
        s.hook = unreal.register_slate_post_tick_callback(s.tick)

    def tick(s, _):
        try:
            next(s.reel)
        except StopIteration:
            unreal.log(f"HUMAN pictures of {WHO} done")
            s.end()
        except Exception:
            unreal.log_error(traceback.format_exc())
            s.end()

    def say(s, what):
        unreal.log(f"HUMAN {time.time() - s.began:.0f} s: {what}")

    def one(s, tag):
        return unreal.GameplayStatics.get_all_actors_with_tag(s.world, tag)[0]

    def roll(s):
        scene()    # in here, so that the editor closes if it fails
        yield from s.play()
        yield from s.ready()
        if "stills" in ONLY:
            yield from s.stills()
        for name in CLIPS:
            if name in ONLY:
                yield from s.clip(name, *CLIPS[name])
        while not all(os.path.exists(f) for f in s.files):    # they are written on the side
            yield
        with open(FROM + "/film.json", "w", encoding="utf-8") as f:
            json.dump(dict(who=WHO, fps=FPS, clips=s.clips), f, indent=1)

    def play(s):
        level = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
        for _ in range(5):
            yield
        level.editor_play_simulate()
        until = time.time() + 300
        while not level.is_in_play_in_editor():
            if time.time() > until:
                raise RuntimeError("play did not start")
            yield
        yield
        s.world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world()
        s.person, s.floor = s.one("person"), s.one("ground")
        s.eyes = []
        while unreal.GameplayStatics.get_all_actors_with_tag(s.world, f"eye{len(s.eyes)}"):
            s.eyes.append(s.one(f"eye{len(s.eyes)}"))
        s.paving = s.floor.static_mesh_component.create_dynamic_material_instance(0)
        s.parts()

    def parts(s):
        meshes = {c.get_name(): c for c in s.person.get_components_by_class(unreal.SkeletalMeshComponent)}
        s.body = meshes["Body"]
        grooms = s.person.get_components_by_class(unreal.GroomComponent)
        s.hair = [g for g in grooms if g.get_name() == "Hair"]
        s.layers = dict(body=[meshes["Body"], meshes["Face"], *(g for g in grooms if g not in s.hair)], hair=s.hair, clothes=[m for n, m in meshes.items() if n not in ("Body", "Face")])

    def aim(s, views):
        s.now = dict(zip(views, s.eyes))
        for view, eye in s.now.items():
            at, to, wide = views[view]
            at, to = unreal.Vector(*at), unreal.Vector(*to)
            eye.set_actor_location_and_rotation(at, unreal.MathLibrary.find_look_at_rotation(at, to), False, True)
            eye.capture_component2d.set_editor_property("fov_angle", wide)

    def look(s):
        for eye in s.now.values():
            eye.capture_component2d.capture_scene()

    def keep(s, path):
        """path has a {} for the view."""
        for view, eye in s.now.items():
            to = f"{FROM}/{path.format(view)}.png"
            os.makedirs(os.path.dirname(to), exist_ok=True)
            if os.path.exists(to):
                os.remove(to)
            unreal.ImageWriteBlueprintLibrary.export_to_disk(eye.capture_component2d.get_editor_property("texture_target"), to, unreal.ImageWriteOptions(format=unreal.DesiredImageFormat.PNG, compression_quality=0, overwrite_file=True, async_=True))
            s.files.append(to)

    def animate(s, anim):
        a = unreal.load_asset(ANIMS + anim)
        if not a:
            raise RuntimeError(f"no {ANIMS + anim} in this project")
        s.body.play_animation(a, True)    # override_animation_data would only take the first one it is given
        s.body.set_play_rate(0)    # it stands still but for what pose() says
        s.length = a.get_play_length()
        s.count = max(round(s.length * FPS), 1)
        s.way = [unreal.AnimPoseExtensions.get_bone_pose(unreal.AnimPoseExtensions.get_anim_pose_at_time(a, s.length * k / s.count, unreal.AnimPoseEvaluationOptions()), "root", unreal.AnimPoseSpaces.WORLD).translation.y for k in range(s.count + 1)]
        far = s.way[-1] - s.way[0]    # how far one turn of the animation walks: the paving must come out even
        s.paving.set_scalar_parameter_value("Every", far / max(round(far / 150), 1) if far > 1 else 150)

    def pose(s, k):
        """The k-th frame, below zero for those before the first: the person on the spot, the ground passing under them just as fast as the animation walks."""
        turns, k = divmod(k, s.count)
        s.body.set_position(s.length * k / s.count, False)
        s.floor.set_actor_location(unreal.Vector(0, -(turns * (s.way[-1] - s.way[0]) + s.way[k] - s.way[0]), 0), False, True)

    def ready(s):
        """Until the engine has nothing left to compile or load. What a first look asks for only shows in the next."""
        s.animate(IDLE)
        s.aim(STILLS)
        quiet, until = 0, time.time() + 900
        while quiet < 5:
            began = time.time()
            unreal.AutomationLibrary.finish_loading_before_screenshot()
            quiet = quiet + 1 if time.time() - began < .1 else 0
            if time.time() > until:
                raise RuntimeError("the engine is still loading after 15 minutes")
            s.pose(0)
            s.look()
            yield
        s.say("everything is loaded")

    def stills(s):
        s.animate(IDLE)
        s.aim(STILLS)
        for name, seen in [(None, LAYERS["all"]), *LAYERS.items()]:
            if name == "body":
                s.aim({"": STILLS["front"]})
            for layer, parts in s.layers.items():
                for p in parts:
                    p.set_visibility(layer in seen.split(), False)
            for k in range(-round(SETTLE * FPS) if name is None else -20, 1):
                s.pose(15 + k)
                yield
                s.look()
            s.keep("unreal_{}" if name is None else f"unreal_layer_{name}{{}}")
        s.say("stills taken")

    def clip(s, name, anim, views):
        for old in glob.glob(f"{glob.escape(FROM)}/frames/{name}_*.png"):
            os.remove(old)
        s.animate(anim)
        s.aim(views)
        feet = []
        before = -(-round(SETTLE * FPS) // s.count) * s.count    # whole turns, so that nothing jumps: a jump tangles the hair, and reset_simulation() can blow it up
        for k in range(-before, s.count):
            s.pose(k)
            if name == "turn":
                for a in (s.person, s.floor):    # as on a turntable
                    a.set_actor_rotation(unreal.Rotator(yaw=360 * k / s.count), True)
            yield    # the engine takes up the pose
            s.look()
            feet.append(s.body.get_socket_location("foot_l").y)
            if k >= 0:
                s.keep(f"frames/{name}_{{}}_{k:04d}")
        for a in (s.person, s.floor):
            a.set_actor_rotation(unreal.Rotator(), True)
        if name != "turn" and max(feet) - min(feet) < 20:
            raise RuntimeError(f"{name}: the feet do not move")
        s.clips[name] = dict(frames=s.count, views=[f"frames/{name}_{v}_%04d.png" for v in views])
        s.say(f"{name}: {s.count} frames, {s.way[-1] - s.way[0]:.0f} cm")

    def end(s):
        unreal.unregister_slate_post_tick_callback(s.hook)
        unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_request_end_play()
        unreal.EditorPythonScripting.set_keep_python_script_alive(False)    # and with that it closes


unreal.EditorPythonScripting.set_keep_python_script_alive(True)    # or the editor closes before it has drawn a frame
Film()

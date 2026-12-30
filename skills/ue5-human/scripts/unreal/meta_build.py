"""Makes a MetaHuman wearing the kit's clothes. Run by human.py; HUMAN_STAGE says which part. The first two need the
whole editor, hidden: in a commandlet Epic's assembly does nothing and its export of a mesh crashes, for want of a content browser to show it in.

body   in the workshop project: the preset, reshaped and coloured, rigged and painted by Epic's cloud, saved as MH_<who>. Writes bare.fbx, for Blender to dress.
dress  in the workshop: hair, clothes and accessories on it, assembled into BP_<who>. Writes <who>_unreal.json: what came out.
whole  in the user's project, after the files are copied: is everything there that BP_<who> needs? Changes nothing.

Everything lands in /Game/Humans: <who>/ holds the person, Shared/ what people have in common, Epic's parts and the kit's.
"""
import array
import ast
import json
import os
import struct
import subprocess
import sys
import time
import zlib

import unreal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "engine")]
STAGE, FROM, WHO = os.environ["HUMAN_STAGE"], os.environ["HUMAN_FROM"], os.environ["HUMAN_WHO"]
HUMANS, WORK = "/Game/Humans", "/Game/Work"
HOME, SHARED = f"{HUMANS}/{WHO}", f"{HUMANS}/Shared"
SELF, BLUEPRINT = f"{HOME}/MH_{WHO}", f"{HOME}/BP_{WHO}"
EPIC = "/MetaHumanCharacter"
SKELETON = EPIC + "/Female/Medium/NormalWeight/Body/metahuman_base_skel"    # the same for every MetaHuman; assembly puts its copy in Shared
FOLDERS = dict(Hair="Hair", Beard="Beards", Mustache="Mustaches", Eyebrows="Eyebrows", Eyelashes="Eyelashes")
# light has a quarter of the triangles and half the files' size. Epic's LOW is no use to us: no eyebrows, and 900 points for a face.
QUALITY = dict(high="HIGH", light="MEDIUM")
HARMLESS = "Face_ControlBoard_CtrlRig"    # assembly complains about this control rig after it has succeeded
lib, registry = unreal.EditorAssetLibrary, unreal.AssetRegistryHelpers.get_asset_registry()


def say(*words):
    unreal.log("HUMAN " + " ".join(map(str, words)))


def need(what, why):
    if not what:
        raise RuntimeError(why)
    return what


def optional(name):
    """A part of the kit that may not be there."""
    return __import__(name) if os.path.exists(os.path.join(HERE, name + ".py")) else None


class Editing:
    """The character opened for changes, and closed whatever happens."""
    def __init__(s, character):
        s.system, s.character = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem), character

    def __enter__(s):
        need(s.system.try_add_object_to_edit(s.character), f"Unreal did not open {SELF} for changes")
        return s.system

    def __exit__(s, *_):
        if s.system.is_object_added_for_editing(s.character):
            s.system.remove_object_to_edit(s.character)


# --- body ------------------------------------------------------------------------------------------------------------------------------

def shaped(character, whole):
    """A mesh of the character as it is now, on disk: the head, or the whole bare body."""
    how = unreal.MetaHumanGeometryExportParams()
    how.project_path, how.full_body_skeletal_mesh, how.head_skeletal_mesh, how.body_skeletal_mesh, how.overwrite_existing_assets = WORK, whole, not whole, False, True
    unreal.MetaHumanCharacterExportBlueprintLibrary.export_geometry(character, how)
    name = f"MH_{WHO}_" + ("FullBody" if whole else "Head")
    t = unreal.AssetExportTask()
    t.object = need(next((m for m in map(unreal.load_asset, lib.list_assets(WORK)) if isinstance(m, unreal.SkeletalMesh) and m.get_name() == name), None), f"Unreal gave no {name}")
    t.filename, t.automated, t.prompt, t.replace_identical = f"{FROM}/{'bare' if whole else 'head'}.fbx", True, False, True
    t.exporter, t.options = unreal.SkeletalMeshExporterFBX(), unreal.FbxExportOption()
    need(unreal.Exporter.run_asset_export_task(t), f"Unreal did not write {t.filename}")
    return t.filename


def in_blender(*args):
    """engine/meta_like.py: Unreal's own Python has no numpy."""
    around = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    script = os.path.join(os.path.dirname(HERE), "engine", "meta_like.py")
    r = subprocess.run([os.environ["HUMAN_BLENDER"], "-b", "--factory-startup", "--python-exit-code", "1", "-P", script, "--", *args], capture_output=True, text=True, encoding="utf-8", errors="replace", env=dict(around, PYTHONUTF8="1"), stdin=subprocess.DEVNULL)
    for line in r.stdout.splitlines():
        if line.startswith("LIKE"):
            say(line)
    stop = next((line for line in (r.stdout + r.stderr).splitlines() if line.startswith("STOP: ")), None)
    if stop:
        print(stop)    # human.py shows it
    need(not r.returncode and not stop, stop or "Blender could not read the pictures into a shape: " + (r.stdout + r.stderr)[-1500:])


def girths(system, character):
    """Its girths as the body pictures have them, in a few turns: Epic's measures are all bound to one another."""
    for turn in range(4):
        system.commit_body_state(character)
        in_blender("body", f"{FROM}/{WHO}_pictures.json", shaped(character, True), f"{FROM}/{WHO}_girths.json")
        with open(f"{FROM}/{WHO}_girths.json", encoding="utf-8") as f:
            wider = json.load(f)
        if turn == 3 or all(abs(k - 1) < .01 for k in wider.values()):
            break
        marks = list(system.get_body_constraints(character))
        for c in marks:
            name = str(c.name)
            if name in wider:
                c.is_active, c.target_measurement = True, min(max(c.target_measurement * wider[name], c.min_measurement), c.max_measurement)
            elif name in ("Fat", "Muscularity"):
                c.is_active = False    # they would pull the other way
        system.set_body_constraints(character, marks)


def outlined(system, character):
    """What the measures cannot reach is done to the points themselves, and Epic's tool moves the bones along."""
    ask = next((getattr(system, n) for n in ("get_mesh_for_body_conforming_from_template", "get_mesh_for_body_conforming") if hasattr(system, n)), None)
    if not ask or not hasattr(system, "set_body_mesh"):
        return say("this Unreal is too old to move the points of a body: it stays as its measures have it")
    bare, points, to = shaped(character, True), f"{FROM}/{WHO}_points.bin", f"{FROM}/{WHO}_outline.bin"
    how = unreal.MetaHumanGeometryExportParams()
    how.project_path, how.full_body_skeletal_mesh, how.head_skeletal_mesh, how.body_skeletal_mesh, how.overwrite_existing_assets = WORK, False, True, True, True
    unreal.MetaHumanCharacterExportBlueprintLibrary.export_geometry(character, how)
    came = ask(character, *(need(lib.load_asset(f"{WORK}/MH_{WHO}_{part}"), f"Unreal gave no {part}") for part in ("Body", "Head")), False)
    came = came[-1] if isinstance(came, tuple) else came
    need(len(came), "Epic's tool gave no points of the body")
    with open(points, "wb") as f:
        array.array("f", [x for v in came for x in (v.x, v.y, v.z)]).tofile(f)
    if os.path.exists(to):
        os.remove(to)
    in_blender("outline", f"{FROM}/{WHO}_pictures.json", bare, points, to)
    if not os.path.exists(to):
        return
    a = array.array("f")
    with open(to, "rb") as f:
        a.frombytes(f.read())
    kind = type(came[0])
    need(system.set_body_mesh(character, [kind(*a[i:i + 3]) for i in range(0, len(a), 3)], True), "Epic's tool did not take the outline of the body")
    system.commit_body_state(character)


def face_of_pictures(system, character, skin):
    in_blender("face", os.environ["HUMAN_HEAD"], f"{FROM}/{WHO}_pictures.json", shaped(character, False), f"{FROM}/{WHO}_like.fbx", f"{FROM}/{WHO}_likeness.json")
    u, t = unreal.FbxImportUI(), unreal.AssetImportTask()
    u.import_as_skeletal, u.mesh_type_to_import, u.import_materials, u.import_textures = False, unreal.FBXImportType.FBXIT_STATIC_MESH, False, False
    for k in ("remove_degenerates", "auto_generate_collision", "generate_lightmap_u_vs", "build_nanite"):
        u.static_mesh_import_data.set_editor_property(k, False)
    t.filename, t.destination_path, t.destination_name, t.automated, t.replace_existing, t.save, t.options = f"{FROM}/{WHO}_like.fbx", WORK, f"like_{WHO}", True, True, False, u
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([t])
    like = need(lib.load_asset(f"{WORK}/like_{WHO}"), "Unreal did not take the shape made from the pictures")
    how = unreal.ImportFromTemplateParams()
    for k, v in dict(match_vertices_by_u_vs=True, use_eye_meshes=False, use_teeth_mesh=False).items():
        how.set_editor_property(k, v)
    how.set_editor_property("alignment_options", type(how.get_editor_property("alignment_options")).NONE)    # else it moves the head a centimetre or two on its neck. The type has another name in every Unreal
    came = system.import_from_template(character, like, None, None, None, how)
    need("SUCCESS" in str(came).upper(), f"Epic's tool did not take the shape made from the pictures: {came}")
    system.commit_face_state(character)
    if not {"tone", "red"} & set(skin):    # what the file says of it counts more
        with open(f"{FROM}/{WHO}_likeness.json", encoding="utf-8") as f:
            seen = json.load(f)["skin"]
        all_ = character.skin_settings
        s = all_.skin
        s.u, s.v = seen["tone"], seen["red"]
        all_.skin = s
        system.commit_skin_settings(character, all_)


def like_pictures(system, character, said):
    """What the pictures say of the body, then of the face, and last the millimetres the file asks for on top."""
    if "body" in said["pictures"]:
        girths(system, character)
        outlined(system, character)
    if "front" in said["pictures"]:
        face_of_pictures(system, character, said["person"]["skin"])
        more = {k: v for k, v in said["person"]["face"].items() if k != "mix"}
        if more:
            need(optional("meta_looks"), "no meta_looks.py").reshape(system, character, more)


def body(said):
    person = said["person"]
    if lib.does_asset_exist(SELF):
        lib.delete_asset(SELF)
    character = need(lib.duplicate_asset(f"{EPIC}/Optional/Presets/{person['preset']}", SELF), f"there is no MetaHuman preset {person['preset']}")
    character.internal_collection.default_instance.set_single_slot_selection("Outfits", unreal.MetaHumanPaletteItemKey())
    looks = optional("meta_looks")
    with Editing(character) as system:
        if looks:
            looks.look(system, character, dict(person, face={k: v for k, v in person["face"].items() if k == "mix"}) if "front" in said["pictures"] else person)
        else:
            say("no meta_looks.py: the face and body stay the preset's")
        like_pictures(system, character, said)
        say("rigging and painting in Epic's cloud")
        rig, paint = unreal.MetaHumanCharacterAutoRiggingRequestParams(), unreal.MetaHumanCharacterTextureRequestParams()
        rig.blocking, rig.report_progress, rig.rig_type = True, False, unreal.MetaHumanRigType.JOINTS_AND_BLEND_SHAPES
        paint.blocking, paint.report_progress = True, False
        for wait in (20, 40, 60, 0):    # it takes one rig at a time from an account, and says "Busy" to a second
            system.request_auto_rigging(character, rig)
            system.request_texture_sources(character, paint)
            if system.can_build_meta_human(character) or not wait:
                break
            say(f"the cloud did not finish; trying again in {wait} s")
            time.sleep(wait)
        need(system.can_build_meta_human(character), "Epic's cloud did not finish the rig or the textures in four tries: are you signed in, and online, or is another MetaHuman being rigged? The log says more")
        shaped(character, True)
    need(lib.save_loaded_asset(character, False), f"could not save {SELF}")


# --- dress -----------------------------------------------------------------------------------------------------------------------------

import swing    # down here: what stands above this part is stamped with the body, which takes Epic's cloud to make anew

# What is left of the clothes' triangles at each level. More than of the body's: cloth too coarse cuts its corners through the skin.
SHARES = dict(high=(1., .6, .4, .25), light=(.4, .25, .15, .1))


def makers():
    """What import_person.py knows of textures and cloth, without its last lines, which bring in a person of the other kind."""
    path = os.path.join(HERE, "import_person.py")
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    tree.body = [x for x in tree.body if isinstance(x, (ast.Import, ast.ImportFrom, ast.Assign, ast.FunctionDef, ast.ClassDef))]
    out = {"__name__": "import_person", "__file__": path}
    exec(compile(tree, path, "exec"), out)
    return out


def plain(name, colour):
    """A small picture of one colour. The shared materials start from these, so that they lean on nobody's own pictures."""
    row = b"\0" + bytes(colour) * 4
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    with open(f"{FROM}/{name}.png", "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", 4, 4, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(row * 4)) + chunk(b"IEND", b""))
    return name


class Tailor:
    """Brings what Blender made into the project, with its materials."""
    def __init__(s, said):
        s.k, s.said = makers(), said["body_is"]
        s.plain = {}

    def start(s, kind):
        if kind not in s.plain:
            s.plain[kind] = s.k["texture"](plain("plain_" + kind, dict(colour=(128,) * 3, normal=(128, 128, 255), masks=(255, 160, 0))[kind]), SHARED)
        return s.plain[kind]

    def pictures(s, name):
        """The maps there are for one slot: {Colour, Normal, Masks}."""
        return {k.capitalize(): s.k["texture"](f"{name}_{k}") for k in ("colour", "normal", "masks") if os.path.exists(f"{FROM}/{name}_{k}.png")}

    def clothes(s):
        with open(f"{FROM}/{WHO}_body.json") as f:
            sheets = json.load(f)
        weaves = {x["weave"]: s.k["texture"](f"weave_{x['weave']}_normal", SHARED) for x in sheets.values()}
        pictures, colours = s.pictures(f"{WHO}_clothes"), {}
        for part, x in sheets.items():
            kind, (across, up) = x["weave"], x["metres"]
            colours[part.capitalize()] = (*s.said[part + "_colour"], 1)
            colours[part.capitalize() + "Weave"] = (across / s.k["WIDE"][kind], up / s.k["WIDE"][kind], s.k["DEEP"][kind], 0)
            pictures[part.capitalize() + "Threads"] = weaves[kind]
        cloth = s.k["dressed_in"](s.said, colours, s.start("colour"), s.start("normal"), s.start("masks"), s.start("normal"))
        return s.k["worn"]("clothes", cloth, pictures, colours)

    def other(s, slot, name):
        """Shoes, and whatever else is one thing with one picture."""
        pictures = s.pictures(name)
        return s.k["worn"](slot, s.k["shod"](pictures, lambda k: s.start(k.lower())), pictures, {})

    def mesh(s, name, wear):
        """One layer on MetaHuman's skeleton. wear: the material for a slot's name."""
        u = unreal.FbxImportUI()
        u.import_as_skeletal, u.mesh_type_to_import, u.skeleton = True, unreal.FBXImportType.FBXIT_SKELETAL_MESH, need(unreal.load_asset(SKELETON), "this Unreal's MetaHuman plugin has no " + SKELETON)
        u.import_materials = u.import_textures = u.import_animations = u.create_physics_asset = False
        how = u.skeletal_mesh_import_data
        how.set_editor_property("vertex_color_import_option", unreal.VertexColorImportOption.REPLACE)
        how.set_editor_property("normal_import_method", unreal.FBXNormalImportMethod.FBXNIM_IMPORT_NORMALS)
        how.set_editor_property("update_skeleton_reference_pose", False)
        how.set_editor_property("use_t0_as_ref_pose", False)
        m = s.k["brought"](f"{FROM}/{name}.fbx", HOME, u)
        slots = list(m.materials)
        for x in slots:
            x.set_editor_property("material_interface", wear(str(x.material_slot_name)))
        m.set_editor_property("materials", slots)
        need(unreal.get_editor_subsystem(unreal.SkeletalMeshEditorSubsystem).regenerate_lod(m, 4, True, False), f"Unreal made no lower levels of {name}")
        return s.k["keep"](m)

    def hidden(s, name):
        """engine/metahuman.py draws it. Only for assembly: the finished person does not carry it."""
        a = s.k["brought"](f"{FROM}/{name}.png", HOME)
        a.set_editor_property("srgb", False)
        a.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_GRAYSCALE)
        return s.k["keep"](a)

    def outfit(s):
        return s.mesh(f"{WHO}_outfit", lambda slot: s.clothes() if slot == "clothes" else s.other(slot, f"{WHO}_{slot}"))


def item(mesh, covers=None):
    """The wardrobe item that lets a MetaHuman wear a mesh of ours. covers: a picture on the body's own sheet, black where assembly may cut the skin away under it."""
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    w = need(tools.create_asset("WI_" + mesh.get_name(), HOME, unreal.MetaHumanWardrobeItem, unreal.MetaHumanWardrobeItemFactory()), f"no wardrobe item for {mesh.get_name()}")
    w.set_pipeline_from_class(unreal.MetaHumanDefaultSkeletalMeshPipeline)
    what = w.get_editor_property("principal_asset")
    what.import_text(f'(Asset="{mesh.get_path_name()}")')
    w.set_editor_property("principal_asset", what)
    if covers:
        how = w.get_pipeline().get_editor_property("editor_pipeline")
        hide = how.get_editor_property("body_hidden_face_map_texture")
        hide.set_editor_property("texture", covers)
        how.set_editor_property("body_hidden_face_map_texture", hide)
    return w


def choose(character, slot, chosen):
    """Fills a slot with a wardrobe item, beside what is in it if the slot takes several; None empties it."""
    collection = character.internal_collection
    if chosen is None:
        return collection.default_instance.set_single_slot_selection(slot, unreal.MetaHumanPaletteItemKey())
    key = collection.try_add_item_from_wardrobe_item(slot, chosen)
    if slot == "SkeletalMesh":
        need(collection.default_instance.try_add_slot_selection(unreal.MetaHumanPipelineSlotSelection(slot_name=slot, selected_item=key)), f"the MetaHuman does not take {chosen.get_name()}")
    else:
        collection.default_instance.set_single_slot_selection(slot, key)


# With the arm's other helpers the body stops using these too, but Epic's list of what it gives up does not name them.
UNNAMED = [f"{b}_{side}" for b in ("clavicle_out", "clavicle_pec", "clavicle_scap", "upperarm_bck", "upperarm_fwd", "upperarm_in", "upperarm_out") for side in "lr"]


def given_up(body, level):
    """The bones that nothing moves any more at a level of the body."""
    said = str(unreal.get_editor_subsystem(unreal.SkeletalMeshEditorSubsystem).get_lod_properties(body, level)["BonesToRemove"])
    names = set(said.split('"')[1::2])
    return names | (set(UNNAMED) if "upperarm_bicep_l" in names else set())


def pairs():
    """Which level of a component is drawn at each level of the body: {component: [level, ...]}. Epic's light people begin with level 1 of what they wear."""
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    actor = need(actors.spawn_actor_from_object(unreal.load_asset(BLUEPRINT), unreal.Vector()), f"{BLUEPRINT} cannot be put in a level")
    out = {str(k): list(v.get_editor_property("mapping")) for c in actor.get_components_by_class(unreal.LODSyncComponent) for k, v in c.get_editor_property("custom_lod_mapping").items()}
    actors.destroy_actor(actor)
    return out


def along(layers):
    """From afar the body gives up its small helper bones, and nothing moves them any more: cloth that still hangs on one stays behind and tears.
    So each level of what is worn gives up the bones that the body gives up where that level is drawn, and no others, or it would not follow the body up close."""
    edit, shares = unreal.get_editor_subsystem(unreal.SkeletalMeshEditorSubsystem), SHARES[os.environ["HUMAN_QUALITY"]]
    table, (meshes, _) = pairs(), parts()
    for component, mesh in meshes.items():
        if mesh not in layers:
            continue
        many = edit.get_lod_count(meshes["Body"])
        drawn = (table.get(component) or list(range(many)))[:many]
        mesh.set_editor_property("min_lod", unreal.PerPlatformInt(drawn[0]))    # what is never drawn need not be shipped
        if not hasattr(edit, "set_lod_properties"):
            say("this Unreal is older than 5.9, which cannot be told which bones to leave out: look at the clothes from afar")
            continue
        need(edit.regenerate_lod(mesh, drawn[-1] + 1, True, False), f"Unreal made no lower levels of {mesh.get_name()}")
        for i, level in enumerate(drawn):
            if level:    # the first is as it came
                bones = "(" + ",".join(f'(BoneName="{b}")' for b in sorted(given_up(meshes["Body"], i))) + ")"
                share = shares[min(i, len(shares) - 1)]    # 8 bones a point, as the body has: Unreal's usual 4 would leave some of its small pulls out
                edit.set_lod_properties(mesh, level, {"BonesToRemove": bones, "ReductionSettings": f"(NumOfTrianglesPercentage={share},MaxBonesPerVertex=8,bLockColorBounaries=True)"})    # Unreal's own spelling: points that body.py marked by colour stay, or knees come through
        need(edit.regenerate_lod(mesh, drawn[-1] + 1, True, False), f"Unreal made no lower levels of {mesh.get_name()}")
        left = [level for i, level in enumerate(drawn) if level and given_up(meshes["Body"], i) != set(str(edit.get_lod_properties(mesh, level)["BonesToRemove"]).split('"')[1::2])]
        need(not left, f"the levels {left} of {mesh.get_name()} do not go with the body's bones")
        say(mesh.get_name(), "points at each level", [edit.get_num_verts(mesh, i) for i in range(edit.get_lod_count(mesh))], "of which are drawn", drawn, "beside the body's", [edit.get_num_verts(meshes["Body"], i) for i in range(many)])


def combed():
    """Two faults of Epic's hair from afar.
    The solid cap it changes to does not move with the head: it hangs in the air while they walk. So the last level of cards is drawn from there on.
    And cards are lit as if they were paler and redder than the strands they stand for: with these numbers they look alike."""
    blueprint, edit = unreal.load_asset(BLUEPRINT), unreal.MaterialEditingLibrary
    _, grooms = parts()
    kinds, system, tell = unreal.GroomGeometryType, unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem), unreal.SubobjectDataBlueprintFunctionLibrary
    for handle in system.k2_gather_subobject_data_for_blueprint(blueprint):    # the blueprint's own part: a change to a person in a level is lost when its parts are built anew
        sync = tell.get_object(tell.get_data(handle))
        if not isinstance(sync, unreal.LODSyncComponent):
            continue
        table = sync.get_editor_property("custom_lod_mapping")
        for slot, groom in grooms.items():
            if slot not in table:
                continue
            drawn = list(table[slot].get_editor_property("mapping"))
            groups = [g.get_editor_property("lo_ds") for g in groom.get_editor_property("hair_groups_lod")]
            seen = lambda level, kind: any(g[level].get_editor_property("visible") and g[level].get_editor_property("geometry_type") == kind for g in groups if level < len(g))
            cards = [level for level in drawn if seen(level, kinds.CARDS)]
            better = [cards[-1] if cards and seen(level, kinds.MESHES) else level for level in drawn]
            if better != drawn:
                pairing = unreal.LODMappingData()
                pairing.set_editor_property("mapping", better)
                table[slot] = pairing
                say(slot, "levels", drawn, "are now", better)
        sync.set_editor_property("custom_lod_mapping", table)
    unreal.BlueprintEditorLibrary.compile_blueprint(blueprint)
    for path in lib.list_assets(HOME + "/Grooms"):
        if path.endswith(("_Hair_Cards", "_Hair_Helmet")):
            m = unreal.load_asset(path)
            melanin, redness = (edit.get_material_instance_scalar_parameter_value(m, n) for n in ("hairMelanin", "hairRedness"))
            edit.set_material_instance_scalar_parameter_value(m, "hairMelanin", melanin + (1 - melanin) * .18)
            edit.set_material_instance_scalar_parameter_value(m, "hairRedness", redness * .67)
            edit.update_material_instance(m)


def settle(groom, swings):
    """How this hair moves: with the skin of the head, and by itself only if it swings."""
    groom.set_editor_property("enable_global_interpolation", False)    # it asks for points on the face that are not there, and leaves the hair hanging
    swing.groom(groom, swings, off=-4.)    # the shapes let_swing() makes are that much too stout


def settled(character, swings):
    """Settles all hair they wear, what the preset chose too, before assembly binds a copy of it to this face: a finished one comes loose when it is changed.
    Epic's own files are changed in memory only."""
    for chosen in character.internal_collection.default_instance.get_slot_selections():
        if str(chosen.slot_name) in (*FOLDERS, "Peachfuzz"):
            named = chosen.selected_item.export_text().split(EPIC + "/")
            wardrobe = len(named) > 1 and unreal.load_asset(EPIC + "/" + named[1].split(".")[0])
            settle(need(wardrobe, f"no wardrobe item for the {chosen.slot_name}: {chosen.selected_item.export_text()}").get_editor_property("principal_asset").load_synchronous().get_editor_property("groom"), swings and str(chosen.slot_name) == "Hair")


def moving(swings):
    """The finished person's hair that does not move as it should, or hangs on points that are not there."""
    meant = parts()[1].get("Hair") if swings else None
    out = []
    for path in lib.list_assets(HOME + "/Grooms"):
        g = unreal.load_asset(path)
        if isinstance(g, unreal.GroomAsset):
            simulated = any(x.get_editor_property("solver_settings").get_editor_property("enable_simulation") for x in g.get_editor_property("hair_groups_physics"))
            forced = any(l.get_editor_property("simulation") == unreal.GroomOverrideType.ENABLE for x in g.get_editor_property("hair_groups_lod") for l in x.get_editor_property("lo_ds"))
            say(g.get_name(), "physics", simulated or forced, "face points", g.get_editor_property("enable_global_interpolation"))
            if (simulated or forced) != (g == meant) or g.get_editor_property("enable_global_interpolation"):
                out.append(g.get_name())
    return out


def let_swing():
    """On the blueprint's own part: a groom says how it swings, and this in relation to what, and what it may not go through.
    Shapes made from their body, which ends at the neck: in Epic's own the head is larger than the skull, and hair stood up on the crown like a brush."""
    blueprint = unreal.load_asset(BLUEPRINT)
    body = need(parts()[0].get("Body"), "the blueprint has no body")
    path = f"{HOME}/PHYS_{WHO}_hair"
    if lib.does_asset_exist(path):
        lib.delete_asset(path)
    made = need(unreal.get_editor_subsystem(unreal.SkeletalMeshEditorSubsystem).create_physics_asset(body, False, 0), "Unreal made no shapes for the hair to fall on")
    need(lib.rename_loaded_asset(made, path), f"could not name {path}")
    shapes = unreal.load_asset(path)
    system, tell = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem), unreal.SubobjectDataBlueprintFunctionLibrary
    done = 0
    for handle in system.k2_gather_subobject_data_for_blueprint(blueprint):
        part = tell.get_object(tell.get_data(handle))
        if isinstance(part, unreal.GroomComponent) and part.get_name().startswith("Hair"):
            part.set_editor_property("simulation_settings", swing.settings(part.get_editor_property("simulation_settings")))
            part.set_editor_property("physics_asset", shapes)
            done += 1
    need(done, "the blueprint has no part for the hair")
    unreal.BlueprintEditorLibrary.compile_blueprint(blueprint)


def dress(said):
    character = need(unreal.load_asset(SELF), f"there is no {SELF}: the stage before this one made none")
    swings = bool(said.get("swings")) and os.environ["HUMAN_QUALITY"] == "high"
    for slot, style in said["grooms"].items():
        wardrobe = style and need(unreal.load_asset(f"{EPIC}/Optional/Grooms/Bindings/{FOLDERS[slot]}/WI_{style}"), f"there is no groom {style}")
        choose(character, slot, wardrobe)
    settled(character, swings)
    tailor, person = Tailor(said), said["person"]
    layers = [tailor.outfit()] if os.path.exists(f"{FROM}/{WHO}_outfit.fbx") else []
    if person["accessories"]:
        layers += need(optional("meta_accessories"), "this kit has no meta_accessories.py").bring(WHO, person, FROM).values()
    for mesh in layers:
        under = f"{WHO}_hidden" if os.environ["HUMAN_QUALITY"] == "light" else f"{WHO}_feet"    # in a crowd nobody is undressed; high keeps the whole body, but for feet that stand in the sole of a boot
        under = under if mesh.get_name() == f"{WHO}_outfit" and os.path.exists(f"{FROM}/{under}.png") else None
        choose(character, "SkeletalMesh", item(mesh, covers=under and tailor.hidden(under)))
    how = unreal.MetaHumanCharacterEditorBuildParameters()
    how.pipeline_type, how.pipeline_quality = unreal.MetaHumanDefaultPipelineType.OPTIMIZED, getattr(unreal.MetaHumanQualityLevel, QUALITY[os.environ["HUMAN_QUALITY"]])
    how.absolute_build_path, how.name_override, how.common_folder_path, how.enable_wardrobe_item_validation = HUMANS, WHO, SHARED, False
    looks = optional("meta_looks")
    with Editing(character) as system:
        if looks:
            looks.dye(system, character, person)
        try:
            system.build_meta_human(character=character, params=how)
        except RuntimeError as e:
            if HARMLESS not in str(e):
                raise
    need(lib.does_asset_exist(BLUEPRINT), "assembly made no " + BLUEPRINT)
    loose = moving(swings)
    need(not loose, "assembly did not take over how the hair moves: " + ", ".join(loose))
    along(layers)
    combed()
    if swings:
        let_swing()
    for a in [*lib.list_assets(HOME), *lib.list_assets(SHARED)]:
        if a.split(".")[0] != SELF:    # it stays as the stage before left it: undressed
            need(lib.save_asset(a, False), "could not save " + a)
    with open(f"{FROM}/{WHO}_unreal.json", "w", encoding="utf-8") as f:
        json.dump(found([m.get_name() for m in layers]), f, indent=1)


# --- what came out -----------------------------------------------------------------------------------------------------------------------

def leans_on(start):
    """Every package the blueprint needs, however far away: those of the project, and the rest."""
    how = unreal.AssetRegistryDependencyOptions(include_soft_package_references=True, include_hard_package_references=True, include_searchable_names=False, include_soft_management_references=False, include_hard_management_references=False)
    seen, left = {start}, [start]
    while left:
        for d in map(str, registry.get_dependencies(left.pop(), how) or []):
            if d not in seen:
                seen.add(d)
                if d.startswith("/Game/"):
                    left.append(d)
    return sorted(d for d in seen if d.startswith("/Game/")), sorted(d for d in seen if not d.startswith("/Game/"))


def parts():
    """The blueprint's layers, off a copy that stands in the open level for a moment: {component: asset}."""
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    actor = need(actors.spawn_actor_from_object(need(unreal.load_asset(BLUEPRINT), "no " + BLUEPRINT), unreal.Vector()), f"{BLUEPRINT} cannot be put in a level")
    meshes = {c.get_name(): c.get_skeletal_mesh_asset() for c in actor.get_components_by_class(unreal.SkeletalMeshComponent)}
    grooms = {c.get_name(): c.get_editor_property("groom_asset") for c in actor.get_components_by_class(unreal.GroomComponent)}
    actors.destroy_actor(actor)
    return {k: v for k, v in meshes.items() if v}, {k: v for k, v in grooms.items() if v}


def triangles(mesh):
    """At the finest level that is ever drawn."""
    edit = unreal.get_editor_subsystem(unreal.SkeletalMeshEditorSubsystem)
    if not hasattr(edit, "list_lo_ds"):    # before 5.9 only the first level's number is told
        return int(lib.find_asset_data(mesh.get_path_name()).get_tag_value("Triangles") or 0)
    levels = [x.num_triangles for x in edit.list_lo_ds(mesh)]
    return levels[min(mesh.get_editor_property("min_lod").default, len(levels) - 1)]


def found(layers):
    registry.scan_paths_synchronous([HUMANS], True)
    meshes, grooms = parts()
    edit = unreal.get_editor_subsystem(unreal.SkeletalMeshEditorSubsystem)
    ours, others = leans_on(BLUEPRINT)
    return dict(layers=layers, meshes={k: dict(asset=m.get_name(), triangles=triangles(m), points=[edit.get_num_verts(m, i) for i in range(edit.get_lod_count(m))]) for k, m in meshes.items()},
                grooms={k: g.get_name() for k, g in grooms.items()}, files=ours, others=others)


def whole():
    ours, _ = leans_on(BLUEPRINT)
    lacking = [p for p in ours if not lib.does_asset_exist(p)]
    need(not lacking, f"{len(lacking)} files of {WHO} did not arrive, such as {lacking[:3]}")
    meshes, grooms = parts()
    need("Body" in meshes and "Face" in meshes, f"{BLUEPRINT} came without a body or a face")
    say(WHO, "is whole:", ", ".join([m.get_name() for m in meshes.values()] + [g.get_name() for g in grooms.values()]))


registry.scan_paths_synchronous([HUMANS] if STAGE == "whole" else [EPIC, "/Game"], True)    # Unreal's own search has not finished when a script starts
if STAGE == "whole":
    whole()
else:
    with open(f"{FROM}/{WHO}_said.json", encoding="utf-8") as f:
        dict(body=body, dress=dress)[STAGE](json.load(f))
say(WHO, STAGE, "done")

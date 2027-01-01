"""Brings a MetaHuman's glasses, hat and bag into Unreal, each as a skeletal mesh of its own on the MetaHuman's skeleton, with its materials.

`bring(who, person, folder)` gives {accessory: skeletal mesh}, to be wrapped as wardrobe items in the slot SkeletalMesh. It reads what engine/accessories.py wrote into the folder.
The meshes, maps and material instances go to /Game/Humans/<who>, the two parent materials to /Game/Humans/Shared.
MI_<who>_<accessory>_main has the colour Tint to dye; _other is the glass of a pair of glasses, or the metal of a bag.
"""
import json
import os

import unreal

SHARED = "/Game/Humans/Shared"
SKELETON = "/MetaHumanCharacter/Female/Medium/NormalWeight/Body/metahuman_base_skel"    # men have it too
VERSION = "1"    # of the parent materials: raise it when their graphs change
WHITE, FLAT = "/Engine/EngineResources/WhiteSquareTexture", "/Engine/EngineMaterials/DefaultNormal"
# kind: (metallic, roughness, specular, how much loose fibres catch the light at the edges). tinted: sunglasses, which nobody looks into. They are solid, or a MetaHuman's eyes,
# which have a see-through layer of their own, are drawn over them.
KINDS = dict(tinted=(0., .05, .7, 0.), metal=(1., .28, .5, 0.), plastic=(0., .22, .5, 0.), leather=(0., .48, .4, 0.), cloth=(0., .88, .2, .4), wool=(0., .95, .15, .9), felt=(0., .92, .15, .6), lace=(0., .85, .2, .2), satin=(0., .55, .25, 0.))
tools, lib, mel = unreal.AssetToolsHelpers.get_asset_tools(), unreal.EditorAssetLibrary, unreal.MaterialEditingLibrary


def need(what, why):
    if not what:
        raise RuntimeError(why)
    return what


def keep(asset):
    need(lib.save_loaded_asset(asset, False), f"could not save {asset.get_path_name()}: is the project open in the editor?")
    return asset


def brought(file, home, options=None):
    name = os.path.splitext(os.path.basename(file))[0]
    t = unreal.AssetImportTask()
    t.filename, t.destination_path, t.destination_name, t.automated, t.replace_existing, t.save = file, home, name, True, True, False
    if options:
        t.options = options
    tools.import_asset_tasks([t])
    return need(lib.load_asset(f"{home}/{name}"), f"Unreal did not import {file}")


def picture(file, home):
    a = brought(file, home)
    if file.endswith("_normal.png"):
        a.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_NORMALMAP)
        a.set_editor_property("srgb", False)
        a.set_editor_property("flip_green_channel", True)    # Blender's green points the other way
    return keep(a)


# --- materials ---------------------------------------------------------------------------------------------------------------------------

def parent(name, build):
    path = f"{SHARED}/{name}_v{VERSION}"
    if lib.does_asset_exist(path):
        return lib.load_asset(path)
    m = need(tools.create_asset(f"{name}_v{VERSION}", SHARED, unreal.Material, unreal.MaterialFactoryNew()), f"could not make {path}")
    m.set_editor_property("used_with_skeletal_mesh", True)
    build(m)
    mel.layout_material_expressions(m)
    mel.recompile_material(m)
    return keep(m)


def node(m, kind, **props):
    x = mel.create_material_expression(m, getattr(unreal, "MaterialExpression" + kind))
    for k, v in props.items():
        x.set_editor_property(k, v)
    return x


def link(a, out, b, to):
    need(mel.connect_material_expressions(a, out, b, to), f"no link to {to}")


def ends(x, out, to):
    need(mel.connect_material_property(x, out, getattr(unreal.MaterialProperty, "MP_" + to)), f"no link to {to}")


def code(m, text, size, **ins):
    sizes = unreal.CustomMaterialOutputType
    x = node(m, "Custom", output_type=sizes.CMOT_FLOAT1 if size == 1 else sizes.CMOT_FLOAT3, code=text)
    names = []
    for n in ins:
        i = unreal.CustomInput()
        i.set_editor_property("input_name", n)
        names.append(i)
    x.set_editor_property("inputs", names)
    for n, (a, out) in ins.items():
        link(a, out, x, n)
    return x


def solid(m):
    """Metal, plastic, leather, cloth, wool and felt: one graph, told apart by its numbers."""
    m.set_editor_property("two_sided", True)
    types = unreal.MaterialSamplerType
    colour = node(m, "TextureSampleParameter2D", parameter_name="Colour", texture=unreal.load_asset(WHITE), sampler_type=types.SAMPLERTYPE_COLOR)
    normal = node(m, "TextureSampleParameter2D", parameter_name="Normal", texture=unreal.load_asset(FLAT), sampler_type=types.SAMPLERTYPE_NORMAL)
    tint = node(m, "VectorParameter", parameter_name="Tint", default_value=unreal.LinearColor(1, 1, 1, 1))
    edge = node(m, "Fresnel", exponent=3., base_reflect_fraction=0.)
    number = lambda n, v: node(m, "ScalarParameter", parameter_name=n, default_value=v)
    ends(code(m, "return C*T*(1+F*A);", 3, C=(colour, "RGB"), T=(tint, ""), F=(edge, ""), A=(number("Fuzz", 0.), "")), "", "BASE_COLOR")
    ends(normal, "RGB", "NORMAL")
    for n, v, to in (("Metallic", 0., "METALLIC"), ("Roughness", .5, "ROUGHNESS"), ("Specular", .5, "SPECULAR")):
        ends(number(n, v), "", to)
    return colour


def lace(m):
    """The same with holes, where the picture's fourth channel has none of the thread."""
    m.set_editor_property("blend_mode", unreal.BlendMode.BLEND_MASKED)
    ends(solid(m), "A", "OPACITY_MASK")


def glass(m):
    """Seen through, with a slight reflection that grows to the edge. Tint is its colour, Dark how much of what lies behind it takes away."""
    m.set_editor_property("blend_mode", unreal.BlendMode.BLEND_TRANSLUCENT)
    m.set_editor_property("translucency_lighting_mode", unreal.TranslucencyLightingMode.TLM_SURFACE_PER_PIXEL_LIGHTING)
    tint = node(m, "VectorParameter", parameter_name="Tint", default_value=unreal.LinearColor(1, 1, 1, 1))
    edge = node(m, "Fresnel", exponent=4., base_reflect_fraction=.04)
    dark = node(m, "ScalarParameter", parameter_name="Dark", default_value=.03)
    ends(code(m, "return T*.04;", 3, T=(tint, "")), "", "BASE_COLOR")
    ends(code(m, "return saturate(D+F*.35);", 1, D=(dark, ""), F=(edge, "")), "", "OPACITY")
    ends(node(m, "Constant", r=.04), "", "ROUGHNESS")
    ends(node(m, "Constant", r=.6), "", "SPECULAR")


def material(name, home, slot, folder):
    path = f"{home}/{name}"
    clear = slot["kind"] == "glass"
    i = lib.load_asset(path) if lib.does_asset_exist(path) else tools.create_asset(name, home, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    mel.set_material_instance_parent(i, parent("M_Glass", glass) if clear else parent("M_AccessoryLace", lace) if slot["kind"] == "lace" else parent("M_Accessory", solid))
    mel.set_material_instance_vector_parameter_value(i, "Tint", unreal.LinearColor(*slot["colour"][:3], 1))
    numbers = dict(Dark=slot["colour"][3]) if clear else dict(zip(("Metallic", "Roughness", "Specular", "Fuzz"), KINDS[slot["kind"]]))
    for k, v in numbers.items():
        mel.set_material_instance_scalar_parameter_value(i, k, v)
    for k, file in slot["maps"].items():
        mel.set_material_instance_texture_parameter_value(i, k.capitalize(), picture(f"{folder}/{file}.png", home))
    mel.update_material_instance(i)
    return keep(i)


# --- meshes ------------------------------------------------------------------------------------------------------------------------------

def bring(who, person, folder, skeleton=None):
    names = person.get("accessories") or ()
    if not names:
        return {}
    home, folder = f"/Game/Humans/{who}", folder.replace("\\", "/")
    with open(f"{folder}/{who}_accessories.json", encoding="utf-8") as f:
        said = json.load(f)
    bones = skeleton or need(unreal.load_asset(SKELETON), f"no {SKELETON}: is the MetaHuman Character plugin on?")
    edit = unreal.get_editor_subsystem(unreal.SkeletalMeshEditorSubsystem)
    out = {}
    for n in names:
        need(n in said, f"{who}_accessories.json has no {n}: run accessories.py again")
        wears = {s: material(f"MI_{who}_{n}_{s}", home, slot, folder) for s, slot in said[n]["slots"].items()}
        u = unreal.FbxImportUI()
        u.import_as_skeletal, u.mesh_type_to_import, u.skeleton = True, unreal.FBXImportType.FBXIT_SKELETAL_MESH, bones
        u.import_materials = u.import_textures = u.import_animations = u.create_physics_asset = False
        how = u.skeletal_mesh_import_data
        how.set_editor_property("normal_import_method", unreal.FBXNormalImportMethod.FBXNIM_IMPORT_NORMALS)
        how.set_editor_property("update_skeleton_reference_pose", False)
        how.set_editor_property("use_t0_as_ref_pose", False)
        m = brought(f"{folder}/{who}_{n}.fbx", home, u)
        slots = list(m.materials)
        need(sorted(str(x.material_slot_name) for x in slots) == sorted(wears), f"{n} came in with the slots {[str(x.material_slot_name) for x in slots]}")
        for x in slots:
            x.set_editor_property("material_interface", wears[str(x.material_slot_name)])
        m.set_editor_property("materials", slots)
        need(edit.regenerate_lod(m, 3, True, False), f"Unreal made no lower levels of {n}")
        out[n] = keep(m)
        size = m.get_bounds().box_extent
        unreal.log(f"HUMAN {who} {n}: {size.x * 2:.0f} x {size.y * 2:.0f} x {size.z * 2:.0f} cm, points at each level {[edit.get_num_verts(m, i) for i in range(edit.get_lod_count(m))]}")
    return out

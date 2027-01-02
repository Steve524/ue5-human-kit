"""Lets a finished person move: the mannequin's own animations, carried over to their skeleton. Run by `human.py import` in the user's project, for somebody with a body of their own.

HUMAN_WHO. Takes what lies in Characters/Mannequins/Anims/Unarmed and writes /Game/Humans/<who>/Anims/<the same name>, and there RTG_<who>, Unreal's retargeter. What is there already stays as it is: somebody may have worked on it.
right-click any other animation of the mannequin, Retarget Animations, and choose it.
"""
import os

import unreal

WHO = os.environ["HUMAN_WHO"]
HOME, MANNEQUIN = f"/Game/Humans/{WHO}", "/Game/Characters/Mannequins"
lib, tools = unreal.EditorAssetLibrary, unreal.AssetToolsHelpers.get_asset_tools()


def need(what, why):
    if not what:
        raise RuntimeError(why)
    return what


def asset(name, kind, factory):
    path = f"{HOME}/Anims/{name}"
    return lib.load_asset(path) if lib.does_asset_exist(path) else need(tools.create_asset(name, HOME + "/Anims", kind, factory), f"could not make {path}")


def main():
    registry = unreal.AssetRegistryHelpers.get_asset_registry()
    registry.scan_paths_synchronous(["/Game/Characters", HOME], True)
    meshes = [f"{MANNEQUIN}/Meshes/SKM_{n}_Simple" for n in ("Quinn", "Manny")]
    theirs = need(next((lib.load_asset(p) for p in meshes if lib.does_asset_exist(p)), None), "this project has no mannequin: Quinn or Manny")
    ours = need(lib.load_asset(f"{HOME}/SK_{WHO}"), f"{WHO} is not in this project")
    there = lib.does_asset_exist(f"{HOME}/Anims/RTG_{WHO}")
    a, b = asset("IK_Mannequin", unreal.IKRigDefinition, unreal.IKRigDefinitionFactory()), asset(f"IK_{WHO}", unreal.IKRigDefinition, unreal.IKRigDefinitionFactory())
    how = asset(f"RTG_{WHO}", unreal.IKRetargeter, unreal.IKRetargetFactory())
    if not there:
        unreal.IKRetargetBatchOperation.auto_generate_retarget_assets(theirs, ours, a, b, how)
        for x in (a, b, how):
            lib.save_loaded_asset(x)
    moves = [d for d in registry.get_assets_by_path(f"{MANNEQUIN}/Anims/Unarmed", True) if str(d.asset_class_path.asset_name) == "AnimSequence"]
    new = [d for d in moves if not lib.does_asset_exist(f"{HOME}/Anims/{d.asset_name}")]
    if moves and not new:
        return unreal.log(f"HUMAN {WHO} moves as before: {len(moves)} animations")
    do = unreal.IKRetargetBatchOperationInputs()
    do.set_editor_properties(dict(assets_to_retarget=need(new, "the mannequin in this project has no animations"), source_mesh=theirs, target_mesh=ours, ik_retarget_asset=how, target_path=HOME + "/Anims",
                                  include_referenced_assets=False, overwrite_existing_files=False))
    made = [x.get_asset() for x in unreal.IKRetargetBatchOperation.run_batch_retarget(do)]
    for x in made:
        lib.save_loaded_asset(x)
    need(len(made) >= len(new), f"only {len(made)} of {len(new)} animations came over")
    unreal.log(f"HUMAN {WHO} moves: {len(made)} animations, {sorted(x.get_name() for x in made)[:30]}")


main()
unreal.log(f"HUMAN {WHO} ready")

"""Writes Unreal's own mannequin as an FBX, for body.py to stand people like. Run by `human.py init` in a scratch project."""
import os

import unreal

t = unreal.AssetExportTask()
t.object = unreal.load_asset("/Game/Characters/Mannequins/Meshes/SKM_Manny_Simple")
if not t.object:
    raise RuntimeError("this Unreal's mannequin has no SKM_Manny_Simple")
t.filename, t.automated, t.prompt, t.replace_identical = os.environ["HUMAN_TO"], True, False, True
t.exporter, t.options = unreal.SkeletalMeshExporterFBX(), unreal.FbxExportOption()
if not unreal.Exporter.run_asset_export_task(t):
    raise RuntimeError("the export failed")
unreal.log("HUMAN skeleton exported")

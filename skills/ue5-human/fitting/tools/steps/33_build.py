# rig, skin in full size, the assembled character, and her body and face out for the clothes
def build(w):
    n = ASSET[w]
    low = w.lower()
    for go in range(8):
        r = U.MetaHumanCharacterAutoRiggingRequestParams()
        r.blocking = True
        r.report_progress = False
        r.rig_type = U.MetaHumanRigType.JOINTS_ONLY
        from_ = os.path.getsize(H + "/live.log")
        tryit("rig", lambda: S.request_auto_rigging(c, r))
        yield 3
        bad = "failed with code" in open(H + "/live.log", "rb").read()[from_:].decode("utf8", "ignore")
        say("rig try", go, "failed" if bad else "good")
        if not bad:
            break
        yield 12
    else:
        raise RuntimeError("Creator rigging failed after eight attempts")
    t = U.MetaHumanCharacterTextureRequestParams()
    t.blocking = True
    t.report_progress = False
    tryit("textures", lambda: S.request_texture_sources(c, t))
    say("high", c.has_high_resolution_textures)
    LIB.save_loaded_asset(c)
    yield 1
    b = U.MetaHumanCharacterEditorBuildParameters()
    b.pipeline_type = U.MetaHumanDefaultPipelineType.OPTIMIZED
    b.pipeline_quality = U.MetaHumanQualityLevel.HIGH
    b.absolute_build_path = "/Game/MetaHumans"
    b.common_folder_path = "/Game/MetaHumans/Common"
    b.enable_wardrobe_item_validation = False
    try:
        S.build_meta_human(character=c, params=b)
    except RuntimeError as e:
        if "Face_ControlBoard_CtrlRig" not in str(e):    # it complains about this control rig after it has succeeded; whether it has is seen below
            raise
    say("built", n)
    yield 3
    LIB.save_directory("/Game/MetaHumans", True, True)
    L_ = [a.split(".")[0] for a in LIB.list_assets("/Game/MetaHumans/" + n, True)]
    say("BUILT", w, [a.replace("/Game/MetaHumans/", "") for a in L_])
    for part in ("Body", "Face"):
        p = next((a for a in L_ if a.endswith(f"_{part}Mesh")), None)
        m = U.load_asset(p) if p else None
        if not m:
            raise RuntimeError(f"Build produced no {part} mesh")
        t = U.AssetExportTask()
        t.object = m
        t.filename = f"{H}/{low}_{part.lower()}.fbx"
        t.automated = True
        t.prompt = False
        t.replace_identical = True
        o = U.FbxExportOption()
        o.level_of_detail = False
        o.export_morph_targets = False
        t.options = o
        tryit("export " + part, lambda: U.Exporter.run_asset_export_task(t))
    P = S.get_face_landmarks(c)
    import json

    json.dump(P[8].z, open(f"{H}/{low}_tall.json", "w"))


def steps():
    from roster import person
    for w in [subject]:
        edit(ASSET[w])
        yield 1
        S.assemble_for_preview(character=c)
        yield 3
        q = table("look")[w]["browcol"] if "look" in person(w) else (0.5, 0.1)
        params({"Eyebrows": {"Melanin": q[0], "Redness": q[1]}, "Eyelashes": {"Melanin": 0.98}})
        yield 1
        yield from build(w)
        U.SystemLibrary.execute_console_command(None, "TRANSACTION RESET")
        U.SystemLibrary.collect_garbage()
        yield 1

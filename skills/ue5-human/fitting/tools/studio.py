"""The studio that the residents are photographed in, and the camera. Read by live.py. Cream paper all round, as on the drawn sheets, and soft light from in front."""

AMBIENT = 14.0  # lamps without shadows on four sides: skin in full shadow turns red
PAPER = (4.2, 2.35, 1.22)  # linear, before the camera; shown as the sheets' cream


def studio():
    E = U.get_editor_subsystem(U.EditorActorSubsystem)
    V = U.Vector
    Q = U.get_editor_subsystem(U.LevelEditorSubsystem)
    there = LIB.does_asset_exist("/Game/PortraitStudio")
    say("studio", Q.load_level("/Game/PortraitStudio") if there else Q.new_level("/Game/PortraitStudio"))
    for a in E.get_all_level_actors():  # nothing but what is put here below
        if not isinstance(a, (U.WorldSettings, U.Brush)):
            E.destroy_actor(a)

    def light(at, look, power, size, col=(1, 1, 1)):
        a = E.spawn_actor_from_class(
            U.RectLight, V(*at), U.MathLibrary.find_look_at_rotation(V(*at), V(*look))
        )
        k = a.get_component_by_class(U.RectLightComponent)
        k.set_mobility(U.ComponentMobility.MOVABLE)
        k.set_intensity(power * (1 if size == 300 else 0.75))
        k.set_editor_property("source_width", size)
        k.set_editor_property("source_height", size)
        k.set_light_color(U.LinearColor(*col, 1))
        k.set_editor_property("attenuation_radius", 1500)

    # hung close to where the camera looks from but out of its way: key a little above and to her right, fill opposite, two at the sides for profiles, one behind
    light((-150, 300, 260), (0, 0, 120), 17, 160, (1, 0.96, 0.91))
    light((190, 280, 170), (0, 0, 110), 10, 200, (1, 0.97, 0.94))
    light((-330, 20, 230), (0, 0, 115), 9, 200, (1, 0.97, 0.93))
    light((330, 20, 230), (0, 0, 115), 9, 200, (1, 0.97, 0.93))
    light((40, -300, 250), (0, 0, 110), 12, 220, (1, 0.97, 0.94))
    for x, y, pw in ((-210, 330, 20), (210, 330, 18), (-340, -60, 16), (340, -60, 16), (0, -340, 20)):
        light((x, y, 62), (0, 0, 60), pw, 200, (1, 0.97, 0.94))  # low, for the legs
    for x, y, z in ((0, 380, 150), (-330, 0, 130), (330, 0, 130), (0, -380, 150)) if AMBIENT else ():
        light((x, y, z), (0, 0, 100), AMBIENT, 300, (1, 0.97, 0.93))
        k = [a for a in E.get_all_level_actors() if isinstance(a, U.RectLight)][-1].get_component_by_class(
            U.RectLightComponent
        )
        k.set_cast_shadows(False)
        k.set_editor_property("specular_scale", 0.0)
    p = "/Game/PortraitFit/M_Paper"
    if LIB.does_asset_exist(p):
        LIB.delete_asset(p)  # made anew, so that PAPER above always counts
    if True:
        M = A.create_asset("M_Paper", "/Game/PortraitFit", U.Material, U.MaterialFactoryNew())
        M.set_editor_property("shading_model", U.MaterialShadingModel.MSM_UNLIT)
        M.set_editor_property("two_sided", True)
        v = L.create_material_expression(M, U.MaterialExpressionVectorParameter, -300, 0)
        v.set_editor_property("parameter_name", "Paper")
        v.set_editor_property("default_value", U.LinearColor(*PAPER, 1))
        L.connect_material_property(v, "", U.MaterialProperty.MP_EMISSIVE_COLOR)
        L.recompile_material(M)
        LIB.save_loaded_asset(M)
    s = E.spawn_actor_from_class(U.StaticMeshActor, V(0, 0, 100))
    k = s.static_mesh_component
    k.set_static_mesh(U.load_asset("/Engine/BasicShapes/Sphere"))
    k.set_material(0, U.load_asset(p))
    s.set_actor_scale3d(V(72, 72, 72))
    k.set_cast_shadow(False)
    s.set_actor_label("Paper")
    for n in ("affect_dynamic_indirect_lighting", "affect_distance_field_lighting"):
        k.set_editor_property(n, False)
    return E


def shoot(E, tag, at, look, fov=22, size=1100, bias=-1.2):
    """size: a number for a square, or (wide, high)"""
    w = U.get_editor_subsystem(U.UnrealEditorSubsystem).get_editor_world()
    V = U.Vector
    sz = size if isinstance(size, tuple) else (size, size)
    rt = U.RenderingLibrary.create_render_target2d(
        w, sz[0], sz[1], U.TextureRenderTargetFormat.RTF_RGBA8_SRGB
    )
    a = E.spawn_actor_from_class(
        U.SceneCapture2D, V(*at), U.MathLibrary.find_look_at_rotation(V(*at), V(*look))
    )
    k = a.capture_component2d
    k.set_editor_property("fov_angle", fov)
    k.set_editor_property("texture_target", rt)
    k.set_editor_property("capture_source", U.SceneCaptureSource.SCS_FINAL_COLOR_LDR)
    k.set_editor_property("always_persist_rendering_state", True)
    pp = k.get_editor_property("post_process_settings")
    for n, v in dict(
        auto_exposure_method=U.AutoExposureMethod.AEM_MANUAL,
        auto_exposure_apply_physical_camera_exposure=False,
        auto_exposure_bias=bias,
        vignette_intensity=0.0,
        bloom_intensity=0.0,
    ).items():
        pp.set_editor_property("override_" + n, True)
        pp.set_editor_property(n, v)
    k.set_editor_property("post_process_settings", pp)

    def done():
        U.RenderingLibrary.export_render_target(w, rt, H + "/shots", tag + ".png")
        E.destroy_actor(a)

    return done

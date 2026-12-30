"""Her drawn hair (restyle.py, hair_abc.py) brought in as a groom and shown on her. Read by live steps."""

N_ = (1.0, 1.0, 1.0)
B_ = (1.0, 0.87, 0.98)  # root, middle, tip: melanin, redness, dye
# colours of her hair at root, middle and tip (as drawn, sRGB), how much strands differ, shine, roughness, fill (stands in for the light that fair hair passes on from strand to strand)
TINT = table("tint")


def hair_base():
    p = "/Game/Hair/M_Strand"
    if LIB.does_asset_exist(p):
        return U.load_asset(p)
    M = A.create_asset("M_Strand", "/Game/Hair", U.Material, U.MaterialFactoryNew())
    M.set_editor_property("shading_model", U.MaterialShadingModel.MSM_HAIR)
    M.set_editor_property("two_sided", True)
    P_ = U.MaterialProperty
    at = L.create_material_expression(M, U.MaterialExpressionHairAttributes, -900, 0)
    say(
        "hair outputs",
        [str(x) for x in L.get_material_expression_output_names(at)]
        if hasattr(L, "get_material_expression_output_names")
        else "",
    )

    def par(n, v, y):
        vec = isinstance(v, tuple)
        e = L.create_material_expression(
            M, U.MaterialExpressionVectorParameter if vec else U.MaterialExpressionScalarParameter, -900, y
        )
        e.set_editor_property("parameter_name", n)
        e.set_editor_property("default_value", U.LinearColor(*v, 1) if vec else v)
        return e

    c = L.create_material_expression(M, U.MaterialExpressionCustom, -400, 0)
    ins = []
    for n in ("U", "S", "Root", "Mid", "Tip", "A", "B", "Vary"):
        q = U.CustomInput()
        q.set_editor_property("input_name", n)
        ins.append(q)
    c.set_editor_property("inputs", ins)
    c.set_editor_property("output_type", U.CustomMaterialOutputType.CMOT_FLOAT3)
    c.set_editor_property(
        "code",
        "float3 k=lerp(Root.rgb,Mid.rgb,smoothstep(0.02,A,U)); k=lerp(k,Tip.rgb,smoothstep(B,1.0,U)); float r=frac(S*91.7)-0.5; float g=frac(S*37.3)-0.5; return k*exp(r*Vary*1.6)*(1+float3(0.10,0.0,-0.14)*g*Vary*2);",
    )
    ok = [L.connect_material_expressions(at, "U", c, "U"), L.connect_material_expressions(at, "Seed", c, "S")]
    for n, v, y in (
        ("Root", (0.1, 0.1, 0.1), 200),
        ("Mid", (0.1, 0.1, 0.1), 350),
        ("Tip", (0.1, 0.1, 0.1), 500),
        ("A", 0.3, 650),
        ("B", 0.5, 720),
        ("Vary", 0.3, 790),
    ):
        ok.append(L.connect_material_expressions(par(n, v, y), "", c, n))
    m = L.create_material_expression(M, U.MaterialExpressionMultiply, -100, 300)
    ok += [
        L.connect_material_expressions(c, "", m, "A"),
        L.connect_material_expressions(par("Fill", 0.1, 900), "", m, "B"),
        L.connect_material_property(c, "", P_.MP_BASE_COLOR),
        L.connect_material_property(m, "", P_.MP_EMISSIVE_COLOR),
        L.connect_material_property(par("Shine", 0.3, 1000), "", P_.MP_SPECULAR),
        L.connect_material_property(par("Rough", 0.4, 1070), "", P_.MP_ROUGHNESS),
        L.connect_material_property(par("Scatter", 0.3, 1140), "", P_.MP_METALLIC),
    ]
    say("hair material", ok)
    L.set_material_usage(M, U.MaterialUsage.MATUSAGE_HAIR_STRANDS)
    L.recompile_material(M)
    LIB.save_loaded_asset(M)
    return M


LOCKS = table("locks")  # how dark the dark locks are, and how light the light ones


def hair_material(who, tone=1, tint=None):
    p = f"/Game/Hair/MI_own_{who}_{tone}"
    m = (
        U.load_asset(p)
        if LIB.does_asset_exist(p)
        else A.create_asset(
            f"MI_own_{who}_{tone}",
            "/Game/Hair",
            U.MaterialInstanceConstant,
            U.MaterialInstanceConstantFactoryNew(),
        )
    )
    L.set_material_instance_parent(m, hair_base())
    r, d, t, vary, shine, rough, fill_ = tint or TINT[who]
    lin = lambda c: U.LinearColor(*[min((x / 255) ** 2.2 * LOCKS[who][tone], 0.95) for x in c], 1)
    for n, c in (("Root", r), ("Mid", d), ("Tip", t)):
        L.set_material_instance_vector_parameter_value(m, n, lin(c))
    for n, v in dict(
        Vary=vary, Shine=shine, Rough=rough, Fill=fill_, A=table("tint_mid")[who], B=0.45
    ).items():
        L.set_material_instance_scalar_parameter_value(m, n, float(v))
    L.update_material_instance(m)
    LIB.save_loaded_asset(m)
    return m


def drawn_base():
    """hair in the drawings' own colours: drawnhair.py gives every point of every strand its colour, hair_abc.cpp stores it in the groom, and this shows it"""
    p = "/Game/Hair/M_StrandColour2"
    if LIB.does_asset_exist(p):
        return U.load_asset(p)
    M = A.create_asset("M_StrandColour2", "/Game/Hair", U.Material, U.MaterialFactoryNew())
    M.set_editor_property("shading_model", U.MaterialShadingModel.MSM_HAIR)
    M.set_editor_property("two_sided", True)
    P_ = U.MaterialProperty
    mk = lambda c, x, y: L.create_material_expression(M, c, x, y)
    link = L.connect_material_expressions
    ok = []

    def par(n, v, y):
        e = mk(U.MaterialExpressionScalarParameter, -600, y)
        e.set_editor_property("parameter_name", n)
        e.set_editor_property("default_value", v)
        return e

    h = mk(U.MaterialExpressionHairAttributes, -600, 0)
    sq = mk(U.MaterialExpressionMultiply, -400, 0)
    ok += [link(h, "BaseColor", sq, "A"), link(h, "BaseColor", sq, "B")]  # the engine keeps the square root
    for n, v, y, q in (("Lit", 0.0, 300, P_.MP_BASE_COLOR), ("Fill", 0.34, 450, P_.MP_EMISSIVE_COLOR)):
        m = mk(U.MaterialExpressionMultiply, -200, y)
        ok += [link(sq, "", m, "A"), link(par(n, v, y), "", m, "B"), L.connect_material_property(m, "", q)]
    for n, v, y, q in (
        ("Shine", 0.0, 600, P_.MP_SPECULAR),
        ("Rough", 0.9, 670, P_.MP_ROUGHNESS),
        ("Scatter", 0.0, 740, P_.MP_METALLIC),
        ("Back", 0.0, 810, P_.MP_CUSTOM_DATA0),
    ):
        ok.append(
            L.connect_material_property(par(n, v, y), "", q)
        )  # Back: light through the hair, which left white tips
    say("drawn hair material", all(ok), len(ok))
    L.set_material_usage(M, U.MaterialUsage.MATUSAGE_HAIR_STRANDS)
    L.recompile_material(M)
    LIB.save_loaded_asset(M)
    return M


LIGHT = table(
    "light"
)  # hair that takes the studio's light and casts shadows; without an entry it only glows in its own flat colour
GLOW = table("glow")  # how bright, so that it looks as drawn


def drawn_material(style, group):
    p = f"/Game/Hair/MI_{style}_g{group}"
    m = (
        U.load_asset(p)
        if LIB.does_asset_exist(p)
        else A.create_asset(
            f"MI_{style}_g{group}",
            "/Game/Hair",
            U.MaterialInstanceConstant,
            U.MaterialInstanceConstantFactoryNew(),
        )
    )
    L.set_material_instance_parent(m, drawn_base())
    for n, v in dict(
        dict(Lit=0, Fill=GLOW[style.split("_")[0]], Shine=0, Rough=0.9),
        **(LIGHT.get(style.split("_")[0], {}) if str(group) == "0" else {}),
    ).items():
        L.set_material_instance_scalar_parameter_value(m, n, float(v))
    L.update_material_instance(m)
    LIB.save_loaded_asset(m)
    return m


def groom_in(style):
    """three grooms, darker to lighter locks (hair_abc.py)"""
    import json

    mp = f"{H}/hair/{style}_map.json"
    for q in json.load(open(mp))["groups"] if os.path.exists(mp) else range(3):
        f = f"{style}_{q}"
        t = U.AssetImportTask()
        fill(
            t,
            filename=f"{H}/hair/{f}.abc",
            destination_path="/Game/Hair",
            destination_name="G_" + f,
            automated=True,
            replace_existing=True,
            save=True,
            factory=U.HairStrandsFactory(),
            options=U.GroomImportOptions(),
        )
        A.import_asset_tasks([t])
        yield 1
        if not LIB.does_asset_exist("/Game/Hair/G_" + f):
            raise RuntimeError("groom not imported: " + f)


def hair_on(style, who):
    for a in [
        x
        for x in EE.get_all_level_actors()
        if isinstance(x, U.GroomActor) or x.get_actor_label() in ("Claw", "Plug")
    ]:
        EE.destroy_actor(a)
    if style in table("claw")[who]:
        claw(who)
    if table("plugs")[who]:
        plugs(who)
    import json

    own = os.path.exists(f"{H}/hair/{style}_map.json")
    groups = json.load(open(f"{H}/hair/{style}_map.json"))["groups"] if own else range(3)
    for q in groups:
        a = EE.spawn_actor_from_class(U.GroomActor, U.Vector(0, 0, 0))
        k = a.get_component_by_class(U.GroomComponent)
        g_ = U.load_asset(f"/Game/Hair/G_{style}_{q}")
        if not g_:
            raise RuntimeError(f"no groom {style}_{q}")
        k.set_groom_asset(g_)
        k.set_cast_shadow(not own or (who in LIGHT and str(q) == "0"))
        m = drawn_material(style, q) if own else hair_material(who, q)
        for i in range(max(1, k.get_num_materials())):
            k.set_material(i, m)
    return a


def claw(who, at=(0, 0, 0)):
    """the claw clip (clip.py) on the twist at the back of her head"""
    p = "/Game/PortraitFit/clip"
    q = "/Game/PortraitFit/M_Claw"
    if not LIB.does_asset_exist(p):
        t = U.AssetImportTask()
        fill(
            t,
            filename=f"{H}/cloth/clip.fbx",
            destination_path="/Game/PortraitFit",
            destination_name="clip",
            automated=True,
            replace_existing=True,
            save=True,
        )
        A.import_asset_tasks([t])
    if not LIB.does_asset_exist(q):
        M = A.create_asset("M_Claw", "/Game/PortraitFit", U.Material, U.MaterialFactoryNew())
        v = L.create_material_expression(M, U.MaterialExpressionConstant3Vector, -300, 0)
        v.set_editor_property("constant", U.LinearColor(0.008, 0.008, 0.009, 1))
        L.connect_material_property(v, "", U.MaterialProperty.MP_BASE_COLOR)
        r = L.create_material_expression(M, U.MaterialExpressionConstant, -300, 200)
        r.set_editor_property("r", 0.35)
        L.connect_material_property(r, "", U.MaterialProperty.MP_ROUGHNESS)
        L.recompile_material(M)
        LIB.save_loaded_asset(M)
    x, y, z = map(float, open(f"{H}/hair/{who}_tie.txt").read().split())
    y -= 1.0
    a = EE.spawn_actor_from_class(U.StaticMeshActor, U.Vector(x, y, z))
    k = a.static_mesh_component
    k.set_mobility(U.ComponentMobility.MOVABLE)
    m = next(
        U.load_asset(str(d.package_name))
        for d in U.AssetRegistryHelpers.get_asset_registry().get_assets_by_path("/Game/PortraitFit")
        if str(d.asset_name).lower().startswith("clip")
        and isinstance(U.load_asset(str(d.package_name)), U.StaticMesh)
    )
    k.set_static_mesh(m)
    b = m.get_bounding_box()
    say("clip", b.min.to_tuple(), b.max.to_tuple())
    [k.set_material(i, U.load_asset(q)) for i in range(k.get_num_materials())]
    a.set_actor_label("Claw")


def plugs(who):
    """grey plugs in her ear lobes"""
    q = "/Game/PortraitFit/M_Plug"
    if not LIB.does_asset_exist(q):
        M = A.create_asset("M_Plug", "/Game/PortraitFit", U.Material, U.MaterialFactoryNew())
        v = L.create_material_expression(M, U.MaterialExpressionConstant3Vector, -300, 0)
        v.set_editor_property("constant", U.LinearColor(0.12, 0.12, 0.125, 1))
        L.connect_material_property(v, "", U.MaterialProperty.MP_BASE_COLOR)
        r = L.create_material_expression(M, U.MaterialExpressionConstant, -300, 200)
        r.set_editor_property("r", 0.45)
        L.connect_material_property(r, "", U.MaterialProperty.MP_ROUGHNESS)
        L.recompile_material(M)
        LIB.save_loaded_asset(M)
    for l in open(f"{H}/hair/{who}_lobe.txt"):
        x, y, z = map(float, l.split())
        a = EE.spawn_actor_from_class(
            U.StaticMeshActor, U.Vector(x, y, z), U.Rotator(pitch=90 if x > 0 else -90)
        )
        k = a.static_mesh_component
        k.set_mobility(U.ComponentMobility.MOVABLE)
        k.set_static_mesh(U.load_asset("/Engine/BasicShapes/Cylinder"))
        a.set_actor_scale3d(U.Vector(0.0125, 0.0125, 0.009))
        k.set_material(0, U.load_asset(q))
        a.set_actor_label("Plug")

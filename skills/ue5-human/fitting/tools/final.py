"""The finished character as the sheets show her: assembled body without the skin under her clothes, garments (cloth.py, paint_cloth.py), hair (wig.py), arms lowered, from the sheet's own angles. Read by live steps; needs live.py, studio.py, looks.py, wig.py."""

CAST = {}
D_ = "/Game/PortraitFit"
# degrees: shoulder blade down, upper arm down from the bind pose, elbow out, upper arm back, forearm back; cm: shoulder outwards; arm longer by
POSE = table("pose")
# how far upper arm and forearm come forward per cm of fall, off the side drawings
REACH = table("reach")


def mh(who, part):
    n = ASSET[who.capitalize()]
    return f"/Game/MetaHumans/{n}/{part}/SKM_{n}_{part}Mesh"


def cloth_material():
    p = D_ + "/M_Fabric"
    if LIB.does_asset_exist(p):
        M = U.load_asset(p)
        E_ = U.MaterialProperty.MP_EMISSIVE_COLOR
        if not L.get_material_property_input_node(
            M, E_
        ):  # a little light of its own: the studio has no sky, so creases went black
            c = L.get_material_property_input_node(M, U.MaterialProperty.MP_BASE_COLOR)
            k = L.create_material_expression(M, U.MaterialExpressionMultiply, -200, 900)
            k.set_editor_property("const_b", 0.30)
            L.connect_material_expressions(c, "RGB", k, "A")
            L.connect_material_property(k, "", E_)
            L.recompile_material(M)
            LIB.save_loaded_asset(M)
        return M
    M = A.create_asset("M_Fabric", D_, U.Material, U.MaterialFactoryNew())
    P_ = U.MaterialProperty

    def tex(n, y, normal):
        e = L.create_material_expression(M, U.MaterialExpressionTextureSampleParameter2D, -500, y)
        e.set_editor_property("parameter_name", n)
        if normal:
            e.set_editor_property("texture", U.load_asset("/Engine/EngineMaterials/DefaultNormal"))
            e.set_editor_property("sampler_type", U.MaterialSamplerType.SAMPLERTYPE_NORMAL)
        else:
            e.set_editor_property("texture", U.load_asset("/Engine/EngineResources/WhiteSquareTexture"))
        return e

    L.connect_material_property(tex("Color", 0, False), "RGB", P_.MP_BASE_COLOR)
    L.connect_material_property(tex("Normal", 300, True), "RGB", P_.MP_NORMAL)
    for v, y, q in ((0.88, 600, P_.MP_ROUGHNESS), (0.25, 700, P_.MP_SPECULAR)):
        e = L.create_material_expression(M, U.MaterialExpressionConstant, -300, y)
        e.set_editor_property("r", v)
        L.connect_material_property(e, "", q)
    M.set_editor_property("two_sided", True)
    L.set_material_usage(M, U.MaterialUsage.MATUSAGE_SKELETAL_MESH)
    L.recompile_material(M)
    LIB.save_loaded_asset(M)
    return M


def bring(files, dest, opts=None):
    T = []
    for f_, n in files:
        t = U.AssetImportTask()
        fill(
            t,
            filename=f_,
            destination_path=dest,
            destination_name=n,
            automated=True,
            replace_existing=True,
            save=True,
        )
        (t.set_editor_property("options", opts) if opts else None)
        T.append(t)
    A.import_asset_tasks(T)


def texture(png, name, kind="color"):
    bring([(png, name)], D_)
    t = U.load_asset(f"{D_}/{name}")
    t.set_editor_property(
        "compression_settings",
        U.TextureCompressionSettings.TC_NORMALMAP
        if kind == "normal"
        else U.TextureCompressionSettings.TC_BC7,
    )
    t.set_editor_property("srgb", kind == "color")
    t.set_editor_property("flip_green_channel", False)
    LIB.save_loaded_asset(t)
    return t


def instance(name, parent, tex):
    p = f"{D_}/{name}"
    m = (
        U.load_asset(p)
        if LIB.does_asset_exist(p)
        else A.create_asset(name, D_, U.MaterialInstanceConstant, U.MaterialInstanceConstantFactoryNew())
    )
    L.set_material_instance_parent(m, parent)
    for k, v in tex.items():
        L.set_material_instance_texture_parameter_value(m, k, v)
    L.update_material_instance(m)
    LIB.save_loaded_asset(m)
    return m


def posture(who):
    """as measured so far; a new character has only `fwd`, and stands as Creator made her until the rest is measured"""
    import json

    return dict(dict.fromkeys(("fwd", "trap", "clav", "shoulder", "stance", "shin", "toe"), 0), **json.load(open(R + "/posture.json"))[who])


def mould(who, d):
    """trunk brought to the depth her side view has (posture.json); moves only forwards and back, so arms and pose stay as they are"""
    G_, L_ = U.GeometryScript_MeshQueries, U.GeometryScript_List
    r = G_.get_all_vertex_positions(d, False)
    r = next(x for x in (r if isinstance(r, tuple) else (r,)) if isinstance(x, U.GeometryScriptVectorList))
    V = L_.convert_vector_list_to_array(r)
    q = dict(
        {"arm": 1, "front": [[0, 0], [200, 0]], "back": [[0, 0], [200, 0]], "wide": [[0, 0], [200, 0]]},
        **posture(who),
    )
    st_ = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(min(max((v - a) / (b - a), 0), 1))

    def tab(T, z):
        if z <= T[0][0] or z >= T[-1][0]:
            return 0.0
        if (
            q.get("curve") == "smooth"
        ):  # one curve through all the rows; easing in and out at every row prints a ring at each
            i = next(i for i in range(1, len(T)) if z <= T[i][0])
            m = [
                0.0 if j in (0, len(T) - 1) else (T[j + 1][1] - T[j - 1][1]) / (T[j + 1][0] - T[j - 1][0])
                for j in (i - 1, i)
            ]
            (a, u), (b, v) = T[i - 1], T[i]
            h = b - a
            t = (z - a) / h
            return (
                (2 * t**3 - 3 * t * t + 1) * u
                + (t**3 - 2 * t * t + t) * h * m[0]
                + (3 * t * t - 2 * t**3) * v
                + (t**3 - t * t) * h * m[1]
            )
        for (a, u), (b, v) in zip(T, T[1:]):
            if z <= b:
                return u + (v - u) * st_(a, b, z)

    B_ = array.array("f", open(f"{H}/{who}_whole.bin", "rb").read())
    W_ = [U.Vector(*B_[i : i + 3]) for i in range(0, len(B_), 3)]
    Y0 = {}
    for v in W_:  # front and back of her trunk at every height
        if abs(v.x) < 13 and v.z < 150:
            k = str(int(v.z))
            a, b = Y0.get(k, (99, -99))
            Y0[k] = (min(a, v.y), max(b, v.y))
    zs = sorted(map(int, Y0))
    even_ = lambda i: [
        Y0.get(str(z), Y0[str(min(zs, key=lambda q: abs(q - z)))])[i] for z in range(zs[0], zs[-1] + 1)
    ]

    def smooth(a):  # by whole centimetres it would step, and crumple the cloth
        for _ in range(6):
            a = [(a[max(i - 1, 0)] + 2 * a[i] + a[min(i + 1, len(a) - 1)]) / 4 for i in range(len(a))]
        return a

    ya, yb = smooth(even_(0)), smooth(even_(1))

    def trunk(z):
        u = min(max(z - 0.5 - zs[0], 0), len(ya) - 1.001)
        i = int(u)
        u -= i
        return ya[i] * (1 - u) + ya[i + 1] * u, yb[i] * (1 - u) + yb[i + 1] * u

    import json

    f_ = f"{H}/shape/{who}_arm.json"
    armv = lambda v: abs(v.x) > 15 and v.z > (112 if abs(v.x) < 19 else 104 if abs(v.x) < 24 else 84)
    if not os.path.exists(f_):  # middle of the arm, front to back, along it
        C = {}
        for v in W_:
            if armv(v):
                k = str(int(abs(v.x)))
                a, b = C.get(k, (99, -99))
                C[k] = (min(a, v.y), max(b, v.y))
        json.dump({k: (a + b) / 2 for k, (a, b) in C.items()}, open(f_, "w"))
    C = {int(k): v for k, v in json.load(open(f_)).items()}
    ks = sorted(C)
    C = dict(zip(ks, smooth([C[k] for k in ks])))
    mid = lambda x: (lambda i, t: C.get(i, 0) * (1 - t) + C.get(i + 1, C.get(i, 0)) * t)(int(x), x - int(x))
    thick = lambda x: (st_(15.5, 20, x) * (q["arm"] - 1)) * (1 - 0.5 * st_(27, 35, x)) * (1 - st_(36, 43, x))
    CZ = {}
    for v in W_:
        if armv(v):
            k = int(abs(v.x))
            a, b = CZ.get(k, (999, -999))
            CZ[k] = (min(a, v.z), max(b, v.z))
    kz = sorted(CZ)
    CZ = dict(zip(kz, smooth([sum(CZ[k]) / 2 for k in kz])))
    midz = lambda x: (lambda i, t: CZ.get(i, 0) * (1 - t) + CZ.get(i + 1, CZ.get(i, 0)) * t)(
        int(x), x - int(x)
    )
    TOPS = {}
    for v in W_:
        if v.z < 146:
            k = int(abs(v.x) + 0.5)
            TOPS[k] = max(TOPS.get(k, -99), v.z)  # her upper outline from neck to arm
    LG = {}
    LY = {}
    for v in W_:
        if v.z < 81 and abs(v.x) < 26:
            k = int(v.z)
            a, b = LG.get(k, (99, -99))
            LG[k] = (min(a, abs(v.x)), max(b, abs(v.x)))
            a, b = LY.get(k, (99, -99))
            LY[k] = (min(a, v.y), max(b, v.y))
    f_ = f"{R}/heads/{who}.json"
    HD = json.load(open(f_)) if os.path.exists(f_) else None
    zh = json.load(open(f"{H}/fit_{who}.json"))["handles"]["64"][2]
    f_ = f"{H}/shape/{who}_bust.json"
    BF = json.load(open(f_)) if os.path.exists(f_) else None
    out = []
    n = 0
    for v in V:
        y = v.y
        x = v.x
        z = v.z
        ax_ = abs(x)
        k = trunk(v.z) if min(12, q["back"][0][0]) < v.z < 149 else None
        if k:
            t = min(max((v.y - k[0]) / max(k[1] - k[0], 1), 0), 1)
            hi_ = st_(108, 121, v.z)
            w = 1 - st_(21 - 7 * hi_, 25 - 6 * hi_, abs(v.x))
            w = 1 - st_(31, 36, abs(v.x)) if v.z < 95 else w
            y += w * (tab(q["back"], v.z) * (1 - t) ** 0.8 + tab(q["front"], v.z) * t**1.5)
            n += y != v.y
        if k and q.get("seat") and 62 < v.z < 96:
            y += (
                tab(q["seat"], v.z - 4.5 * st_(8, 18, ax_))
                * (1 - t) ** 1.2
                * (1 - st_(9, 18, ax_))
                * (0.35 + 0.65 * st_(0, 3.5, ax_))
            )  # round beneath, tucked in at the fold, which rises and softens outwards
        if (
            k and q.get("seatface")
        ):  # the seat laid on one round surface into its fold: y by height and distance from the middle, with how much it counts
            SF = q["seatface"]
            a_ = min(
                max(ax_ + tab(q["wide"], v.z) * st_(0, 1, ax_ / 15), 0) / SF["s"], len(SF["y"][0]) - 1.001
            )
            b_ = (v.z - SF["z0"]) / SF["s"]
            if 0 <= b_ < len(SF["y"]) - 1.001:
                i, j = int(b_), int(a_)
                b_ -= i
                a_ -= j
                g = lambda T: (
                    (T[i][j] * (1 - a_) + T[i][j + 1] * a_) * (1 - b_)
                    + (T[i + 1][j] * (1 - a_) + T[i + 1][j + 1] * a_) * b_
                )
                y += (g(SF["y"]) - y) * g(SF["w"]) * (1 - st_(*SF.get("t", (0.22, 0.42)), t))
        if q.get("shift") and v.z < 71 and not armv(v) and ax_ < 27:
            y += (
                q["shift"][0][1] if v.z <= q["shift"][0][0] else tab(q["shift"], v.z)
            )  # the lower legs further forward, feet and all
        if k and BF and 106 < z < 141 and ax_ < 17:  # points of the chest rounded off (bustfield.py)
            u, w = (x - BF["x0"]) / BF["s"], (z - BF["z0"]) / BF["s"]
            i, j = int(w), int(u)
            w -= i
            u -= j
            A_ = BF["d"]
            if 0 <= i < len(A_) - 1 and 0 <= j < len(A_[0]) - 1:
                y += (
                    (A_[i][j] * (1 - u) + A_[i][j + 1] * u) * (1 - w)
                    + (A_[i + 1][j] * (1 - u) + A_[i + 1][j + 1] * u) * w
                ) * st_(0.35, 0.6, t)
        if (
            k and q.get("bust") and v.z > 113
        ):  # upper chest filled out to the outline of the side drawing, and the upper back
            y += tab([(a, o) for a, o, i in q["bust"]], v.z) * t**1.5 * (0.45 + 0.55 * st_(0, 4.5, ax_)) * (
                1 - st_(11, 16.5, ax_)
            ) + tab([(a, i) for a, o, i in q["bust"]], v.z) * (1 - t) ** 0.8 * (1 - st_(12, 18, ax_))
        if armv(v) and abs(v.x) < 44:
            y += (v.y - mid(abs(v.x))) * thick(abs(v.x))
            n += 1
            z += (v.z - midz(ax_)) * (q.get("armz", 1) - 1) * st_(17, 22, ax_) * (1 - st_(36, 43, ax_))
        if q.get("armf") and armv(v):
            y += (
                tab(q["armf"], ax_) * st_(-4, 4.5, v.y - mid(ax_))
            )  # front of the upper arm filled out to the side drawing, by the distance from her middle with the arms out
        if not (armv(v) or ax_ > 26):
            x += (
                (1 if x > 0 else -1)
                * tab(q["wide"], v.z)
                * st_(0, 1, ax_ / 15)
                * (1 - (st_(16, 18.5 + 3.5 * st_(110, 114, v.z), ax_) if v.z > 98 else 0))
            )
        if q.get("foot") and v.z < 16:
            x += (
                (1 if v.x > 0 else -1) * tab(q["foot"], max(v.z, -2.9)) * st_(0, 3, ax_)
            )  # feet as near together as drawn
        if (
            v.z < 80 and q.get("leg") and v.z > max(q["leg"][0][0], -2.99) and not armv(v)
        ):  # a leg's outer and inner side, fitbody.py
            e = LG.get(int(v.z)) or LG[min(LG, key=lambda i: abs(i - v.z))]
            t = min(max((ax_ - e[0]) / max(e[1] - e[0], 1), 0), 1)
            T_ = q["leg"]
            x += (
                (1 if v.x > 0 else -1)
                * (tab([(a, o) for a, o, i in T_], v.z) * t + tab([(a, i) for a, o, i in T_], v.z) * (1 - t))
                * st_(0, 3, ax_)
            )
        if (
            q.get("ankle") and v.z < 20 and not armv(v) and ax_ < 27
        ):  # the four sides of ankle and foot, height by height: rows (height, outer, inner (+ outwards), back, front (+ forwards)), so that the shin runs straight down into the foot
            near = lambda T, i: T.get(i) or T[min(T, key=lambda j: abs(j - i))]
            k_ = int(v.z + 99.5) - 100
            f_ = v.z - 0.5 - k_
            e, c = ([a_ * (1 - f_) + b_ * f_ for a_, b_ in zip(near(T, k_), near(T, k_ + 1))] for T in (LG, LY))
            t = min(max((ax_ - e[0]) / max(e[1] - e[0], 1), 0), 1)
            u_ = min(max((v.y - c[0]) / max(c[1] - c[0], 1), 0), 1)
            g_ = [
                tab(
                    [(r[0], r[i]) for r in q["ankle"]],
                    max(v.z, q["ankle"][0][0] + 0.01),
                )
                for i in (1, 2, 3, 4)
            ]
            x += (1 if v.x > 0 else -1) * (g_[0] * t + g_[1] * (1 - t))
            y += g_[2] * (1 - u_) + g_[3] * u_
        if q.get("heel") and v.z < 20 and ax_ < 26:
            x += (
                (1 if v.x > 0 else -1) * tab(q["heel"], v.z) * (1 - st_(-1.8, 1.2, v.y))
            )  # the tendon in one line from calf to heel
        if q.get("cap") and 118 < v.z < 145:
            u = tab(q["cap"], ax_) * (
                1
                - st_(
                    1.5,
                    9,
                    TOPS.get(int(ax_), -99) * (1 - ax_ % 1) + TOPS.get(int(ax_) + 1, -99) * (ax_ % 1) - v.z,
                )
            )
            z += u
            x -= (
                (1 if x > 0 else -1) * u * q.get("capin", 0)
            )  # the corner of the shoulder as square as drawn: lift by distance from the middle, arms out, fading downwards
        z -= q["trap"] * st_(3.5, 8.5, ax_) * (1 - st_(11, 17, ax_)) * st_(126, 136, v.z)
        if HD and z > zh - 21:  # skull, ears and neck as on the sheet without hair (heads.py)
            h_ = z - zh
            kf = min(max((h_ + 15) / 7, 0.1), 1)
            kb = min(max(0.22 + (h_ + 10) * 0.078, 0.2 if h_ > -16 else 0.02), 1)
            t = st_(-5, 6, y)
            yp = y + q.get("made", q["fwd"]) * (kb + (kf - kb) * t)
            u = min(max(yp - HD["y0"], 0), len(HD["dy"]) - 1.001)
            w = min(max(z - HD["z0"], 0), len(HD["dy"][0]) - 1.001)
            i, j = int(u), int(w)
            u -= i
            w -= j
            g = lambda T: (
                (T[i][j] * (1 - u) + T[i + 1][j] * u) * (1 - w)
                + (T[i][j + 1] * (1 - u) + T[i + 1][j + 1] * u) * w
            )
            k = 1 if h_ > -8 else 1 - st_(8, 14, abs(x))
            for (a, p_), (b, r_) in zip(HD["wide"], HD["wide"][1:]):
                if a <= z <= b:
                    x *= 1 + ((p_ + (r_ - p_) * (z - a) / max(b - a, 1e-6)) - 1) * k
                    break
            g_ = g(HD["dy"]) * k
            y += g_
            z += g(HD["dz"]) * k
            for (a, p_), (b, r_) in zip(
                HD.get("jaw", []), HD.get("jaw", [])[1:]
            ):  # the corners of the jaw, cm each side
                if a <= z <= b:
                    x -= (
                        (1 if x > 0 else -1)
                        * (p_ + (r_ - p_) * (z - a) / (b - a))
                        * st_(2, 5.5, abs(x))
                        * st_(-3, 1, yp)
                        * (1 - st_(9, 11, abs(x)))
                    )
                    break
            if (
                "nape" in HD and HD["nape"][0][0] <= z < HD["nape"][-1][0]
            ):  # an even slope from neck to back (nape.py)
                i = int((z - HD["nape"][0][0]) * 2)
                (a, s0, b0), (_, s1, b1) = HD["nape"][i], HD["nape"][min(i + 1, len(HD["nape"]) - 1)]
                u = (z - a) * 2
                y += (
                    (s0 + (s1 - s0) * u)
                    * (1 - st_(11, 17, abs(x)))
                    * (1 - st_(0, 9, yp + g_ - b0 - (b1 - b0) * u))
                )
            PU = HD.get("push")
            if PU:  # her features where the portrait has them (likeness.py)
                a = min(max((x + 9) * 2, 0), 35.99)
                b = min(max((z - PU["z0"]) * 2, 0), len(PU["grid"]) - 1.001)
                i, j = int(b), int(a)
                u, w = b - i, a - j
                A_ = PU["grid"]
                k = st_(PU["y0"], PU["y0"] + 4, yp + g_)
                dx, dz, *dy_ = (
                    (A_[i][j][c] * (1 - w) + A_[i][j + 1][c] * w) * (1 - u)
                    + (A_[i + 1][j][c] * (1 - w) + A_[i + 1][j + 1][c] * w) * u
                    for c in range(len(A_[0][0]))
                )
                x += dx * k
                z += dz * k
                y += dy_[0] * k if dy_ else 0
            for P3 in HD.get(
                "push3", []
            ):  # and her cheeks and jaw to the outlines (heads3.py), on a lattice of whole centimetres where she stands
                f3 = [
                    (c - o) / P3.get("s", 1)
                    for c, o in zip((x, y + P3.get("f", q.get("made", q["fwd"])), z), P3["o"])
                ]
                A3 = P3["grid"]
                n3 = (len(A3), len(A3[0]), len(A3[0][0]))
                if all(0 <= c < n - 1 for c, n in zip(f3, n3)):
                    i3 = [int(c) for c in f3]
                    r3 = [c - i for c, i in zip(f3, i3)]
                    s3 = [0.0, 0.0, 0.0]
                    for a3 in range(8):
                        b3 = (a3 & 1, a3 >> 1 & 1, a3 >> 2)
                        w3 = 1.0
                        for c in range(3):
                            w3 *= r3[c] if b3[c] else 1 - r3[c]
                        g3 = A3[i3[0] + b3[0]][i3[1] + b3[1]][i3[2] + b3[2]]
                        s3 = [t + w3 * v_ for t, v_ in zip(s3, g3)]
                    x += s3[0]
                    y += s3[1]
                    z += s3[2]
        out.append(U.Vector(x, y, z))
    U.GeometryScript_MeshEdits.set_all_mesh_vertex_positions(d, L_.convert_array_to_vector_list(out))
    U.GeometryScript_Normals.recompute_normals(
        d, U.GeometryScriptCalculateNormalsOptions()
    ) if False else None
    say("mould", who, "moved", n, "of", len(V))


def ease(who, d):
    """the front of the thigh tied a little to the hips ("quad" in posture.json, the same sum in wardrobe.py): standing nothing changes, seated a full thigh lies flat instead of rising in a dome"""
    k_ = posture(who).get("quad")
    K = U.GeometryScript_BoneWeights
    Q_ = U.GeometryScript_MeshQueries
    if not k_:
        return
    st = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(min(max((v - a) / (b - a), 0), 1))
    r = Q_.get_all_vertex_positions(d, False)
    V = U.GeometryScript_List.convert_vector_list_to_array(
        next(x for x in (r if isinstance(r, tuple) else (r,)) if isinstance(x, U.GeometryScriptVectorList))
    )
    ix = lambda b: next(x for x in K.get_bone_index(d, b) if type(x) is int)
    hip = ix("pelvis")
    T = {
        ix(f"{b}_{s}")
        for s in "lr"
        for b in (
            "thigh",
            "thigh_twist_01",
            "thigh_twist_02",
            "thigh_twistCor_01",
            "thigh_twistCor_02",
            "thigh_correctiveRoot",
            "thigh_bck",
            "thigh_fwd",
            "thigh_out",
            "thigh_bck_lwr",
            "thigh_in",
            "thigh_fwd_lwr",
        )
    }
    n = 0
    for i, v in enumerate(V):
        if not (50 < v.z < 86 and v.y > 1 and abs(v.x) < 24):
            continue
        w = {}
        [
            w.__setitem__(x.bone_index, w.get(x.bone_index, 0) + x.weight)
            for x in next(
                x for x in K.get_vertex_bone_weights(d, i) if not isinstance(x, (bool, U.DynamicMesh))
            )
        ]
        a = (
            k_
            * st(50, 68, v.z)
            * (1 - st(76, 86, v.z))
            * st(1, 11, v.y)
            * st(0.3, 0.8, sum(q for b, q in w.items() if b in T))
        )
        if a < 0.002:
            continue
        w = {b: q * (1 - a) for b, q in w.items()}
        w[hip] = w.get(hip, 0) + a
        L_ = []
        n += 1
        for b, q in w.items():
            x = U.GeometryScriptBoneWeight()
            x.set_editor_property("bone_index", b)
            x.set_editor_property("weight", q)
            L_.append(x)
        K.set_vertex_bone_weights(d, i, L_)
    say("eased", who, n)


def outfit_in(who, nn):
    """Brings in what wardrobe.py and ward_fbx.py made of one drawn outfit, with her body and shoulders cleared beneath it"""
    import glob

    o = U.FbxImportUI()
    o.import_mesh = True
    o.import_as_skeletal = True
    o.mesh_type_to_import = U.FBXImportType.FBXIT_SKELETAL_MESH
    o.skeleton = U.load_asset(mh(who, "Body")).skeleton
    o.import_animations = False
    o.import_materials = False
    o.import_textures = False
    o.create_physics_asset = False
    o.skeletal_mesh_import_data.set_editor_property(
        "normal_import_method", U.FBXNormalImportMethod.FBXNIM_COMPUTE_NORMALS
    )
    for s in worn(who, nn):
        n = f"{who}_{s}"
        bring([(f"{H}/ward/{n}.fbx", n)], D_, o)
        m = instance(
            "MI_" + n,
            cloth_material(),
            {
                "Color": texture(f"{H}/ward/{n}_c.png", f"T_{n}_c"),
                "Normal": texture(f"{H}/ward/{n}_n.png", f"T_{n}_n", "normal"),
            },
        )
        g_ = U.load_asset(f"{D_}/{n}")
        ms = [x.copy() for x in g_.materials]
        for x in ms:
            x.material_interface = m
        g_.set_editor_property("materials", ms)
        LIB.save_loaded_asset(g_)
    u = f"{H}/ward/{who}_{nn}_under.txt"
    bare(who, "_" + nn, u)
    p = f"{D_}/Face_{who}_{nn}"
    (LIB.delete_asset(p) if LIB.does_asset_exist(p) else None)
    f_ = LIB.duplicate_asset(mh(who, "Face"), p)
    mould_asset(who, f_, False, u)
    LIB.save_loaded_asset(f_)


PROP = dict(
    slate=((0.052, 0.058, 0.087), 0.92, 0),
    bone=((0.30, 0.272, 0.262), 0.45, 0),
    court_leather=((0.018, 0.017, 0.019), 0.6, 0),
    black_plastic=((0.020, 0.018, 0.0165), 0.55, 0),
    black_leather=((0.020, 0.0178, 0.016), 0.7, 0),
    grey_cloth=((0.05, 0.043, 0.037), 0.9, 0),
    black_cloth=((0.012, 0.011, 0.012), 0.85, 0),
    silver=((0.20, 0.15, 0.10), 0.45, 0),
    gold=((0.75, 0.46, 0.15), 0.35, 0),
    pale_gold=((0.42, 0.28, 0.14), 0.35, 0),
    rose=((0.60, 0.22, 0.18), 0.3, 0),
    glass=((0.8, 0.8, 0.78), 0.08, 0),
    cream=((0.77, 0.54, 0.36), 0.75, 0),
    cream_seam=((0.58, 0.41, 0.28), 0.9, 0),
    white_rubber=((0.68, 0.47, 0.31), 0.85, 0),
    steel_dark=((0.05, 0.045, 0.042), 0.4, 0.6),
    lace=((0.80, 0.62, 0.45), 0.85, 0),
    matt_black=((0.006, 0.0055, 0.006), 0.95, 0),
    black_rubber=((0.014, 0.014, 0.015), 0.65, 0),
    red_felt=((0.42, 0.012, 0.016), 0.95, 0),
    white_fur=((0.82, 0.79, 0.74), 1.0, 0),
    straw=((0.20, 0.10, 0.045), 0.85, 0),
    straw_brown=((0.095, 0.042, 0.024), 0.85, 0),
    straw_dark=((0.050, 0.021, 0.013), 0.9, 0),
    tie=((0.40, 0.215, 0.085), 0.8, 0),
    red_cloth=((0.36, 0.015, 0.02), 0.8, 0),
    white_satin=((0.78, 0.74, 0.72), 0.35, 0),
    yellow_thread=((0.55, 0.34, 0.04), 0.8, 0),
    navy_cloth=((0.014, 0.018, 0.045), 0.85, 0),
    steel=((0.45, 0.45, 0.46), 0.35, 0),
)  # colour, roughness, metal


def prop_material(n):
    p = f"/Game/PortraitFit/M_P_{n}"
    c, r_, m_ = PROP[n]
    M = (
        U.load_asset(p)
        if LIB.does_asset_exist(p)
        else A.create_asset(f"M_P_{n}", "/Game/PortraitFit", U.Material, U.MaterialFactoryNew())
    )
    L.delete_all_material_expressions(M)
    v = L.create_material_expression(M, U.MaterialExpressionConstant3Vector, -300, 0)
    v.set_editor_property("constant", U.LinearColor(*c, 1))
    L.connect_material_property(v, "", U.MaterialProperty.MP_BASE_COLOR)
    for x, k in ((r_, U.MaterialProperty.MP_ROUGHNESS), (m_, U.MaterialProperty.MP_METALLIC)):
        e = L.create_material_expression(M, U.MaterialExpressionConstant, -300, 200)
        e.set_editor_property("r", x)
        L.connect_material_property(e, "", k)
    M.set_editor_property("two_sided", True)
    L.recompile_material(M)
    LIB.save_loaded_asset(M)
    return M


def props_of(who, nn):
    import glob

    return sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{H}/ward/prop_{who}_{nn}_*.fbx"))


def props_in(who, nn):
    """jewellery, shoes and the like (props.py)"""
    for n in props_of(who, nn):
        o = U.FbxImportUI()
        o.import_mesh = True
        o.import_as_skeletal = False
        o.mesh_type_to_import = U.FBXImportType.FBXIT_STATIC_MESH
        o.import_materials = False
        o.import_textures = False
        o.static_mesh_import_data.set_editor_property("combine_meshes", True)
        bring([(f"{H}/ward/{n}.fbx", n)], D_, o)
        g_ = U.load_asset(f"{D_}/{n}")
        for i, x in enumerate(g_.static_materials):
            g_.set_material(i, prop_material(str(x.material_slot_name)))
        LIB.save_loaded_asset(g_)
        say("prop", n, [str(x.material_slot_name) for x in g_.static_materials])


def hang(who, nn):
    """them on her; made in place round the standing pose, then tied to the bone in their name"""
    for n in props_of(who, nn):
        g_ = EE.spawn_actor_from_class(U.StaticMeshActor, U.Vector(0, 0, 0))
        k = g_.static_mesh_component
        k.set_mobility(U.ComponentMobility.MOVABLE)
        k.set_static_mesh(U.load_asset(f"{D_}/{n}"))
        g_.set_actor_label("P_" + n)
        if TALL and n.endswith("_head"):
            c = CAST["lead"].skeletal_mesh_component.get_socket_location("head")
            t = TALL[who]
            g_.set_actor_scale3d(U.Vector(t, t, t))
            g_.set_actor_location(
                c - (c + U.Vector(0, 0, LOW.get(who, 0))) * t, False, False
            )  # grows with her head


def worn(who, nn):
    import glob

    return tuple(
        sorted(os.path.basename(f)[len(who) + 1 : -4] for f in glob.glob(f"{H}/ward/{who}_{nn}_*.fbx"))
    )


def dressed(who, nn, style=None, close=False):
    """Her in one outfit, from the sheet's sides"""
    global BIG, TALL
    BIG = 2
    TALL = HEADS
    try:
        while busy():
            yield 4.0
        yield from cast(
            who,
            ""
            if style == ""
            else style
            or next(
                (x for x in (f"{who}_{nn}", who + "_tall") if LIB.does_asset_exist(f"/Game/Hair/G_{x}_0")),
                who + "_face",
            ),
            worn(who, nn),
            U.load_asset(f"{D_}/Body_{who}_{nn}"),
        )
        comp("Face", CAST["she"]).set_skeletal_mesh_asset(U.load_asset(f"{D_}/Face_{who}_{nn}"))
        wear_skin(who)
        c_ = CAST["lead"].skeletal_mesh_component.get_socket_location("head")
        open(f"{H}/ward/{who}_head.json", "w").write(
            f"[{c_.x},{c_.y},{c_.z + LOW.get(who, 0)},{HEADS[who]},{LOW.get(who, 0)}]"
        )
        (hang(who, nn) if style != "" else None)
        yield 4
        yield from one_by_one(bodies(who, "o" + nn))
    finally:
        BIG = 1
        TALL = None


def mould_asset(who, m, tan=True, under=None):
    A_ = U.GeometryScript_AssetUtils
    lod = U.GeometryScriptMeshReadLOD()
    lod.lod_index = 0
    lod.lod_type = U.GeometryScriptLODType.SOURCE_MODEL
    d = U.DynamicMesh()
    A_.copy_mesh_from_skeletal_mesh(m, d, U.GeometryScriptCopyMeshFromAssetOptions(), lod)
    if under:  # what the top covers behind goes a little inwards
        Q_, L_ = U.GeometryScript_MeshQueries, U.GeometryScript_List
        r = Q_.get_all_vertex_positions(d, False)
        r = next(
            x for x in (r if isinstance(r, tuple) else (r,)) if isinstance(x, U.GeometryScriptVectorList)
        )
        V = L_.convert_vector_list_to_array(r)
        G = {}
        for l in open(under):
            x, y, z = map(float, l.split())
            G.setdefault((round(x), round(y), round(z)), []).append((x, y, z))
        hid = lambda v: (
            v.y > 2.5
            and any(
                (v.x - x) ** 2 + (v.y - y) ** 2 + (v.z - z) ** 2 < 0.02
                for a in (-1, 0, 1)
                for b in (-1, 0, 1)
                for c in (-1, 0, 1)
                for x, y, z in G.get((round(v.x) + a, round(v.y) + b, round(v.z) + c), ())
            )
        )
        h = [hid(v) for v in V]
        U.GeometryScript_MeshEdits.set_all_mesh_vertex_positions(
            d,
            L_.convert_array_to_vector_list(
                [U.Vector(v.x, v.y - 1.2, v.z - 0.5) if k else v for v, k in zip(V, h)]
            ),
        )
        say("tucked", who, sum(h))
    mould(who, d)
    q = U.GeometryScriptCopyMeshToAssetOptions()
    q.enable_recompute_normals = False
    q.enable_recompute_tangents = tan
    q.replace_materials = False
    to = U.GeometryScriptMeshWriteLOD()
    to.lod_index = 0
    A_.copy_mesh_to_skeletal_mesh(d, m, q, to)


def neck_and_face(who):
    """her head as it was, but the yoke of neck and shoulders that belongs to it moulded like the rest"""
    p = f"{D_}/Face_{who}"
    (LIB.delete_asset(p) if LIB.does_asset_exist(p) else None)
    m = LIB.duplicate_asset(mh(who, "Face"), p)
    mould_asset(who, m, False, f"{H}/cloth/{who}_under.txt")
    LIB.save_loaded_asset(m)
    say("face", who, len(m.materials))


def garments(who, slots=None):
    """Brings in what cloth.py and paint_cloth.py made"""
    slots = slots or ("top", "legs", "tee")
    o = U.FbxImportUI()
    o.import_mesh = True
    o.import_as_skeletal = True
    o.mesh_type_to_import = U.FBXImportType.FBXIT_SKELETAL_MESH
    o.skeleton = U.load_asset(mh(who, "Body")).skeleton
    o.import_animations = False
    o.import_materials = False
    o.import_textures = False
    o.create_physics_asset = False
    o.skeletal_mesh_import_data.set_editor_property(
        "normal_import_method", U.FBXNormalImportMethod.FBXNIM_COMPUTE_NORMALS
    )
    for s in slots:
        n = f"{who}_{s}"
        bring([(f"{H}/cloth/{n}.fbx", n)], D_, o)
        m = instance(
            "MI_" + n,
            cloth_material(),
            {
                "Color": texture(f"{H}/cloth/{n}_c.png", f"T_{n}_c"),
                "Normal": texture(f"{H}/cloth/{n}_n.png", f"T_{n}_n", "normal"),
            },
        )
        g_ = U.load_asset(f"{D_}/{n}")
        ms = [x.copy() for x in g_.materials]
        for x in ms:
            x.material_interface = m
        g_.set_editor_property("materials", ms)
        mould_asset(who, g_)
        LIB.save_loaded_asset(g_)


def bare(who, tag="", under=None):
    """Her body without what lies under the clothes (cloth.py lists those points)"""
    p = f"{D_}/Body_{who}{tag}"
    A_, X_, E_, Q_ = (
        U.GeometryScript_AssetUtils,
        U.GeometryScript_MeshSelection,
        U.GeometryScript_MeshEdits,
        U.GeometryScript_MeshQueries,
    )
    if LIB.does_asset_exist(p):
        LIB.delete_asset(p)
    b = LIB.duplicate_asset(mh(who, "Body"), p)
    key = lambda x, y, z: (round(x * 20), round(y * 20), round(z * 20))
    gone = set()
    for l in open(under or f"{H}/cloth/{who}_under.txt"):
        x, y, z = map(float, l.split())
        gone |= {
            (i + a, j + b_, k + d)
            for i, j, k in [key(x, y, z)]
            for a in (-1, 0, 1)
            for b_ in (-1, 0, 1)
            for d in (-1, 0, 1)
        }
    lod = U.GeometryScriptMeshReadLOD()
    lod.lod_index = 0
    lod.lod_type = U.GeometryScriptLODType.SOURCE_MODEL
    d = U.DynamicMesh()
    A_.copy_mesh_from_skeletal_mesh(b, d, U.GeometryScriptCopyMeshFromAssetOptions(), lod)
    r = Q_.get_all_vertex_positions(d, False)
    r = next(x for x in (r if isinstance(r, tuple) else (r,)) if isinstance(x, U.GeometryScriptVectorList))
    V_ = U.GeometryScript_List.convert_vector_list_to_array(r)
    hit = [key(v.x, v.y, v.z) in gone for v in V_]
    mould(who, d)
    ease(who, d)
    r = Q_.get_all_triangle_indices(d, True)
    r = next(x for x in (r if isinstance(r, tuple) else (r,)) if isinstance(x, U.GeometryScriptTriangleList))
    T = U.GeometryScript_List.convert_triangle_list_to_array(r)
    ids = [i for i, t in enumerate(T) if hit[t.x] and hit[t.y] and hit[t.z]]
    r = X_.convert_index_array_to_mesh_selection(d, ids, U.GeometryScriptMeshSelectionType.TRIANGLES)
    sel = r[-1] if isinstance(r, tuple) else r
    n0 = d.get_triangle_count()
    E_.delete_selected_triangles_from_mesh(d, sel)
    q = U.GeometryScriptCopyMeshToAssetOptions()
    q.enable_recompute_normals = False
    q.enable_recompute_tangents = False
    q.replace_materials = False
    to = U.GeometryScriptMeshWriteLOD()
    to.lod_index = 0
    A_.copy_mesh_to_skeletal_mesh(d, b, q, to)
    say("bare", who, "covered points", sum(hit), "triangles", n0, "->", d.get_triangle_count())
    LIB.save_loaded_asset(b)
    return b


HEADS = table("head_scale")
LOW = table("head_low")  # and so much lower on the neck, cm
TALL = None  # HEADS while she is dressed; portraits and the measured shapes are at the size she was made


def lead_class():
    p = D_ + "/BP_Lead"
    if not LIB.does_asset_exist(p):
        f_ = U.BlueprintFactory()
        f_.set_editor_property("parent_class", U.Actor)
        bp = A.create_asset("BP_Lead", D_, U.Blueprint, f_)
        Q = U.get_engine_subsystem(U.SubobjectDataSubsystem)
        h = Q.k2_gather_subobject_data_for_blueprint(bp)[0]
        say(
            "lead",
            Q.add_new_subobject(
                U.AddNewSubobjectParams(
                    parent_handle=h, new_class=U.PoseableMeshComponent, blueprint_context=bp
                )
            )[1],
        )
        U.BlueprintEditorLibrary.compile_blueprint(bp)
        LIB.save_loaded_asset(bp)
    return LIB.load_blueprint_class(p)


SHOD = True  # False: she stands barefoot (the bald figure against the sculpting sheet)


def strike(k, who):
    """arms down at her sides, elbows a little bent, as drawn"""
    WS = U.BoneSpaces.WORLD_SPACE
    clav, down, bend, back, fore, wide, long = POSE[who]
    M_ = U.MathLibrary
    ps = posture(who)
    clav += ps["clav"]
    down += ps.get("down", 0)
    for b, f in (("neck_01", 0.35), ("neck_02", 0.35), ("head", 0.30)):
        p = k.get_bone_location_by_name(b, WS)
        k.set_bone_location_by_name(b, U.Vector(p.x, p.y + f * ps["fwd"], p.z), WS)  # head carried as drawn
    if TALL:
        k.set_bone_scale_by_name("head", U.Vector(*[TALL[who]] * 3), WS)
        k.set_bone_location_by_name(
            "head", k.get_bone_location_by_name("head", WS) - U.Vector(0, 0, LOW.get(who, 0)), WS
        )  # her head as large against her body as on the full-length sheets
    for s in ("l", "r"):
        e, w = (k.get_bone_location_by_name(f"{b}_{s}", WS) for b in ("lowerarm", "hand"))
        sg = 1 if e.x > 0 else -1

        def turn(bone, axis, deg):
            k.set_bone_rotation_by_name(
                bone,
                M_.compose_rotators(
                    k.get_bone_rotation_by_name(bone, WS),
                    M_.rotator_from_axis_and_angle(U.Vector(*axis), deg),
                ),
                WS,
            )

        turn(f"clavicle_{s}", (0, 1, 0), sg * clav)
        p = k.get_bone_location_by_name(f"clavicle_{s}", WS)
        k.set_bone_location_by_name(f"clavicle_{s}", U.Vector(p.x, p.y + 0.8 * ps["shoulder"], p.z), WS)
        p = k.get_bone_location_by_name(f"upperarm_{s}", WS)
        k.set_bone_location_by_name(
            f"upperarm_{s}", U.Vector(p.x + sg * wide, p.y + 0.2 * ps["shoulder"], p.z), WS
        )
        turn(f"upperarm_{s}", (0, 1, 0), sg * (down - clav))
        turn(f"upperarm_{s}", (1, 0, 0), -back)
        turn(f"lowerarm_{s}", (0, 1, 0), -sg * bend)
        turn(f"lowerarm_{s}", (1, 0, 0), -fore)
        import math

        def aim(
            bone, child, to
        ):  # the bone turned until it points that way: across (+ outwards), forwards, up
            a_, b_ = (k.get_bone_location_by_name(f"{q}_{s}", WS) for q in (bone, child))
            c = b_ - a_
            t = U.Vector(sg * to[0], to[1], to[2])
            ax = M_.normal(c.cross(t))
            deg = math.degrees(math.acos(max(-1, min(1, c.dot(t) / (c.length() * t.length())))))
            turn(f"{bone}_{s}", (ax.x, ax.y, ax.z), deg)

        for (up, lo), fw in zip((("upperarm", "lowerarm"), ("lowerarm", "hand")), REACH[who]):
            p, q = (k.get_bone_location_by_name(f"{b}_{s}", WS) for b in (up, lo))
            aim(up, lo, (sg * (q.x - p.x) / abs(q.z - p.z), fw, -1))
        for up, lo in (("upperarm", "lowerarm"), ("lowerarm", "hand")):
            p, q = (k.get_bone_location_by_name(f"{b}_{s}", WS) for b in (up, lo))
            k.set_bone_location_by_name(
                f"{lo}_{s}",
                U.Vector(p.x + (q.x - p.x) * long, p.y + (q.y - p.y) * long, p.z + (q.z - p.z) * long),
                WS,
            )
        if ps.get("stance"):
            turn(f"thigh_{s}", (0, 1, 0), sg * ps["stance"])
            turn(f"foot_{s}", (0, 1, 0), -sg * ps["stance"])  # feet as close together as drawn
        if ps.get("shin"):
            turn(f"calf_{s}", (0, 1, 0), sg * ps["shin"])
            turn(f"foot_{s}", (0, 1, 0), -sg * ps["shin"])  # shins upright from the knee, as drawn
        if ps.get("toe"):
            turn(f"foot_{s}", (0, 0, 1), sg * ps["toe"])  # feet pointing forwards
        if (
            ps.get("lift") and SHOD
        ):  # heels: the ankle stays where it was, the ball of the foot goes down by so much and the toes lie flat, so that the floor is `lift` lower and nothing above it moves
            f_, b_ = (k.get_bone_location_by_name(f"{q}_{s}", WS) for q in ("foot", "ball"))
            r_ = math.hypot(b_.y - f_.y, b_.z - f_.z)
            a0 = math.atan2(b_.z - f_.z, b_.y - f_.y)
            a1 = math.asin(max(-1, (b_.z - f_.z - ps["lift"]) / r_))
            d_ = math.degrees(a1 - a0)
            turn(f"foot_{s}", (1, 0, 0), -d_)
            n_ = k.get_bone_location_by_name(f"ball_{s}", WS)
            (turn(f"foot_{s}", (1, 0, 0), 2 * d_) if n_.z > b_.z else None)
            up_ = 1 if n_.z > b_.z else -1
            turn(f"ball_{s}", (1, 0, 0), -up_ * d_)
            say(
                "lift",
                s,
                round(d_, 1),
                "ball",
                round(b_.z, 1),
                round(k.get_bone_location_by_name(f"ball_{s}", WS).z, 1),
            )
        e, w = (k.get_bone_location_by_name(f"{b}_{s}", WS) for b in ("lowerarm", "hand"))
        ax = M_.normal(w - e)
        a_, b_ = (k.get_bone_location_by_name(f"{q}_01_{s}", WS) for q in ("index", "pinky"))
        c = a_ - b_
        c = c - ax * c.dot(ax)
        t = U.Vector(-sg * 0.25, 1, 0)
        t = t - ax * t.dot(ax)
        roll = math.degrees(math.atan2(c.cross(t).dot(ax), c.dot(t)))
        for b, f in (("lowerarm_twist_02", 0.3), ("lowerarm_twist_01", 0.65), ("hand", 1)):
            turn(f"{b}_{s}", (ax.x, ax.y, ax.z), roll * f)  # back of the hand outwards
        ho_ = ps.get("handout", 0)
        aim(
            "hand", "middle_01", (-0.02 + ho_, 0.10, -1)
        )  # handout: the hand goes on in the line of the forearm
        for i, fg in enumerate(
            ("index", "middle", "ring", "pinky")
        ):  # at rest: together, a little curled towards the thigh
            fan = (0.13, 0.09, 0.05, 0.0)[i] * ps.get("fan", 1)
            cu = (0, 0.05, 0.10, 0.16)[i]
            aim(f"{fg}_01", f"{fg}_02", (-0.26 + ho_ * 0.9 - cu, fan, -1))
            aim(f"{fg}_02", f"{fg}_03", (-0.72 + ho_ * 0.8 - cu - ps.get("curl", 0), fan, -1))
            turn(f"{fg}_03_{s}", (0, 1, 0), sg * ps.get("tips", 32))
        if ps.get("hand"):
            k.set_bone_scale_by_name(
                f"hand_{s}", U.Vector(ps["hand"], *[ps["hand"] * ps.get("handw", 1)] * 2), WS
            )  # her hands as long and as broad (handw) as drawn
        aim("thumb_01", "thumb_02", (-0.45 + ho_, 0.55, -1))
        aim("thumb_02", "thumb_03", (-0.22 + ho_, 0.10, -1))
        say("roll", s, round(roll))
        n = k.get_bone_location_by_name(f"hand_{s}", WS)
        say(
            "arm",
            s,
            "hand from",
            [round(v, 1) for v in w.to_tuple()],
            "to",
            [round(v, 1) for v in n.to_tuple()],
        )


def stand(who, k):
    """Her drawn stance as an animation of one picture, so that body, face and clothes can all follow it. k: the posed mesh"""
    p = f"{D_}/Stand_{who}"
    src = U.load_asset(mh(who, "Body"))
    W_ = {}
    M_ = U.MathLibrary
    if LIB.does_asset_exist(p):
        LIB.delete_asset(p)
    f_ = U.AnimSequenceFactory()
    f_.set_editor_property("target_skeleton", src.skeleton)
    f_.set_editor_property("preview_skeletal_mesh", src)
    q = A.create_asset(f"Stand_{who}", D_, U.AnimSequence, f_)
    C_ = q.get_editor_property("controller") if not hasattr(q, "get_controller") else q.get_controller()
    names = [str(k.get_bone_name(i)) for i in range(k.get_num_bones())]
    W_ = {n: k.get_bone_transform_by_name(n, U.BoneSpaces.WORLD_SPACE) for n in names}
    q.set_editor_property("retarget_source_asset", src)
    C_.open_bracket("stand", False)
    C_.set_frame_rate(U.FrameRate(30, 1), False)
    C_.set_number_of_frames(U.FrameNumber(1), False)
    for n in names:
        up = str(k.get_parent_bone(n))
        t = M_.make_relative_transform(W_[n], W_[up]) if up in W_ else W_[n]
        C_.add_bone_curve(n, False)
        C_.set_bone_track_keys(n, [t.translation] * 2, [t.rotation] * 2, [t.scale3d] * 2, False)
    C_.close_bracket(False)
    LIB.save_loaded_asset(q)
    say("stand", who, len(names), "bones", q.get_play_length())
    return q


def sweep():
    for a in EE.get_all_level_actors():
        if not isinstance(a, (U.RectLight, U.WorldSettings, U.Brush)) and a.get_actor_label() != "Paper":
            EE.destroy_actor(a)
    CAST.clear()


def cast(who, style=None, wear=("top", "legs"), body=None, pose=True, raw=False):
    """Puts her together from the assembled parts"""
    sweep()
    n = ASSET[who.capitalize()]
    a = CAST["she"] = EE.spawn_actor_from_class(
        LIB.load_blueprint_class(f"/Game/MetaHumans/{n}/BP_{n}"), U.Vector(0, 0, 0)
    )
    ld = CAST["lead"] = EE.spawn_actor_from_class(lead_class(), U.Vector(0, 0, 0))
    yield 0.5
    src = U.load_asset(mh(who, "Body"))
    lead = lambda: ld.get_component_by_class(U.PoseableMeshComponent)
    lead().set_skinned_asset_and_update(src)
    lead().set_editor_property("hidden_in_scene_capture", True)
    lead().set_cast_shadow(False)
    yield 0.5
    say("lead mesh", lead().get_skinned_asset(), lead().get_num_bones())
    (strike(lead(), who) if pose else None)
    an = stand(who, lead()) if pose else None
    EE.destroy_actor(ld)
    ld = CAST["lead"] = EE.spawn_actor_from_class(U.SkeletalMeshActor, U.Vector(0, 0, 0))
    lead = lambda: ld.skeletal_mesh_component
    lead().set_skeletal_mesh_asset(src)
    lead().set_editor_property("hidden_in_scene_capture", True)
    lead().set_cast_shadow(False)
    lead().set_update_animation_in_editor(True)
    lead().set_editor_property(
        "visibility_based_anim_tick_option",
        U.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES,
    )
    if an:
        lead().set_animation_mode(U.AnimationMode.ANIMATION_SINGLE_NODE)
        lead().play_animation(an, False)
        lead().set_play_rate(0)
        lead().set_position(0, False)
    yield 0.5  # components are asked for anew each time: an edited property makes the actor build them again
    q = a.get_component_by_class(U.LODSyncComponent)
    (q.set_editor_property("forced_lod", 0) if q else None)
    yield 0.3
    comp("Body", a).set_skeletal_mesh_asset(body or U.load_asset(f"{D_}/Body_{who}"))
    h = comp("Hair", a)
    (h.set_groom_asset(None), h.set_visibility(False)) if h else None
    for x in ("Fuzz", "Eyebrows", "Eyelashes", "Mustache", "Beard"):
        h = comp(x, a)
        (
            h.set_groom_asset(None),
            h.set_visibility(False),
        ) if h else None  # brows are painted, lashes are in her own hair (drawnhair.py); these came loose on the reshaped faces, like wire
    if not raw and LIB.does_asset_exist(f"{D_}/Face_{who}"):
        comp("Face", a).set_skeletal_mesh_asset(U.load_asset(f"{D_}/Face_{who}"))
    for x in ("Body", "Face"):
        comp(x, a).set_leader_pose_component(lead(), True)
    for s in wear:
        g_ = CAST[s] = EE.spawn_actor_from_class(U.SkeletalMeshActor, U.Vector(0, 0, 0))
        g_.skeletal_mesh_component.set_skeletal_mesh_asset(U.load_asset(f"{D_}/{who}_{s}"))
        g_.skeletal_mesh_component.set_leader_pose_component(lead(), True)
    if style != "":
        CAST["hair"] = hair_on(style or who, who)
    say(
        "parts",
        [(x.get_class().get_name(), x.get_name()) for x in a.get_components_by_class(U.PrimitiveComponent)],
    )
    yield 6


def each(*a):
    """a camera set up at once, or, for the big pictures with hair, only when its turn comes: four at a time took the graphics card too long and Unreal died"""
    return lambda: view(*a)


def busy():
    """is another program computing on the graphics card? Dense hair and such work together make Windows reset the card"""
    import subprocess

    try:
        return (
            "python"
            in subprocess.run(
                ["nvidia-smi", "--query-compute-apps=process_name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                creationflags=0x08000000,
                timeout=10,
            ).stdout.lower()
        )
    except Exception:
        return False


def one_by_one(D):
    for d in D:
        while busy():
            yield 4.0
        q = d()
        yield 2.0
        q()
        yield 0.2


def bodies(who, tag="body"):
    """The four views of the body sheet"""
    [
        x.set_actor_scale3d(U.Vector(72, 72, 72))
        for x in EE.get_all_level_actors()
        if x.get_actor_label() == "Paper"
    ]  # wider than the camera is far away
    tall = (
        1420 if tag[0] == "o" and tag != "out" and json.load(open(R + "/posture.json"))[who].get("lift") else 1300
    )  # heels stand below the usual picture: the same scale, more above and beneath; readers cut the middle 1300 out
    way = 1 if table("faces_left")[who] else -1
    D = [
        each(f"{tag}_{who}_{v}", y, 0, (0, 0, 84), 3000, 1.8316, (720 * BIG, tall * BIG))
        for v, y in (
            ("front", 0),
            ("three", 38 * way),
            ("side", 90 * way),
            ("back", 180),
        )
    ]
    return D


def dump_shape(who, only=None):
    """Her body, face and clothes as they stand now (cm), for project.py: points, corners' picture places, triangles, material of each"""
    SU, Q_, UV_ = U.GeometryScript_SceneUtils, U.GeometryScript_MeshQueries, U.GeometryScript_UVs
    os.makedirs(H + "/shape", exist_ok=True)
    parts = dict(
        body=comp("Body", CAST["she"]),
        face=comp("Face", CAST["she"]),
        **{s: CAST[s].skeletal_mesh_component for s in ("top", "legs", "tee") if s in CAST},
    )
    if only:
        parts = {only: parts[only]}
    for n, k in parts.items():
        d = U.DynamicMesh()
        o = U.GeometryScriptCopyMeshFromComponentOptions()
        l_ = U.GeometryScriptMeshReadLOD()
        l_.lod_type = U.GeometryScriptLODType.RENDER_DATA
        l_.lod_index = 0
        fill(o, requested_lod=l_)
        r = SU.copy_mesh_from_component(k, d, o, True)
        pick = lambda r, t: next(x for x in (r if isinstance(r, tuple) else (r,)) if isinstance(x, t))
        V_ = U.GeometryScript_List.convert_vector_list_to_array(
            pick(Q_.get_all_vertex_positions(d, False), U.GeometryScriptVectorList)
        )
        T_ = U.GeometryScript_List.convert_triangle_list_to_array(
            pick(Q_.get_all_triangle_indices(d, False), U.GeometryScriptTriangleList)
        )
        uv = array.array("f")
        nt = len(T_)
        for i in range(nt):
            q = Q_.get_triangle_u_vs(d, 0, i)
            q = [x for x in q if isinstance(x, U.Vector2D)] if isinstance(q, tuple) else q
            uv.extend([v for x in q[:3] for v in (x.x, x.y)])
        M_ = U.GeometryScript_List.convert_index_list_to_array(
            pick(U.GeometryScript_Materials.get_all_triangle_material_i_ds(d), U.GeometryScriptIndexList)
        )
        g = f"{H}/shape/{who}_{n}"
        array.array("f", [x for v in V_ for x in (v.x, v.y, v.z)]).tofile(open(g + "_v.bin", "wb"))
        array.array("i", [x for t in T_ for x in (t.x, t.y, t.z)]).tofile(open(g + "_t.bin", "wb"))
        uv.tofile(open(g + "_uv.bin", "wb"))
        array.array("i", list(M_)).tofile(open(g + "_m.bin", "wb"))
        say(
            "shape",
            who,
            n,
            len(V_),
            nt,
            "z",
            round(min(v.z for v in V_), 1),
            round(max(v.z for v in V_), 1),
            "materials",
            [
                str(k.get_material(i).get_name()) if k.get_material(i) else None
                for i in range(k.get_num_materials())
            ]
            if n in ("face", "body")
            else "",
        )


def skins(who, it):
    """What project.py painted, on her: round it"""
    F_ = "MI_Face_Skin_Baked_LOD1"
    n = ASSET[who.capitalize()]
    mi = lambda q: U.load_asset(f"/Game/MetaHumans/{n}/{q}")
    for part, src in (
        ("body", mi("Body/Materials/MI_Body_Baked")),
        ("face", mi("Face/Materials/" + F_)),
        ("top", None),
        ("legs", None),
    ):
        png = f"{H}/tex/{who}_{part}_r{it}.png"
        if not os.path.exists(png):
            say("no", png)
            continue
        t = texture(png, f"T_{who}_{part}_skin")
        if not src:
            L.set_material_instance_texture_parameter_value(U.load_asset(f"{D_}/MI_{who}_{part}"), "Color", t)
            L.update_material_instance(U.load_asset(f"{D_}/MI_{who}_{part}"))
            continue
        names = [str(x) for x in L.get_texture_parameter_names(src)]
        pr = [
            x
            for x in names
            if (
                "basecolor" in x.lower().replace(" ", "") or x.lower().endswith("_bc") or "color" in x.lower()
            )
        ]
        say("params", part, names) if it == 1 else None
        m = instance(f"MI_{who}_{part}_skin", src, {})
        old = f"T_{'Body' if part == 'body' else 'Head_LOD1'}_BC"
        for x in names:
            q = L.get_material_instance_texture_parameter_value(src, x)
            if q and q.get_name() == old:
                L.set_material_instance_texture_parameter_value(m, x, t)
                say("painted", part, x) if it == 1 else None
            for z_, kind in (("N", "normal"), ("SRMF", "mask")):
                if (
                    q
                    and q.get_name() == f"T_{'Body' if part == 'body' else 'Head_LOD1'}_{z_}"
                    and os.path.exists(f"{H}/tex/{who}_{part}_{z_}.png")
                ):
                    t2 = texture(f"{H}/tex/{who}_{part}_{z_}.png", f"T_{who}_{part}_{z_}", kind)
                    L.set_material_instance_texture_parameter_value(m, x, t2)
        [L.set_material_instance_scalar_parameter_value(m, k_, v_) for k_, v_ in SOFT.items()]
        L.update_material_instance(m)
        LIB.save_loaded_asset(m)


# iris: width (cornea size), colour multiplied; white of the eye multiplied
EYES = table("eyes")


def plain(who):
    """clothes back to their own colour, before project.py's first round"""
    for x in ("top", "legs"):
        m = U.load_asset(f"{D_}/MI_{who}_{x}")
        L.set_material_instance_texture_parameter_value(m, "Color", U.load_asset(f"{D_}/T_{who}_{x}_c"))
        L.update_material_instance(m)


def eyes_on(who, k):
    size, tint, white = EYES[who]
    n = ASSET[who.capitalize()]
    for i in range(k.get_num_materials()):
        m = k.get_material(i)
        nm = m.get_name() if m else ""
        for sd in "LR":
            if nm not in (f"MI_Eye{sd}_Baked", f"MI_{who}_eye{sd}"):
                continue
            q = instance(
                f"MI_{who}_eye{sd}", U.load_asset(f"/Game/MetaHumans/{n}/Face/Materials/MI_Eye{sd}_Baked"), {}
            )
            for a_, v in {
                "Cornea Size": size,
                "IoR": 1.22,
                "Cornea Roughness": 0.10,
                "Caustics Compensation Basecolor Multiply": 1.0,
                "Pupil Dilation": 1.0,
            }.items():
                L.set_material_instance_scalar_parameter_value(q, a_, v)
            [
                L.set_material_instance_texture_parameter_value(
                    q, pn, texture(f"{H}/tex/{who}_{f_}{sd}.png", f"T_{who}_{f_}{sd}")
                )
                for pn, f_ in (("Iris Basecolor Baked", "iris"), ("Sclera Basecolor Baked", "sclera"))
            ]
            L.update_material_instance(q)
            LIB.save_loaded_asset(q)
            k.set_material(i, q)


SOFT = {
    "Scatter Distance Global Multiply Post-Bake": 0.06,
    "Specular Global Multiply Post-Bake": 0.1,
}  # little light under and off the skin: shine lays grey over black liner, brows and ink; the drawn highlights are in the paint


def glint():
    """one small light in her eyes, as drawn: only the key light leaves a reflection"""
    for a in EE.get_all_level_actors():
        if isinstance(a, U.RectLight):
            k = a.get_component_by_class(U.RectLightComponent)
            k.set_editor_property(
                "specular_scale",
                0.5 if a.get_actor_location().z > 255 and a.get_actor_location().y > 0 else 0.0,
            )


def wear_skin(who):
    glint()
    a = CAST["she"]
    eyes_on(who, comp("Face", a))
    for part, k in (("body", comp("Body", a)), ("face", comp("Face", a))):
        p = f"{D_}/MI_{who}_{part}_skin"
        if not LIB.does_asset_exist(p):
            continue
        for i in range(k.get_num_materials()):
            m = k.get_material(i)
            if m and (
                part == "body"
                or "LOD1" in m.get_name()
                or "LOD1"
                in str(
                    m.get_editor_property("parent").get_name() if isinstance(m, U.MaterialInstance) else ""
                )
            ):
                k.set_material(i, U.load_asset(p))
    e = comp("Eyebrows", a)
    e.set_visibility(False) if e else None  # hers are painted, as drawn


def portraits(
    who, tag="port", wide=False
):  # wide: room for her hair; the colour rounds need the drawings' own frame
    import json

    V = (
        json.load(open(f"{H}/views_{who}.json"))
        if os.path.exists(f"{H}/views_{who}.json")
        else {
            v: [x * (1 if table("faces_left")[who] else -1), 0]
            for v, x in (("front", 0), ("three", 32), ("side", 90))
        }
    )
    z = json.load(open(f"{H}/fit_{who}.json"))["handles"]["64"][2]
    if wide and 4 < V["front"][1] < 9:
        V["front"][1] = 4  # as in hairviews.py
    if not wide or globals().get("NOHAIR"):
        V.update(
            sideb=[-V["side"][0], V["side"][1]], threeb=[-V["three"][0], V["three"][1]]
        )  # the other side: its own light, for project.py and facepaint.py
    return [
        each(
            f"{tag}_{who}_{v}",
            y,
            p,
            (0, (0 if v[:4] == "side" else 1) + posture(who)["fwd"], z - (1 if wide else 1.5)),
            300,
            7.5 if wide else 7.0,
            1200 * BIG,
        )
        for v, (y, p) in V.items()
    ]


def finished(who):
    global BIG
    BIG = 2  # twice the size, for clean strands; big.py brings them down
    try:
        yield from finished_(who)
    finally:
        BIG = 1


BIG = 1


def finished_(who):
    """Everything on, all her pictures"""
    while busy():
        yield 4.0
    nn = "90" if globals().get("NOHAIR") else table("portrait_wears")[who]
    yield from cast(
        who,
        "" if globals().get("NOHAIR") else who + "_face",
        worn(who, nn),
        U.load_asset(f"{D_}/Body_{who}_{nn}"),
    )
    comp("Face", CAST["she"]).set_skeletal_mesh_asset(U.load_asset(f"{D_}/Face_{who}_{nn}"))
    wear_skin(who)
    nn != "90" and hang(who, nn)
    yield 3  # the portraits have crew-neck tops
    yield 2
    yield from one_by_one(portraits(who, wide=True))

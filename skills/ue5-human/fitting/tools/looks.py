"""Skin, eyes, makeup, brows and lashes of the subjects, read off their portrait sheets. Colours are given as they look (sRGB 0-255). Used by live steps through dress_face()."""

ASSET = table("asset")  # the subjects and their MetaHuman characters


def lin(r, g, b):
    return tuple(((v / 255 + 0.055) / 1.055) ** 2.4 if v > 10 else v / 255 / 12.92 for v in (r, g, b))


LOOK = table("look")


def dress_face(who):
    w = LOOK[who.lower()]
    G = lambda t, **k: fill(getattr(U, "MetaHumanCharacter" + t)(), **k)
    col = lambda t: U.LinearColor(*lin(*t), 1)
    body = U.load_asset(OPT + "Presets/Vivian").skin_settings.skin.body_texture_index
    acc = {
        k: G(
            "AccentRegionProperties",
            redness=v,
            saturation=0.52,
            lightness=0.46 if k == "under_eye" and v > 0.6 else 0.5,
        )
        for k, v in w["red"].items()
    }
    tryit(
        "skin",
        lambda: S.commit_skin_settings(
            c,
            G(
                "SkinSettings",
                skin=G(
                    "SkinProperties",
                    u=w["tone"][0],
                    v=w["tone"][1],
                    face_texture_index=w["index"],
                    body_texture_index=body,
                    show_top_underwear=True,
                    roughness=1.0,
                ),
                freckles=G(
                    "FrecklesProperties",
                    density=w["freckles"][0],
                    strength=w["freckles"][1],
                    saturation=0.55,
                    tone_shift=0.6,
                    mask=U.MetaHumanCharacterFrecklesMask.TYPE2,
                ),
                accents=G("AccentRegions", **acc),
            ),
        ),
    )
    a, b, e, d = w["iris"]
    eye = G(
        "EyeProperties",
        iris=G(
            "EyeIrisProperties",
            pattern=U.MetaHumanCharacterEyesIrisPattern.IRIS004,
            primary_color_u=a,
            primary_color_v=b,
            secondary_color_u=e,
            secondary_color_v=d,
            color_blend=0.55,
            global_saturation=w["vivid"],
        ),
    )
    tryit("eyes", lambda: S.commit_eyes_settings(c, G("EyesSettings", eye_left=eye, eye_right=eye)))
    (et, ec, eo), (lt, lc, lo), (bt, bc, bo) = w["eyes"], w["lips"], w["blush"]
    tryit(
        "makeup",
        lambda: S.commit_makeup_settings(
            c,
            G(
                "MakeupSettings",
                eyes=G(
                    "EyeMakeupProperties",
                    type=getattr(U.MetaHumanCharacterEyeMakeupType, et),
                    primary_color=col(ec),
                    opacity=eo,
                ),
                lips=G(
                    "LipsMakeupProperties",
                    type=getattr(U.MetaHumanCharacterLipsMakeupType, lt),
                    color=col(lc),
                    opacity=lo,
                    roughness=0.55,
                ),
                blush=G(
                    "BlushMakeupProperties",
                    type=getattr(U.MetaHumanCharacterBlushMakeupType, bt),
                    color=col(bc),
                    intensity=bo,
                ),
            ),
        ),
    )
    for slot, n in (("Eyebrows", w["brows"]), ("Eyelashes", w["lashes"])):
        tryit("groom " + slot, lambda: groom(slot, n))
    S.assemble_for_preview(character=c)
    yield 3
    params(
        {"Eyebrows": {"Melanin": w["browcol"][0], "Redness": w["browcol"][1]}, "Eyelashes": {"Melanin": 0.98}}
    )
    yield 1
    respawn()
    yield 7


def portrait(who, tag="face"):
    """Three pictures from where her portrait sheet looks"""
    import json

    n = who.lower()
    V = (
        json.load(open(f"{H}/views_{n}.json"))
        if os.path.exists(f"{H}/views_{n}.json")
        else {
            v: [x * (1 if table("faces_left")[n] else -1), 0]
            for v, x in (("front", 0), ("three", 32), ("side", 90))
        }
    )
    z = S.get_face_landmarks(c)[64].z
    D = []
    for v, (y, p) in V.items():
        D.append(view(f"{tag}_{n}_{v}", y, p, (0, 0 if v == "side" else 1, z - 1.5), 300, 7.0, 1200))
        yield 0.1
    yield 5
    [d() for d in D]
    yield 0.3

"""moves.py: a dressed character put into test poses, to find cloth that is pierced, joints that pinch and hair or props that stay behind. Run after final.py: `yield from moving(who, nn)`; pictures m<nn>_<who>_<pose>_<view>.png.
Each pose starts from the drawn stance. (bones, axis, degrees): about x a limb swings forwards (+), about y outwards (+), about z it turns (pairs: outwards +)."""

MOVES = dict(
    stride=[
        ("thigh_l", "x", 30),
        ("calf_l", "x", -12),
        ("thigh_r", "x", -20),
        ("calf_r", "x", -28),
        ("foot_r", "x", -14),
        ("upperarm_l", "x", -25),
        ("lowerarm_l", "x", 18),
        ("upperarm_r", "x", 30),
        ("lowerarm_r", "x", 25),
    ],
    squat=[
        ("pelvis", "x", -22),
        ("thigh_*", "x", 112),
        ("thigh_*", "y", 10),
        ("calf_*", "x", -112),
        ("foot_*", "x", 22),
        ("upperarm_*", "x", 85),
        ("lowerarm_*", "x", 12),
    ],
    sumo=[
        ("pelvis", "x", -14),
        ("thigh_*", "x", 82),
        ("calf_*", "x", -68),
        ("thigh_*", "z", 52),
        ("upperarm_*", "x", 60),
        ("lowerarm_*", "x", 30),
    ],
    up=[("clavicle_*", "y", 22), ("upperarm_*", "y", 118), ("lowerarm_*", "y", 8)],
    reach=[("clavicle_*", "x", 4), ("upperarm_*", "x", 88)],
    twist=[
        ("spine_02", "z", 10),
        ("spine_03", "z", 12),
        ("spine_04", "z", 10),
        ("neck_01", "z", 14),
        ("head", "z", 26),
        ("upperarm_l", "y", 35),
        ("lowerarm_r", "x", 80),
    ],
    bend=[
        ("pelvis", "x", -28),
        ("spine_02", "x", -14),
        ("spine_03", "x", -14),
        ("thigh_*", "x", 28),
        ("neck_01", "x", 18),
        ("head", "x", 14),
        ("upperarm_*", "x", 30),
    ],
)
MOVE = None
stand_still = strike


def strike(k, who):
    stand_still(k, who)
    if not MOVE:
        return
    WS = U.BoneSpaces.WORLD_SPACE
    M_ = U.MathLibrary
    low = lambda: min(k.get_bone_location_by_name(f"{b}_{s}", WS).z for b in ("foot", "ball") for s in "lr")
    z0 = low()
    for b, ax, deg in MOVES[MOVE]:
        for n in [b[:-1] + s for s in "lr"] if b.endswith("*") else [b]:
            sg = 1 if k.get_bone_location_by_name(n, WS).x > 0 else -1
            a = dict(x=(1, 0, 0), y=(0, 1, 0), z=(0, 0, 1))[ax]
            k.set_bone_rotation_by_name(
                n,
                M_.compose_rotators(
                    k.get_bone_rotation_by_name(n, WS),
                    M_.rotator_from_axis_and_angle(
                        U.Vector(*a), -sg * deg if ax == "y" or (ax == "z" and b[-1] == "*") else deg
                    ),
                ),
                WS,
            )
    p = k.get_bone_location_by_name("pelvis", WS)
    k.set_bone_location_by_name("pelvis", U.Vector(p.x, p.y, p.z + z0 - low()), WS)
    say(
        "pose",
        MOVE,
        "pelvis lowered",
        round(low() - z0, 1),
        "feet",
        [round(k.get_bone_location_by_name(f"foot_{s}", WS).z, 1) for s in "lr"],
    )


REST = {}


def bone_at(b):
    return CAST["lead"].skeletal_mesh_component.get_socket_transform(b)


def follow():
    """hair and props were made in place round the drawn stance: each carried along by its bone (hair: the head; a prop: the bone its name ends in)"""
    M_ = U.MathLibrary
    for a in EE.get_all_level_actors():
        l = a.get_actor_label()
        b = (
            "head"
            if isinstance(a, U.GroomActor) or l in ("Claw", "Plug") or l.endswith("_hair")
            else next((x for x in REST if l.startswith("P_") and l.endswith("_" + x)), None)
        )
        if b:
            a.set_actor_transform(
                M_.compose_transforms(
                    M_.make_relative_transform(a.get_actor_transform(), REST[b]), bone_at(b)
                ),
                False,
                False,
            )
        elif l.startswith("P_"):
            say("no bone for", l)


def moving(who, nn, poses=None, hair=None):
    global MOVE, TALL
    TALL = HEADS
    try:
        MOVE = None
        yield from cast(who, "", (), U.load_asset(f"{D_}/Body_{who}_{nn}"))
        yield 1
        lead = CAST["lead"].skeletal_mesh_component
        REST.update(
            {str(lead.get_bone_name(i)): bone_at(lead.get_bone_name(i)) for i in range(lead.get_num_bones())}
        )
        for MOVE in poses or MOVES:
            yield from cast(
                who, "" if hair is None else hair, worn(who, nn), U.load_asset(f"{D_}/Body_{who}_{nn}")
            )
            comp("Face", CAST["she"]).set_skeletal_mesh_asset(U.load_asset(f"{D_}/Face_{who}_{nn}"))
            wear_skin(who)
            (hang(who, nn) if hair is not None else None)
            follow()
            yield 3
            [
                x.set_actor_scale3d(U.Vector(72, 72, 72))
                for x in EE.get_all_level_actors()
                if x.get_actor_label() == "Paper"
            ]
            for v, y in (("three", -38), ("back", 145)):
                yield from one_by_one(
                    [
                        lambda v=v, y=y: view(
                            f"m{nn}_{who}_{MOVE}_{v}", y, 0, (0, 0, 98), 3000, 4.2, (1100, 1100)
                        )
                    ]
                )
    finally:
        MOVE = None
        TALL = None

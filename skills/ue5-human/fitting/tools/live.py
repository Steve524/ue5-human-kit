"""Run a fitting step in a private Unreal project."""

import array, ast, glob, os, time, traceback, unreal

R = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
H = os.environ["FIT_WORK"].replace("\\", "/")
f = open(H + "/live.txt", "w", encoding="utf8")
U = unreal
S = U.get_editor_subsystem(U.MetaHumanCharacterEditorSubsystem)
LIB = U.EditorAssetLibrary
L = U.MaterialEditingLibrary
A = U.AssetToolsHelpers.get_asset_tools()
OPT = "/MetaHumanCharacter/Optional/"
c = None
ACT = None
EE = None
FACES = {}
import sys, json


sys.path.insert(0, R)
from roster import table

subject = os.environ["FIT_ID"]
ASSET = table("asset")
exec(open(R + "/looks.py", encoding="utf8").read())


def say(*a):
    f.write(time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a) + "\n")
    f.flush()


def fill(o, **k):
    for a, v in k.items():
        try:
            o.set_editor_property(a, v)
        except Exception as e:
            say("no", type(o).__name__, a, str(e)[:120])
    return o


def tryit(name, fn):
    try:
        r = fn()
        say("ok", name, r if r is not None else "")
        return r
    except Exception:
        say("FAIL", name, traceback.format_exc()[-700:])
        raise


for node in ast.parse(open(R + "/studio.py", encoding="utf8").read()).body:
    exec(compile(ast.Module([node], []), "studio", "exec"), globals())


def comp(n, a=None):
    return next(
        (k for k in (a or ACT).get_components_by_class(U.PrimitiveComponent) if k.get_name() == n), None
    )


def both(d, k=1.0):
    o = {}
    for (l, r), (x, y, z) in d.items() if isinstance(d, dict) else d:
        o[l] = (0 if l == r else -x * k, y * k, z * k)
        if l != r:
            o[r] = (x * k, y * k, z * k)
    return o


def move_face(mv):
    ids = list(mv)
    S.translate_face_landmarks(c, ids, [U.Vector(*mv[i]) for i in ids])
    S.commit_face_state(c)


def land(mv, rounds=14):
    """Creator carries out about a quarter of a move, so it is repeated until each landmark has gone the whole way"""
    P = lambda: S.get_face_landmarks(c)
    a = P()
    goal = {i: (a[i].x + d[0], a[i].y + d[1], a[i].z + d[2]) for i, d in mv.items()}
    for k in range(rounds):
        p = P()
        left = {i: (g[0] - p[i].x, g[1] - p[i].y, g[2] - p[i].z) for i, g in goal.items()}
        far = max(max(map(abs, v)) for v in left.values())
        if far < 0.03:
            break
        move_face(left)
    worst = sorted(((round(max(map(abs, v)), 2), i) for i, v in left.items()), reverse=True)[:6]
    say("landed after", k, "still off", worst)


def mix(w):
    for n in w:
        if n not in FACES:
            q = U.load_asset(f"{OPT}Presets/{n}")
            if S.try_add_object_to_edit(q):
                FACES[n] = list(S.get_face_model_coefficients(q))
                S.remove_object_to_edit(q)
    return [sum(w[n] * FACES[n][i] for n in w) for i in range(len(FACES[next(iter(w))]))]


def setbody(want):
    out = []
    for b in S.get_body_constraints(c):
        n = str(b.name).lower()
        if n in want:
            b.is_active = True
            b.target_measurement = want[n]
        out.append(b)
    S.set_body_constraints(c, out)
    S.commit_body_state(c)


def shape(path):
    a = array.array("f")
    n = os.path.getsize(path) // 4
    a.fromfile(open(path, "rb"), n)
    return tryit(
        "set mesh",
        lambda: S.set_body_mesh(c, [U.Vector3f(a[i], a[i + 1], a[i + 2]) for i in range(0, n, 3)], True),
    )


def fit_head():
    tryit("fit head", lambda: S.fit_face_state_from_body_with_eyes_teeth_template(c, None, None, None, False))
    S.commit_face_state(c)


def params(want):
    inst = S.get_preview_collection(c).default_instance
    for t in inst.get_slot_selection_data():
        w = want.get(str(t.selection.slot_name), {})
        for q in (
            inst.get_instance_parameters(
                item_path=U.MetaHumanPaletteItemPath(item_key=t.selection.selected_item)
            )
            if w
            else ()
        ):
            x = w.get(str(q.name))
            if x is None:
                continue
            if isinstance(x, bool):
                q.set_bool(value=x)
            elif isinstance(x, float):
                q.set_float(value=x)
            else:
                q.set_color(value=U.LinearColor(*x, 1))
    S.on_edit_preview_collection(c)


def groom(slot, name):
    col = S.get_preview_collection(c)
    folder = {"Hair": "Hair", "Eyebrows": "Eyebrows", "Eyelashes": "Eyelashes"}[slot]
    k = col.try_add_item_from_wardrobe_item(
        slot, U.load_asset(f"{OPT}Grooms/Bindings/{folder}/WI_{folder}_{name}")
    )
    col.default_instance.set_single_slot_selection(slot, k)


def respawn():
    global ACT
    try:
        EE.destroy_actor(ACT) if ACT else None
    except TypeError:
        pass  # gone with the character's editing
    ACT = S.spawn_meta_human_actor(c)


def picture(tag, at, look, fov, size=900):
    return shoot(EE, tag, at, look, fov, size)


def pictures(tag, which="face body"):
    h = next((x for x in [S.get_face_landmarks(c)] if x), None)
    z = h[64].z if h else 156
    V = []
    if "face" in which:
        V += [
            ("front", (0, 88, z), (0, 0, z - 3), 26),
            ("three", (52, 74, z + 1), (0, 0, z - 3), 26),
            ("side", (92, 6, z + 1), (0, 0, z - 3), 26),
        ]
    if "body" in which:  # never a body picture without the base layer
        q = c.skin_settings.copy()
        if not q.skin.show_top_underwear:
            q.skin.show_top_underwear = True
            S.commit_skin_settings(c, q)
            yield 2
        V += [
            ("full", (0, 520, 100), (0, 0, 84), 20),
            ("fside", (520, 0, 100), (0, 0, 84), 20),
            ("fback", (170, -330, 110), (0, 0, 84), 27),
        ]
    for n, a, l, fo in V:
        d = picture(f"{tag}_{n}", a, l, fo)
        yield 4
        d()


def view(tag, yaw, pitch=0, at=(0, 2, 151), dist=300, fov=8.6, size=900):
    """A long lens round a point of her: yaw 0 from the front, + from her left"""
    import math

    a, p = math.radians(yaw), math.radians(pitch)
    q = (
        at[0] + dist * math.sin(a) * math.cos(p),
        at[1] + dist * math.cos(a) * math.cos(p),
        at[2] + dist * math.sin(p),
    )
    return shoot(EE, tag, q, at, fov, size)


def verts():
    b_, f_ = comp("Body").get_skeletal_mesh_asset(), comp("Face").get_skeletal_mesh_asset()
    r = S.get_mesh_for_body_conforming_from_template(c, b_, f_, False)
    return list(r[1] if isinstance(r, tuple) else r)


def bald():
    S.get_preview_collection(c).default_instance.set_single_slot_selection(
        "Hair", U.MetaHumanPaletteItemKey()
    )
    S.assemble_for_preview(character=c)


def liken(who, rounds=6, fresh=True, opts=None):
    """Her face solved against her portrait sheet (solve.py): pictures, landmarks, new numbers for Creator's face model, again. Hair off. Ends in face_<who>.json."""
    import json, subprocess

    n = who.lower()
    side = 1 if table("faces_left")[n] else -1
    V = {"front": [0, 0], "three": [32 * side, 0], "side": [90 * side, 0]}
    keep = f"{H}/face_{n}.json"
    if not fresh and os.path.exists(f"{H}/views_{n}.json"):
        V = json.load(open(f"{H}/views_{n}.json"))
    S.set_face_model_coefficients(
        c,
        json.load(open(keep))
        if not fresh and os.path.exists(keep)
        else json.load(open(H + "/base_coef.json")),
    )
    S.commit_face_state(c)
    yield 1
    for k in range(rounds + 1):
        P = S.get_face_landmarks(c)
        at = (0, 2, P[64].z + 0.5)
        D = []
        cams = {v: dict(yaw=y, pitch=p, at=at, dist=300, fov=5.6, size=1000) for v, (y, p) in V.items()}
        for v, q in cams.items():
            D.append(view(f"fit_{n}_{v}", q["yaw"], q["pitch"], at, q["dist"], q["fov"], q["size"]))
            yield 0.1
        yield 2.5
        [d() for d in D]
        yield 0.2
        array.array("f", [x for p in verts()[:24049] for x in (p.x, p.y, p.z)]).tofile(
            open(f"{H}/fit_{n}_verts.bin", "wb")
        )
        json.dump(
            dict(
                views=cams,
                coef=list(S.get_face_model_coefficients(c)),
                handles={i: (l.x, l.y, l.z) for i, l in enumerate(P)},
            ),
            open(f"{H}/fit_{n}.json", "w"),
        )
        yield from offline("solve.py", n, str(k), json.dumps(opts or {}))
        if k == rounds:
            break
        q = json.load(open(f"{H}/fit_{n}_coef.json"))
        S.set_face_model_coefficients(c, q["coef"])
        S.commit_face_state(c)
        json.dump(q["coef"], open(keep, "w"))
        if k < 4:
            V["front"][1] += max(-8, min(8, 0.7 * q["turn"].get("front", (0, 0))[1] * CAM[1]))
            V["three"][0] += max(-10, min(10, 0.7 * q["turn"].get("three", (0, 0))[0] * CAM[0]))
            V["three"][1] += max(-8, min(8, 0.7 * q["turn"].get("three", (0, 0))[1] * CAM[1]))
        yield 0.3
    json.dump(V, open(f"{H}/views_{n}.json", "w"))
    LIB.save_loaded_asset(c)


CAM = (1, 1)


def edit(who):
    global c
    say("WHO", who)
    if c and c.get_name() != who and S.is_object_added_for_editing(c):
        LIB.save_loaded_asset(c)
        S.remove_object_to_edit(c)
    c = U.load_asset("/Game/" + who)
    if c is None:
        raise RuntimeError(f"Create a working copy of the Creator asset at /Game/{who}")
    if not S.is_object_added_for_editing(c):
        say("editing", S.try_add_object_to_edit(c))


def tick(dt):
    if time.time() < st["t"]:
        return
    st["t"] = time.time() + 0.5
    try:
        if st["g"] is None:
            for p in [R + "/steps/" + os.environ["FIT_STEP"] + ".py"]:
                if p in st["done"]:
                    continue
                st["done"].add(p)
                n = os.path.basename(p)[:-3]
                say("RUN", n)
                st["n"] = n
                ns = globals()
                ns.pop("steps", None)
                exec(compile(open(p, encoding="utf-8").read(), p, "exec"), ns)
                st["g"] = ns["steps"]() if "steps" in ns else iter(())
                break
        if st["g"] is not None:
            st["t"] = time.time() + (next(st["g"]) or 0)
    except StopIteration:
        say("DONE", st["n"])
        st["g"] = None
        if st["n"] != "start":
            U.SystemLibrary.quit_editor()
    except Exception:
        say(traceback.format_exc())
        say("BROKE", st["n"])
        st["g"] = None
        U.SystemLibrary.quit_editor()


def start():
    global EE
    p = U.load_object(None, "/Script/UnrealEd.Default__EditorPerformanceSettings")
    p.set_editor_property("bThrottleCPUWhenNotForeground", False)
    U.SystemLibrary.execute_console_command(None, "r.TextureStreaming 0")
    EE = studio()
    yield 3
    say("READY")


st = {"t": time.time() + 8, "g": start(), "done": set(), "n": "start"}
st["h"] = U.register_slate_post_tick_callback(tick)


def offline(script, *args):
    import subprocess
    path = H + "/" + script + ".log"
    with open(path, "w", encoding="utf8") as log:
        job = subprocess.Popen([os.environ["FIT_PYTHON"], R + "/" + script, H, *args],
                               cwd=H, stdout=log, stderr=subprocess.STDOUT, creationflags=0x08000000)
        while job.poll() is None:
            yield 0.5
    with open(path, encoding="utf8", errors="replace") as log:
        say(script, log.read()[-1600:])
    if job.returncode:
        raise RuntimeError(f"{script} failed. See {path}")

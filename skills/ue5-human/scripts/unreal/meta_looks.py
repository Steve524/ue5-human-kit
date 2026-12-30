"""What a MetaHuman looks like, from a few plain values in the person file. Everything may be left out; what is left out stays the preset's, but for hair, beard and moustache: without them the person has none.

face = dict(mix=dict(Vivian=.4), nose_width=2, chin_length=-3, uneven=.5)
    mix     other presets of Epic's, and how much of each one's face to take: 0 none, 1 all. This changes a face most
    uneven  how unlike the two sides are, 0 to 1: brow, nose, mouth and jaw shift by about a millimetre. Below 0 the other way round
    The rest is in millimetres, on both sides alike, and 0 is the face as it was. 1 to 3 is a different person, past 6 a caricature:
    nose_length  nose_width  nose_out  nose_bridge     longer, wider, further out, higher bridge
    jaw_width  jowls  chin_length  chin_width  chin_out  double_chin
    cheeks  cheekbones                                 fuller, wider
    brow_height  brow_out  forehead  head_width  neck_width
    eye_open  eye_width  eyes_apart  eye_tilt  lids    lids: how far the fold hangs down; eye_tilt: outer corners up
    lips  mouth_width  mouth_height  smile             fuller, wider, higher, corners up
    ears                                               standing off
skin = dict(tone=.3, red=.6, wrinkles=.5, stubble=0, marks=.5, freckles=.2, flush=.3, shine=.4, makeup=0, texture=58)
    tone 0 pale to 1 dark; red 0 cool to 1 warm. wrinkles, stubble, marks: 0 none, .5 some, 1 many: they choose one of Epic's scanned skins,
    or name it yourself with texture (0 to 152). There is no age as such: wrinkles=1, and a mix of Walter, Bruce or Lani, who are old in shape too. flush: redder nose, cheeks and ears. makeup: how much of the preset's stays; none if left out
eyes = dict(warm=.9, light=.2, iris=3, pupil=.5, veins=.5)
    warm 0 blue or grey to 1 brown; light 0 dark to 1 pale; iris 1 to 9: its pattern; pupil 0 small to 1 wide; veins in the white
hair = dict(style="Hair_S_Casual", melanin=.6, redness=.3, white=.4, rough=.4, beard=..., moustache=..., brows=..., lashes=...)
    melanin 0 white-blond, .3 blond, .6 brown, 1 black; redness 0 ash to 1 copper; white: how much of it is grey
    beard and the like: a name, and it takes the head's colour, or a dict(style=..., melanin=...) of its own
body = dict(gender=0, age=.5, muscle=.5, weight=.5, height=168)    0 to 1 as everywhere in the kit; height in centimetres

look() does face, body, skin and eyes, and dye() the hair, both on a character that is open for changes. colour() is for hair on a person already assembled.
Without Unreal this file still loads, for EXAMPLES.
"""
import glob
import json
import os

EXAMPLES = dict(
    face=dict(mix=dict(Vivian=.4), uneven=.5, nose_length=2., nose_width=2., nose_out=1., nose_bridge=1., jaw_width=2., jowls=2., chin_length=2., chin_width=2., chin_out=2., double_chin=3.,
              cheeks=2., cheekbones=2., brow_height=1., brow_out=1., forehead=2., head_width=2., neck_width=3., eye_open=.5, eye_width=1., eyes_apart=1., eye_tilt=1., lids=1.,
              lips=1., mouth_width=2., mouth_height=1., smile=1., ears=2.),
    skin=dict(tone=.3, red=.6, wrinkles=.5, stubble=0., marks=.5, freckles=.2, flush=.3, shine=.4, makeup=0., texture=58),
    eyes=dict(warm=.9, light=.2, iris=3, pupil=.5, veins=.5),
    hair=dict(style="Hair_M_BobStraight", melanin=.5, redness=.5, white=.2, rough=.3),
)

# Epic's landmarks: where each lies from the tip of the nose, in centimetres: aside, forward, up. Measured on the 29 presets. Their numbers differ
# from preset to preset, so they are found by place. The other side's are these mirrored.
PLACES = dict(
    nose=(0, 0, 0), under_nose=(0, -1.26, -1.14), bridge=(0, -1.57, 2.52), between_brows=(0, -2, 5.36), forehead=(0, -2.67, 8.95), crown=(0, -11.66, 14.83),
    upper_lip=(0, -.99, -2.6), seam=(0, -1.68, -3.53), lower_lip=(0, -1.39, -4.44), chin=(0, -2.15, -7.01), under_chin=(0, -7.82, -8.45), throat=(0, -8.82, -12.22),
    back=(0, -21.79, 7.6), nape=(0, -19.82, -.22), low_nape=(0, -18.62, -6.6),
    wing=(1.93, -1.82, -.32), bridge_side=(.94, -2.88, 3.35), inner_corner=(1.72, -3.5, 3.26), upper_in=(2.66, -2.94, 4.35), upper_lid=(3.36, -2.93, 4.24), lower_lid=(3.37, -3.12, 3.01),
    outer_corner=(4.76, -4.16, 3.6), fold=(4.15, -3.14, 4.38), under_eye=(2.44, -2.9, 1.21), brow_in=(1.32, -2.03, 5.6), brow=(3.9, -2.77, 5.92), brow_out=(5.74, -4.62, 5.22),
    forehead_side=(4.78, -4.5, 8.26), temple=(6.82, -7.34, 5.9), head_side=(7.76, -12.45, 8.7), behind=(6.8, -17.87, 6.56),
    cheekbone=(5.72, -4.41, .87), cheekbone_side=(7.16, -7.72, 2.82), smile_line=(3.17, -2.84, -1.9), cheek=(5.44, -5.52, -3.24), jaw_angle=(6.25, -9.92, -4.25), jaw=(3.88, -5.13, -6.38),
    chin_side=(1.98, -2.82, -6.36), ear_front=(8.01, -12.1, 3.32), ear=(9.35, -15.06, 1.4), ear_top=(9.09, -13.97, 4.48), ear_lobe=(6.98, -11.55, -1.28), neck=(5.7, -12.88, -8.68),
    lip_side=(1.6, -1.56, -2.78), lip_low=(1.46, -1.8, -4.26), seam_side=(1.37, -1.95, -3.49), corner=(2.54, -2.95, -3.66),
)
LIPS = ("upper_lip", "lower_lip", "seam", "lip_side", "lip_low", "seam_side", "corner")
EYE = ("inner_corner", "upper_in", "upper_lid", "lower_lid", "outer_corner", "fold")
# What a millimetre of each part moves: {landmark: (aside, forward, up)}
PARTS = dict(
    nose_length=dict(nose=(0, 0, -1), under_nose=(0, 0, -.8), wing=(0, 0, -.6)), nose_width=dict(wing=(.7, 0, 0)), nose_out=dict(nose=(0, 1, 0), under_nose=(0, .4, 0), wing=(0, .2, 0)),
    nose_bridge=dict(bridge=(0, 1, 0), bridge_side=(0, .5, 0)),
    jaw_width=dict(jaw_angle=(1, 0, 0), cheek=(.5, 0, 0), jaw=(.7, 0, 0)), jowls=dict(jaw=(.6, .2, -.8), cheek=(.6, .1, -.6), jaw_angle=(.4, 0, -.5), smile_line=(.1, .2, -.3)),
    chin_length=dict(chin=(0, 0, -1), chin_side=(0, 0, -1), under_chin=(0, 0, -.9), jaw=(0, 0, -.5)), chin_width=dict(chin_side=(1, 0, 0), jaw=(.5, 0, 0)),
    chin_out=dict(chin=(0, 1, 0), chin_side=(0, .8, 0), under_chin=(0, .3, 0)), double_chin=dict(under_chin=(0, .5, -1), throat=(0, 1, -.2), neck=(.5, .2, 0), jaw=(.2, 0, -.3)),
    cheeks=dict(cheek=(.9, .3, 0), smile_line=(.2, .6, 0), cheekbone=(.2, .3, 0), under_eye=(0, .2, 0)), cheekbones=dict(cheekbone=(.8, .3, 0), cheekbone_side=(.8, 0, 0)),
    brow_height=dict(brow_in=(0, 0, 1), brow=(0, 0, 1), brow_out=(0, 0, 1), between_brows=(0, 0, .5)), brow_out=dict(brow_in=(0, 1, 0), brow=(0, 1, 0), brow_out=(0, .6, 0), between_brows=(0, 1, 0)),
    forehead=dict(forehead=(0, 0, 1), forehead_side=(0, 0, 1), crown=(0, 0, .7)), head_width=dict(temple=(.7, 0, 0), head_side=(1, 0, 0), forehead_side=(.5, 0, 0), cheekbone_side=(.4, 0, 0), ear_front=(.8, 0, 0), ear=(.8, 0, 0), ear_top=(.8, 0, 0), behind=(.8, 0, 0)),
    neck_width=dict(neck=(1, 0, 0), throat=(0, .3, 0)),
    eye_open=dict(upper_lid=(0, 0, .6), upper_in=(0, 0, .5), lower_lid=(0, 0, -.4)), eye_width=dict(outer_corner=(.7, 0, 0), inner_corner=(-.3, 0, 0)),
    eyes_apart={**dict.fromkeys(EYE, (.5, 0, 0)), "brow_in": (.4, 0, 0), "brow": (.3, 0, 0)}, eye_tilt=dict(outer_corner=(0, 0, 1), inner_corner=(0, 0, -.3), fold=(0, 0, .4)),
    lids=dict(fold=(0, .2, -1), brow_out=(0, 0, -.3)),
    lips=dict(upper_lip=(0, .5, .6), lip_side=(0, .4, .5), lower_lip=(0, .5, -.6), lip_low=(0, .4, -.5)), mouth_width=dict(corner=(.5, 0, 0), lip_side=(.2, 0, 0), lip_low=(.2, 0, 0), seam_side=(.2, 0, 0)),
    mouth_height=dict.fromkeys(LIPS, (0, 0, 1)), smile=dict(corner=(.4, -.1, 1), seam_side=(0, 0, .3), smile_line=(.2, .3, .3)),
    ears=dict(ear=(1, 0, 0), ear_top=(1, 0, 0)),
)
# What makes the two sides unlike, at uneven=1: millimetres on the person's one side only, or aside for what lies in the middle.
ODD = dict(brow_in=(0, 0, .8), brow=(0, 0, 1.4), brow_out=(0, 0, 1.2), fold=(0, 0, .6), nose=(1.2, 0, 0), under_nose=(.6, 0, 0), corner=(0, 0, -1.1), lip_side=(0, 0, -.4), chin=(.9, 0, 0), jaw_angle=(1.4, 0, 0), cheek=(.8, 0, .3))
SLOTS = dict(hair="Hair", beard="Beard", moustache="Mustache", brows="Eyebrows", lashes="Eyelashes")


def clamp(v, low=0., high=1.):
    return max(low, min(high, v))


# --- the face --------------------------------------------------------------------------------------------------------------------------

def found(marks):
    """Which landmark is which: {(name, side): index}, side -1, 0 or 1. The usual places are stretched over this face until they fit."""
    tip = max(marks, key=lambda p: p[1])
    here = [[a - b for a, b in zip(p, tip)] for p in marks]
    usual = {(n, side): (x * side if side else 0., y, z) for n, (x, y, z) in PLACES.items() for side in ((-1, 1) if x else (0,))}
    now = dict(usual)
    for turn in range(12):
        far = sorted((sum((a - b) ** 2 for a, b in zip(p, q)), k, i) for k, p in now.items() for i, q in enumerate(here))
        out, taken, best = {}, set(), []
        for d, k, i in far:
            if k not in out and i not in taken:
                out[k] = i
                taken.add(i)
                best.append(k)
        best = best[:len(best) * 4 // 5]
        lines = []
        for a in range(3):    # a straight line from the usual place to this one, for each direction by itself
            x, y = [usual[k][a] for k in best], [here[out[k]][a] for k in best]
            mx, my = (0., 0.) if a == 0 else (sum(x) / len(x), sum(y) / len(y))
            grow = sum((p - mx) * (q - my) for p, q in zip(x, y)) / sum((p - mx) ** 2 for p in x)
            lines.append((grow, my - grow * mx))
        now = {k: tuple(g * v + s for (g, s), v in zip(lines, p)) for k, p in usual.items()}
    for side, lips in ((0, ("upper_lip", "seam", "lower_lip")), (-1, ("lip_side", "seam_side", "lip_low")), (1, ("lip_side", "seam_side", "lip_low"))):
        for name, i in zip(lips, sorted((out[(n, side)] for n in lips), key=lambda i: -here[i][2])):    # they lie so close that a high mouth swaps them
            out[(name, side)] = i
    return out


def moves(face):
    """What the values ask for, in centimetres: {(name, side): [aside, forward, up]}."""
    out = {}

    def add(name, side, step, size):
        m = out.setdefault((name, side), [0., 0., 0.])
        for a in range(3):
            m[a] += step[a] * size / 10
    for part, size in face.items():
        for name, (x, y, z) in PARTS.get(part, {}).items():
            for side in (-1, 1) if PLACES[name][0] else (0,):
                add(name, side, (x * side, y, z), size)
    odd = face.get("uneven", 0.)
    for name, step in ODD.items() if odd else ():
        side = (1 if odd > 0 else -1) if PLACES[name][0] else 0
        add(name, side, (step[0] * (1 if odd > 0 else -1), step[1], step[2]), abs(odd))
    return {k: v for k, v in out.items() if any(v)}


def face_of(system, preset):
    """The numbers Epic's face model describes a preset by."""
    import unreal
    lib, path = unreal.EditorAssetLibrary, f"/MetaHumanCharacter/Optional/Presets/{preset}"
    if not lib.does_asset_exist(path):
        raise RuntimeError(f"face: mix knows no preset {preset!r}")
    guest = lib.duplicate_asset(path, "/Game/Work/mix_" + preset.replace("-", "_"))    # Epic's own file is not to be opened for changes
    if not system.try_add_object_to_edit(guest):
        raise RuntimeError(f"Unreal did not open the preset {preset}")
    out = list(system.get_face_model_coefficients(guest))
    system.remove_object_to_edit(guest)
    lib.delete_asset(guest.get_path_name())
    return out


def reshape(system, character, face):
    import unreal
    if face.get("mix"):
        ours = list(system.get_face_model_coefficients(character))
        mixed = list(ours)
        for other, much in face["mix"].items():
            theirs = face_of(system, other)
            mixed = [m + (b - a) * clamp(much) for m, a, b in zip(mixed, ours, theirs)]
        system.set_face_model_coefficients(character, mixed)
    wanted = moves(face)
    if wanted:
        read = lambda: [(v.x, v.y, v.z) for v in system.get_face_landmarks(character)]
        marks = read()
        which = found(marks)
        goal = {which[k]: [a + b for a, b in zip(marks[which[k]], step)] for k, step in wanted.items()}
        for turn in range(8):    # one landmark takes its neighbours along, so go over them again
            marks = read()
            system.translate_face_landmarks(character, list(goal), [unreal.Vector(*(g - m for g, m in zip(goal[i], marks[i]))) for i in goal])
        marks = read()
        off = [sum((a - b) ** 2 for a, b in zip(goal[i], marks[i])) ** .5 * 10 for i in goal]
        unreal.log(f"HUMAN face: {len(goal)} landmarks moved, off by {sum(off) / len(off):.1f} mm, at most {max(off):.1f}")
    system.commit_face_state(character)


# --- the body --------------------------------------------------------------------------------------------------------------------------

def measures(body):
    """The kit's sliders as MetaHuman's: its three go from about -2.5 to 2.5, and 0 is the average of women and men."""
    man, age = body.get("gender", 0), body.get("age", .5)
    old = max(0., age - .5)
    return {"Masculine/Feminine": .75 - 1.95 * man, "Muscularity": (body.get("muscle", .5) - .5) * 4 - .5 + .5 * man - old,
            "Fat": (body.get("weight", .5) - .5) * 4.2 + old, "Height": body.get("height", 170.)}


def shape(system, character, body):
    import unreal
    said = measures(body)
    marks = list(system.get_body_constraints(character))    # a list of copies: Unreal's own array would hand back unchanged ones
    for c in marks:
        if str(c.name) in said:
            c.is_active, c.target_measurement = True, clamp(said[str(c.name)], c.min_measurement, c.max_measurement)
    system.set_body_constraints(character, marks)
    system.commit_body_state(character)
    now = {str(c.name): c.target_measurement for c in system.get_body_constraints(character)}
    unreal.log("HUMAN body: " + ", ".join(f"{k} {now[k]:.2f} of {v:.2f}" for k, v in said.items()) + f", waist {now['Waist']:.0f} cm")


# --- skin and eyes ---------------------------------------------------------------------------------------------------------------------

def texture(skin, now):
    """The scanned skin that has as many wrinkles, as much stubble and as many marks as asked for; the nearest to `now` among equals."""
    asked = {name: skin[k] * most for k, name, most in (("wrinkles", "Face Wrinkles", 2), ("stubble", "Face Stubble", 3), ("marks", "Face Marks", 2)) if k in skin}
    if not asked:
        return now
    import unreal
    where = unreal.Paths.convert_relative_path_to_full(unreal.Paths.engine_plugins_dir())
    lists = glob.glob(where + "/MetaHuman/MetaHumanCharacter/Content/Optional/TextureSynthesis/*/texture_attributes.json")
    if not lists:
        raise RuntimeError("Epic's list of skins is not there: install MetaHuman's Core Data, or name a texture")
    with open(sorted(lists)[-1], encoding="utf-8") as f:
        has = json.load(f)["attributes"]
    weight = {"Face Wrinkles": 3, "Face Stubble": 2, "Face Marks": 1}
    return min(range(len(has["Face Wrinkles"]["values"])), key=lambda i: (sum(weight[n] * abs(has[n]["values"][i] - v) for n, v in asked.items()), abs(i - now)))


def paint(system, character, skin):
    import unreal
    all_ = character.skin_settings
    s, spots, warm = all_.skin, all_.freckles, all_.accents
    s.u, s.v = clamp(skin.get("tone", s.u)), clamp(skin.get("red", s.v))
    s.face_texture_index = int(skin.get("texture", texture(skin, s.face_texture_index)))
    if "shine" in skin:
        s.roughness = 1.15 - .30 * clamp(skin["shine"])
    if "freckles" in skin:
        much = clamp(skin["freckles"])
        spots.mask = unreal.MetaHumanCharacterFrecklesMask.TYPE2 if much else unreal.MetaHumanCharacterFrecklesMask.NONE
        spots.density, spots.strength = .3 + .6 * much, .15 + .6 * much
    if "flush" in skin:
        for name, share in dict(nose=1., cheeks=.8, ears=1., chin=.4, under_eye=.4).items():
            region = getattr(warm, name)
            region.redness = clamp(.5 + .5 * share * skin["flush"])
            setattr(warm, name, region)
    all_.skin, all_.freckles, all_.accents = s, spots, warm
    character.preview_material_type = unreal.MetaHumanCharacterSkinPreviewMaterial.EDITABLE
    system.commit_skin_settings(character, all_)
    stays = clamp(skin.get("makeup", 0.))
    made = character.makeup_settings
    face, eyes, cheeks, lips = made.foundation, made.eyes, made.blush, made.lips
    face.intensity, eyes.opacity, cheeks.intensity, lips.opacity = (v * stays for v in (face.intensity, eyes.opacity, cheeks.intensity, lips.opacity))
    face.apply_foundation = face.apply_foundation and stays > 0
    made.foundation, made.eyes, made.blush, made.lips = face, eyes, cheeks, lips
    system.commit_makeup_settings(character, made)


def gaze(system, character, eyes):
    import unreal
    both = character.eyes_settings
    for side in ("eye_left", "eye_right"):
        eye = getattr(both, side)
        iris, pupil, white = eye.iris, eye.pupil, eye.sclera
        iris.global_saturation = 1.2    # Epic's 2 shines like a contact lens in the sun
        if "warm" in eyes:
            iris.primary_color_u = clamp(eyes["warm"])
            iris.secondary_color_u = clamp(eyes["warm"] + .06)
        if "light" in eyes:
            iris.primary_color_v = clamp(eyes["light"])
            iris.secondary_color_v = clamp(eyes["light"] * .8)
        if "iris" in eyes:
            iris.pattern = getattr(unreal.MetaHumanCharacterEyesIrisPattern, f"IRIS{int(clamp(eyes['iris'], 1, 9)):03d}")
        if "pupil" in eyes:
            pupil.dilation = .85 + .35 * clamp(eyes["pupil"])
        if "veins" in eyes:
            white.vascularity_intensity = 2 * clamp(eyes["veins"])
        eye.iris, eye.pupil, eye.sclera = iris, pupil, white
        setattr(both, side, eye)
    system.commit_eyes_settings(character, both)


def look(system, character, person):
    """Body first: the head is carried along by it."""
    if person.get("body"):
        shape(system, character, person["body"])
    if person.get("face"):
        reshape(system, character, person["face"])
    skin = dict(person.get("skin", {}))
    if person.get("body", {}).get("gender", 0) < .5 and {"wrinkles", "marks"} & set(skin):    # the scans are of women and men alike: the one with as many wrinkles may have a beard's shadow
        skin.setdefault("stubble", 0)
    paint(system, character, skin)
    if person.get("eyes"):
        gaze(system, character, person["eyes"])


# --- hair ------------------------------------------------------------------------------------------------------------------------------

def dyes(hair):
    """Each groom's own colour: {slot: {what: amount}}. Beard and brows follow the head, lashes stay as they are, unless they say otherwise."""
    what = ("melanin", "redness", "white", "rough")
    head = {k: hair[k] for k in what if k in hair}
    out = {"Hair": head}
    for part, slot in SLOTS.items():
        own = hair.get(part)
        if part != "hair":
            out[slot] = {**({} if part == "lashes" else head), **({k: own[k] for k in what if k in own} if isinstance(own, dict) else {})}
    return {k: v for k, v in out.items() if v}


def dye(system, character, person):
    """Hair colour before assembly, on a character open for changes whose hair is chosen: what is painted on the skin under brows and beard is baked there with it."""
    import unreal
    names, wanted = dict(Melanin="melanin", Redness="redness", Whiteness="white", Roughness="rough"), dyes(person.get("hair", {}))
    system.assemble_for_preview(character)
    seen = system.get_preview_collection(character).default_instance    # the character's own collection is never built, and takes no values
    done = 0
    for chosen in seen.get_slot_selections():
        tint = wanted.get(str(chosen.slot_name), {})
        for value in seen.get_instance_parameters(unreal.MetaHumanPaletteItemPath(chosen.selected_item)) if tint else ():
            if names.get(str(value.name)) in tint:
                done += bool(value.set_float(clamp(tint[names[str(value.name)]])))
    system.on_edit_preview_collection(character)
    unreal.log(f"HUMAN hair colour: {done} values set")
    return done


def colour(who, person, home=None):
    """Hair colour on the assembled person's materials, for one that was assembled without dye()."""
    import unreal
    lib, edit = unreal.EditorAssetLibrary, unreal.MaterialEditingLibrary
    home, wanted, done = home or f"/Game/Humans/{who}", dyes(person.get("hair", {})), 0
    names = dict(melanin="hairMelanin", redness="hairRedness", white="WhiteAmount", rough="HairRoughness")
    painted = dict(melanin="Melanin", redness="Redness", white="WhiteAmount")
    for path in lib.list_assets(home):
        m = unreal.load_asset(path)
        if not isinstance(m, unreal.MaterialInstanceConstant):
            continue
        known = {str(n).lower(): n for n in edit.get_scalar_parameter_names(m)}
        change = {}
        for slot, dye in wanted.items():
            if m.get_name().startswith(f"MI_WI_{slot}_") or slot == "Beard" and m.get_name().startswith("MI_WI_Goatee_"):
                change.update({names[k]: v for k, v in dye.items()})
            elif "/Face/" in path:
                change.update({slot + painted[k]: v for k, v in dye.items() if k in painted})
        change = {known[k.lower()]: v for k, v in change.items() if k.lower() in known}
        for n, v in change.items():
            edit.set_material_instance_scalar_parameter_value(m, n, clamp(v))
        if change:
            edit.update_material_instance(m)
            done += 1
    unreal.log(f"HUMAN hair colour on {done} materials")
    return done

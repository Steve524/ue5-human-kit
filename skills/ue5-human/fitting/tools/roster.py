"""What is particular to each character. The scripts are the same for everybody and ask here: table("glow")["subject"].
A character is one file, roster/<who>.py, a plain dictionary; sheets.py starts it. KEYS says what each entry means and what holds when it is left out.
An entry without a default is measured or marked by eye on her own pictures, and a script that needs it stops and says so."""

import ast, os

HERE = os.path.dirname(os.path.abspath(__file__))
ASK = object()
KEYS = dict(
    props=({}, "outfit number to accessory instructions"),
    adjustments=({}, "eyes and jaw corrections"),
    # the drawings (written by sheets.py)
    drawings=(ASK, "folder with her drawings: portrait.png, body.png, outfits/, face/"),
    faces_left=(False, "the profile drawings look to the left of the picture"),
    white_sheet=(False, "white clothes on cream paper: the outline is followed instead of the colour"),
    edges_hair=(ASK, "columns between the three heads of the portrait sheet with hair: 0, a, b, width"),
    edges_bald=(ASK, "the same for the hairless portrait sheet"),
    edges_paint=(lambda w: w["edges_bald"], "the same for the face paint, where it should cut elsewhere"),
    # points marked by eye, pixels
    ear_heads=(
        ASK,
        "heads.py: ear in hd/<who>_ear.jpg, on the drawing and on the picture: top, back, lobe, front notch",
    ),
    ear_paint=(
        ASK,
        "facepaint.py: ear in the hairless profile and in shots/port_<who>_side.png: top, back, bottom of the lobe, front of the lobe, where the helix runs in, notch",
    ),
    profile=(
        ASK,
        "profile3.py: ear and jaw in tmp/lev_<who>.jpg, ours (small letters) and drawn (capitals), and neck: how much narrower from the front",
    ),
    profile_nip=(([], []), "profile3.py neck: small extra points, ours and drawn"),
    side_arm=(
        ASK,
        "wardrobe.py: the near arm on the side drawing: height, its two edges, cm from the middle of the shins",
    ),
    hair_spots_drawn=(ASK, "haircol.py: three boxes of hair on the portrait sheet"),
    hair_spots_render=(ASK, "haircol.py: the same three on the portraits"),
    drawn_tilt=(
        0,
        "checks.py: degrees by which the head is drawn tilted up in the bald front portrait",
    ),
    # what hides what
    hair_hides=(
        (2, 2),
        "bodyfit.py: height (part of hers) from which hair hides the back and the front outline; 2: nothing hidden",
    ),
    hair_over_face=(False, "dark locks lie over her cheeks in the portrait"),
    hair_cropped=(False, "her hair goes on below the edge of the portrait"),
    hair_spill=(0, "pixels by which her hair reaches past her side view's edge"),
    hair_back=(22, "hairviews.py: how far behind her hair may reach, cm"),
    hair_tied=((), "where her hair is tied up: face, body"),
    hair_box=(
        300,
        "size of the box round each head on the full-length sheet that holds her hair; 460 for long hair",
    ),
    parting_blur=(0.06, "how ragged her parting is; .7: none to speak of"),
    sides_clear=(True, "trim.py: neither hair nor loose cloth hides her outline from the side"),
    arms_touch=(False, "her arms touch her trunk on the front drawing"),
    loose_waist=(0, "fitbody.py: cm her clothes stand off her waist"),
    body_far=(4.5, "fitbody.py: differences above this many cm are taken for mistakes"),
    mirror=(True, "her left and right skin are alike; False with tattoos"),
    skin_sheets=((), "outfits that show skin outfit 01 covers"),
    skin_side_skip=([(55, 86)], "heights at which the side drawing is not used for skin"),
    # head
    face_front=(ASK, "heads.py: column in front of her face in the side picture"),
    nape_from=(900, "heads.py: row at which the back of her neck ends"),
    nape_limit=(True, "profile3.py: the nape moves 3 pixels at most"),
    spots=(
        [],
        "profile3.py spot: small moves, both sides alike: (cm from the middle, below the eyes, how far forward of the ears' middle at least[, and at most]), reach across and down, move out, down and back. Every run adds them again, so empty the list after it",
    ),
    ear_points=(
        None,
        "profile3.py ears: matching points of her ear and the drawn one, in the level picture of tmp/prof1.py (1000 px): outline, folds, hollow, notch, lobe. Applied once",
    ),
    smooth=(
        None,
        "profile3.py smooth: a line of places in the level profile of 1200 px, reach in cm, turns: ledges there are evened out",
    ),
    jaw_points=(
        None,
        "profile3.py jawline: her jaw edge as it is, where the drawn one runs, and places that stay, on the level profile of 1200 px. Applied once",
    ),
    marks=(
        None,
        "hd/grid.py: eye corner, brow, wing of the nose, corner of the mouth and jaw line on the drawn profile, by hand, in the level picture of 1200 px",
    ),
    stretch=(
        None,
        "profile3.py stretch: up = [(cm below the eyes, cm up)], deep = [(cm below the eyes, front forward, back backward)]. Every run adds",
    ),
    narrow=(None, "heads3.py narrow: how much slimmer the sheet with hair shows her cheeks"),
    head_low=(0, "final.py: how much lower her head sits on the full-length sheet, cm"),
    head_scale=(1.0, "her head's size on the full-length sheet against her portrait"),
    # colours and paint
    collar=((-7.0, 0, -3.9), "neckline of the portrait's top below her chin: front, side, back, cm"),
    nose_wide=(None, "her nose wider from the front: (cm above the eyes, share wider): nosewide.py"),
    nose_wing=(1.5, "how far off the middle the wings of her nose reach, cm"),
    ear_move=(None, "her ears lower or higher: (cm above the eyes, cm upwards): earmove.py"),
    head_wide=(
        None,
        "her head wider or narrower from the front: (cm above the eyes, cm outwards each side): headwide.py",
    ),
    jawline=(
        None,
        "jaw edge from ear to chin seen from the side (y, z, where she stands) and how far to round it, cm: jawline.py",
    ),
    teeband=((1.3, 0.04, 1.0), "the portrait top's collar: cm deep, how strong its ribs, cm from rib to rib"),
    tee=((60, 60, 60), "colour of the portrait's top"),
    portrait_wears=(
        "90",
        "what she wears in the portraits with hair: 90 the portrait top, 01 her main outfit",
    ),
    tee_strapless=(False, "the portrait's top has no sleeves"),
    hair_colour=(ASK, "her hair, sRGB"),
    liner=((0, "221C1A"), "eyeliner: strength, colour"),
    despot_top=(0.17, "despot.py: how far down spots left by hair are cleaned"),
    despot_side=(0.30, "despot.py: the same from the side"),
    paint=(
        {},
        "facepaint.py, each entry optional: scalp (red, green, blue), scalp_from (cm above the hairline, from and to), parting (width), jaw (how dark beneath it), brows, nose (wing crease, beneath, hollow), ears, lips, upper_lip, relief (about 1), forehead (how much lighter its middle), dimple (cm from the middle, above the foot of the nose, reach, how far a drawn dimple is evened out), nostril (blue, green, red inside)",
    ),
    limbs=(
        {},
        "wardrobe.py tone, each optional: arms, hands, legs (red, green, blue), arms_by_outfit {2: ...} where the sleeves differ",
    ),
    eye_white=([0.49, 0.52, 0.55], "white of the eye: blue, green, red"),
    tattoo=(
        ASK,
        "tattoo.py: sheet, px per cm, sole row, middle of the back view, half width and heights of the place, cloth, dark",
    ),
    iris_tone=((1, 1, 1), "her iris against what is read off the drawing: blue, green, red"),
    lashes=((1.6, 2), "length and number for each lash card"),
    lash_look=(
        (1.0, (0.010, 0.010, 0.010)),
        "lashes.py: how thick against the usual, colour (red, green, blue, linear)",
    ),
    # standing
    pose=((5, 23, 4, 5, 25, 1.0, 0.985), "final.py: her arms, see POSE there"),
    reach=((0.08, 0.24), "final.py: how far upper arm and forearm come forward"),
    # in Unreal
    asset=(lambda w: w["who"].capitalize(), "name of her MetaHuman character"),
    look=(ASK, "looks.py: skin, eyes, makeup, brows, lashes for Creator"),
    eyes=((0.19, (0.6, 0.5, 0.3), 0.62), "final.py: iris size, tint, white of the eye"),
    tint=(ASK, "wig.py: root, middle, tip; variation, shine, roughness, fill"),
    tint_mid=(0.3, "where the middle colour is reached"),
    locks=((0.6, 1.0, 1.4), "how dark the dark locks are and how light the light ones"),
    glow=(0.34, "brightness of the drawn hair"),
    light=(
        None,
        "wig.py: hair that takes the light: Lit, Fill, Shine, Rough; without it the hair glows in its own flat colour",
    ),
    claw=((), "hair styles that wear the claw clip"),
    plugs=(False, "ear plugs"),
)


def person(who):
    p = f"{HERE}/roster/{who}.py"
    if not os.path.exists(p):
        raise LookupError(f"nobody called {who}: {p} is missing (sheets.py makes it)")
    with open(p, encoding="utf8") as stream:
        d = ast.literal_eval(stream.read())
    odd = set(d) - set(KEYS)
    if odd:
        raise LookupError(f"{p}: unknown {sorted(odd)}; see KEYS in roster.py")
    return dict(d, who=who)


def everybody():
    return sorted(f[:-3] for f in os.listdir(HERE + "/roster") if f.endswith(".py"))


class table:
    """one entry of everybody's: table(key)[who]"""

    def __init__(s, key):
        s.key = key
        s.default, s.means = KEYS[key]

    def __getitem__(s, who):
        d = person(who.lower())
        if s.key in d:
            return d[s.key]
        if s.default is ASK:
            raise LookupError(f"roster/{who.lower()}.py still needs {s.key!r}: {s.means}")
        return (
            s.default({**d, "edges_bald": table("edges_bald")[who]} if s.key == "edges_paint" else d)
            if callable(s.default)
            else s.default
        )

    def get(s, who, other=None):
        return s[who] if who in s else other

    def __contains__(s, who):
        return who.lower() in everybody() and s[who] is not None


def part(key, name):
    """one line of an entry that is itself a dictionary, for those who have it: part("paint", "jaw")["subject"]"""
    return {w: table(key)[w][name] for w in everybody() if name in table(key)[w]}

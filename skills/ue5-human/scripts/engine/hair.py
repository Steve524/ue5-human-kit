"""Hair, beard and brows, grown by rule on the open route's head: every strand starts on the skin and is led over skull, ears, neck, shoulders and clothes.

person.py imports STYLES, BEARDS, BROWS and `wanted` from here to check a person file; that needs neither Blender nor numpy. The build does:
blender -b --factory-startup -P hair.py -- <assets folder> <out folder> <person file>
Reads <who>_face.npz (the head) and <who>.blend or <who>_body.blend (what the hair rests on). Writes, of what they have:
<who>_hair.abc, _beard.abc, _brows.abc: strands for Unreal's Groom importer, taken as they are: centimetres and Unreal's axes, no turn, no scale.
<who>_hair_cards.fbx, _beard_cards.fbx, <who>_cards.png: the light version. <who>_scalp.png: how much hair grows, red on the face's sheet, green on that of the back of the head.
<who>_hair.json: colours and counts.
"""
import json
import os
import sys

# The rules know the head by its own points, whose numbers never change (ICT-FaceKit): lines drawn once, their left side and their right, from front to back.
MARKS = dict(
    # From the middle of the forehead over the temple, down before the ear and up again (the sideburn), round the ear, to the middle of the nape.
    hairline=([8253, 8524, 8659, 8655, 8651, 8543, 4160, 4071, 2539, 2969, 4080, 3441, 3455, 3990, 7174, 7406, 7431, 8631, 8457, 9836, 9659, 9637, 9667, 9651, 9688, 9245, 9250, 11224, 11136, 9461],
              [8253, 8249, 8388, 8384, 8380, 8270, 1960, 1871, 298, 728, 1880, 1223, 1237, 1787, 7901, 8134, 8158, 8360, 8182, 9629, 9438, 9416, 9449, 9430, 9472, 8923, 8928, 10931, 10835, 9461]),
    # The beard's upper edge, from the ear to under the nose, and its lower one, from the ear lobe to the throat.
    cheek=([7002, 3457, 4093, 2620, 3981, 2432, 2654, 2702, 4372, 4268, 1178], [7729, 1239, 1893, 379, 1778, 191, 413, 461, 2179, 2074, 1178]),
    jaw=([7113, 9171, 9173, 9145, 3686, 3694, 4024, 1819], [7840, 8848, 8850, 8822, 1472, 1480, 1822, 1819]),
    moustache=([2706, 2428, 2419], [465, 187, 178]),    # its outer end
    mouth=([0, 4264, 6225, 6431, 6358, 6479, 5528], [0, 2070, 5720, 5926, 5853, 5975, 5528]),    # the edge of the lips, from the middle of the upper one
    brow=([4203, 4201, 4232, 4116, 2320, 2628], [2003, 2001, 2036, 1916, 79, 387]),    # along its middle, from the nose out
    ear=([10609, 7120, 6857], [10647, 7847, 7584]),    # top, lobe, rim
)

# Lengths in centimetres on a head of middle size. way: how it is led (see Flow). top, side: how long it is up there and just over the ears. low: at its lowest edge.
# lift: how far the outermost hair stands off the skull. hug: how strongly falling hair is drawn to the neck. cut: ends so far below the chin. count: strands. points: of each strand.
# clump: how much locks draw together at their ends. curl: (radius, one turn's length). stray: share of hairs that go their own way. part: how far to their left the parting lies.
# ears: "free" keeps the hair off them. ship: whether it held up beside a photograph, close up; "far" means only from some metres away.
STYLES = dict(
    side_part=dict(way="across", top=8.5, side=2.6, low=.7, lift=2.0, part=3.6, clump=.55, count=46000, points=26, ears="free", stray=.02),
    brushed_back=dict(way="back", top=11.5, side=5.0, low=1.0, lift=1.7, clump=.6, count=46000, points=28, ears="free", stray=.015),
    tied_back=dict(way="knot", top=20, side=20, low=20, lift=.6, tail=25, clump=.45, count=46000, points=44, ears="free", stray=.012),
    bob=dict(way="fall", top=40, side=40, low=40, lift=1.6, hug=.55, cut=1.0, part=1.2, clump=.5, count=52000, points=40, stray=.006),
    long_straight=dict(way="fall", top=70, side=70, low=70, lift=1.45, hug=.6, cut=19, part=.6, clump=.5, count=52000, points=52, stray=.006),
    long_wavy=dict(way="fall", top=72, side=72, low=72, lift=1.5, hug=.45, cut=17, part=1.6, clump=.72, curl=(.85, 7.5), count=52000, points=60, stray=.02),
    short_curls=dict(way="curl", top=6.2, side=3.4, low=1.4, lift=3.0, clump=.8, curl=(.48, 1.9), count=42000, points=44, ears="free", stray=.03),
    short_afro=dict(way="out", top=4.6, side=3.6, low=1.2, lift=4.5, clump=.35, curl=(.20, .75), count=56000, points=40, ears="free", stray=.02),
    buzz_cut=dict(way="stand", top=.55, side=.38, low=.16, lift=2.0, clump=0, count=80000, points=6, ears="free", stray=0),
)
BEARDS = dict(
    full_beard=dict(way="beard", top=2.6, side=1.1, low=.9, lift=1.5, clump=.5, curl=(.10, 1.5), count=26000, points=16, stray=.03),
    short_beard=dict(way="beard", top=1.0, side=.6, low=.4, lift=.8, clump=.25, count=26000, points=10, stray=.02),
    stubble=dict(way="beard", top=.16, side=.13, low=.10, lift=.5, clump=0, count=20000, points=4, stray=0),
    moustache=dict(way="beard", top=1.0, side=1.0, low=.6, lift=.7, clump=.35, count=3600, points=10, stray=.02, only="moustache"),
)
# high: how far the arch rises over the marked line. thick: at its widest. tail: how thick its outer end still is.
BROWS = dict(
    straight=dict(high=0, thick=.85, tail=.35, count=900, length=.85),
    arched=dict(high=.10, thick=.62, tail=.20, count=750, length=.75),
    full=dict(high=.05, thick=1.10, tail=.40, count=1300, length=1.0),
)
DYE = dict(melanin=.72, redness=.5, white=0)    # each 0 to 1: how dark, how red, how many of the strands have gone white
OPTIONS = dict(length=1, volume=1, part=None, recede=None)    # length and volume: times the style's own. part: centimetres to their left. recede: 0 to 1, how far the temples have gone back


def wanted(hair, man=False):
    """What a person file's `hair` asks for, checked and filled: hair, beard and brows, each None or a dict with style and colours. Raises ValueError, which says what is wrong."""
    if not isinstance(hair, dict):
        raise ValueError("hair has to be a dict, such as dict(style='bob', melanin=.6)")
    beside = ("beard", "brows")
    top = {k: v for k, v in hair.items() if k not in beside}
    out = {}
    for part, said, table in (("hair", top, STYLES), ("beard", hair.get("beard"), BEARDS), ("brows", hair.get("brows", "straight" if man else "arched"), BROWS)):
        said = dict(style=said) if isinstance(said, str) else said
        if said is None or said.get("style") is None and part == "hair":
            if said and set(said) - set(DYE) - {"style"}:
                raise ValueError(f"{part} has {', '.join(sorted(set(said) - set(DYE) - {'style'}))} but no style")
            out[part] = None
            continue
        if not isinstance(said, dict) or said.get("style") not in table:
            raise ValueError(f"{part}: {said.get('style') if isinstance(said, dict) else said!r} is no style here. Choose from: {', '.join(table)}")
        known = {**DYE, **(OPTIONS if part == "hair" else dict(length=1, volume=1))}
        for k, v in said.items():
            if k != "style" and k not in known:
                raise ValueError(f"{part} does not know {k}. It knows style, {', '.join(known)}")
            if k in (*DYE, "recede") and v is not None and not 0 <= v <= 1:
                raise ValueError(f"{part}: {k} = {v} has to lie between 0 and 1")
            if k in ("length", "volume") and not .3 <= v <= 2:
                raise ValueError(f"{part}: {k} = {v} has to lie between .3 and 2")
        own = {k: top.get(k, v) for k, v in DYE.items()}    # beard and brows have the colour of the hair, if they say nothing else
        out[part] = {**known, **own, **said}
    if out["hair"] and out["hair"]["recede"] is None:
        out["hair"]["recede"] = .3 if man else 0
    return out


def main():
    import hair_grow    # needs numpy and Blender
    hair_grow.main(sys.argv[sys.argv.index("--") + 1:])


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()

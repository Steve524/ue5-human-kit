"""What a person file may say, the wardrobe it picks from, and what is assumed when it says nothing.

A person file is Python, so its rules for hair can be written as they are thought: plain assignments, with `np` and `EYES` at hand. See people/irma.py.
It runs as code. Read one from somebody else before you build it.
"""
import os
import re

import numpy as np

EYES = np.array((0, -.1100, 1.6655))    # between the fronts of the eyes, on everybody, in metres

# name: (where it lies in packs/, its weave, how much too big it is cut, how deep its hem is, whatever else it needs)
SHIRTS = dict(
    tee=("shirts01/clothes/joepal_crude_t-shirt_female", "pique", .03, .012, dict(seams=dict(shirt=0))),
    polo=("shirts01/clothes/namuhekam_male_polo_shirt", "pique", .035, .015, dict(seams=dict(shirt=.45), bumps=dict(shirt=0))),
    flannel=("shirts02/clothes/elvs_male_shirt_untucked_bd1", "flannel", .075, .010, dict(buttons=True, plaid=.080, plaid_line=True, button=(.30, .26, .20))),
    button_up=("shirts02/clothes/elvs_male_shirt_untucked_bd1", "twill", .075, .010, dict(buttons=True, button=(.30, .28, .24))),
    knit=("shirts02/clothes/mindfront_knitted_sweater_01", "knit", .06, 0, dict(rib=dict(shirt=.05), seams=dict(shirt=0))),
    sweater=("shirts02/clothes/janexx_old_female_sweater", "knit", .06, 0, dict(rib=dict(shirt=.05), seams=dict(shirt=0))),
    fisherman=("shirts01/clothes/toigo_fisherman_sweater", "knit", .06, 0, dict(rib=dict(shirt=.05), seams=dict(shirt=0))),
    blouse=("shirts03/clothes/elvs_ruffle_sleeve_peasant_blouse_1", "pique", .05, .012, dict(seams=dict(shirt=0))),
)
TROUSERS = dict(
    straight_jeans=("pants02/clothes/elvs_jeans_straight_leg", "denim", .05, .016),
    bootcut_jeans=("pants02/clothes/elvs_jeans_bootcut", "denim", .05, .016),
    slim_jeans=("pants02/clothes/punkduck_female_tight_jeans", "denim", .02, .014),
    cargo=("pants01/clothes/cortu_cargo_pants", "twill", .04, .02),
    twill=("pants02/clothes/mindfront_male_trousers_1", "twill", .03, .02),
    worn_jeans=("pants02/clothes/mindfront_female_trousers_1", "twill", .03, .02),
)
SHOES = dict(
    ankle_boots="shoes01/clothes/toigo_ankle_boots_male", ankle_boots_slim="shoes01/clothes/toigo_ankle_boots_female", flats="shoes01/clothes/toigo_flats",
    sneakers="shoes02/clothes/culturalibre_sneakers", running="shoes02/clothes/punkduck_running_shoes_01", tennis="shoes02/clothes/punkduck_tennis_shoes",
    oxford="shoes02/clothes/mindfront_shoes_oxford_male", biker_boots="shoes03/clothes/mindfront_shoes_biker_boots_male", winter_boots="shoes03/clothes/punkduck_winter_boots",
)
# Assumed by gender. dark: how much the materials darken the painted skin. shade and tone: how light and what colour it is painted.
WOMAN = dict(dark=.48, shade=.76, tone=(.95, .86, .82), shoulders=(.166, .230), shirt="tee", trousers="slim_jeans", shoes="sneakers")
MAN = dict(dark=.54, shade=.82, tone=(.94, .83, .77), shoulders=(.180, .252), shirt="button_up", trousers="straight_jeans", shoes="ankle_boots")
BOTH = dict(wrinkles=.4, spots=.3, shape={}, shirt_colour=(.45, .45, .44), trousers_colour=(.05, .07, .12), trousers_tint=(1., 1., 1.))
BODY = dict(gender=None, age=.5, muscle=.5, weight=.5, height=.5, proportions=.5, race=(0, 0, 1))
HEAD = dict(turn=(0, 0, 0), eyes=None, cut=None, hairy=None, hair=None, apart=.0317, low=0, tris=30000, moves=())
# One of every value a file may give, of its kind. SKILL.md says what they do.
RULE = lambda c, sat, X, Y, Z: c < .3
IS_BODY = dict(gender=0., age=.5, muscle=.5, weight=.5, height=.5, proportions=.5, race=(0., 0., 1.))
IS_HEAD = dict(turn=(0., 0., 0.), eyes=((432., 377.), (597., 377.)), cut=((405., 680.), (660., 640.)), hairy=RULE, hair=((.105, .045, .022), (.150, .075, .040), .10), apart=.0317, low=0., tris=30000, moves=(),
               waste=RULE, long=True, down=1.50, ears=True, lines=True, drape=True, ends=.010, comb=28, strands=.55, even=True, tail=.008, neck=(.020, .066),
               gaze=(.105, .060, .030), brows=(.30, .18, .11), gloss=(.40, .12, .10), liner=True, close=((), (), (), 1.6058))
IS = dict(shirt="tee", trousers="slim_jeans", shoes="sneakers", shirt_colour=(.45, .45, .44), trousers_colour=(.05, .07, .12), trousers_tint=(1., 1., 1.), button=(.30, .26, .20), plaid=.080, plaid_line=True, stripes=.0042, mud=.5,
          slack=dict(shirt=.05), shoulders=(.166, .230), wrinkles=.4, spots=.3, shape={}, cup=(.45, .45), dark=.48, shade=.76, tone=(.95, .86, .82))


class Wrong(SystemExit):
    """A person file that cannot be built, said in one sentence."""


def pick(table, name, what):
    if name not in table:
        raise Wrong(f"{what} = {name!r} is not in the wardrobe. Choose from: {', '.join(table)}")
    return table[name]


def kind(v):
    if callable(v):
        return "a rule"
    if isinstance(v, (tuple, list)):
        return f"{len(v)} values"
    return {bool: "True or False", int: "a whole number", float: "a number", str: "text", dict: "a dict"}.get(type(v), type(v).__name__)


def fits(v, example):
    """Whether v is of the example's kind: True for a length in metres would be a metre."""
    if isinstance(example, tuple) and len(example) and isinstance(v, (tuple, list)):
        return len(v) == len(example) and all(fits(a, b) for a, b in zip(v, example))
    if isinstance(example, float):
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if isinstance(example, dict):
        return isinstance(v, dict) and all(isinstance(k, str) and fits(x, 1.) for k, x in v.items())    # names and amounts
    return isinstance(v, (tuple, list)) if example == () else kind(v) == kind(example)


def filled(given, examples, assumed, where):
    """What was given, with what is assumed for the rest. examples: one of every value there may be."""
    if not isinstance(given, dict):
        raise Wrong(f"{where} is {kind(given)}, but it has to be a dict")
    for k, v in given.items():
        if k not in examples:
            raise Wrong(f"{where} does not know {k}. It knows: {', '.join(sorted(examples))}")
        if not fits(v, examples[k]):
            what = "has the wrong kind of values inside" if kind(v) == kind(examples[k]) else f"is {kind(v)}, but it has to be {kind(examples[k])}"
            raise Wrong(f"{where}: {k} {what}" + ("" if callable(examples[k]) else f", such as {examples[k]}"))
    out = {**assumed, **given}
    lacking = [k for k in examples if k in assumed and out[k] is None]
    if lacking:
        raise Wrong(f"{where} still needs {', '.join(lacking)}")
    return out


def load(path):
    """The person's name, from the file's, and everything about them."""
    name = os.path.splitext(os.path.basename(path))[0]
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise Wrong(f"{name!r}: a person's name is small letters, digits and _, and starts with a letter")
    said = {"np": np, "EYES": EYES}
    with open(path, encoding="utf-8") as f:
        exec(compile(f.read(), path, "exec"), said)
    said = {k: v for k, v in said.items() if k not in ("np", "EYES", "__builtins__") and not k.startswith("_")}
    lacking = [k for k in ("source", "head", "body") if k not in said]
    if lacking:
        raise Wrong(f"{path} still needs {', '.join(lacking)}")
    body = filled(said.pop("body"), IS_BODY, BODY, "body")
    head = filled(said.pop("head"), IS_HEAD, HEAD, "head")
    for m in head["moves"]:
        if not fits(m, ((0., .003, .002), (0., .004, -.002), (.016, .014, .014))):
            raise Wrong(f"head: the move {m} has to be ((outward, back, up), (x, y, z), (how wide, in x, y and z)), all in metres")
    source = said.pop("source")
    if not re.fullmatch(r"[0-9a-f]{32}", str(source)):
        raise Wrong(f"source = {source!r} is not a Sketchfab model id (32 letters and digits, the end of its address)")
    out = filled(said, IS, {**BOTH, **(MAN if body["gender"] >= .5 else WOMAN)}, "the person file")
    out["skin"] = skin_of(body)
    shirt, weave, loose, hem, more = pick(SHIRTS, out["shirt"], "shirt")
    trousers, weave2, loose2, hem2 = pick(TROUSERS, out["trousers"], "trousers")
    slack = {"shirt": loose, "trousers": loose2, **out.pop("slack", {})}
    return name, {**more, **out, "source": source, "head": head, "body": body, "shirt": shirt, "trousers": trousers, "shoes": pick(SHOES, out["shoes"], "shoes"),
                  "cloth": dict(shirt=weave, trousers=weave2), "slack": slack, "hem": dict(shirt=hem, trousers=hem2)}


def skin_of(body):
    """The MakeHuman skin nearest to their age, sex and descent."""
    age = "old" if body["age"] > .75 else "middleage" if body["age"] > .55 else "young"
    race = ("african", "asian", "caucasian")[int(np.argmax(body["race"]))]
    return f"system/skins/{age}_{race}_{'male' if body['gender'] >= .5 else 'female'}"


def packs(spec):
    """The garments and skin of theirs, as (pack, piece): what to download and whom to credit."""
    return [(p.split("/")[0], p.split("/")[-1]) for p in (spec["shirt"], spec["trousers"], spec["shoes"], spec["skin"])]

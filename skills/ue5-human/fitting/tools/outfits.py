"""outfits.py: what each illustrated outfit consists of, read by wardrobe.py. z: heights (cm above the sole) between which the drawing's cloth belongs to the garment, topmost garment first; over/edge: which garment it hangs over and where to look for the line between them (cut: that line given, middle front, side, back, where both have one colour); off: how far the cloth stands off her, cm; taut: how wide the hollows it spans; hem, waist: heights in the middle of the front, at the side, at the back; cuff: the line a short sleeve ends on, outer and inner end; flare: legs that hang free below this height, skirt: one hem round both legs, pleat: folds and their depth; full: heights between which cloth is whole; shoe: a closed shell on a sole; only: sleeves without a top."""

J = lambda **k: dict(dict(name="legs", z=(1, 100), flare=78, full=(8, 70), off=0.5), **k)
SOCK = dict(name="socks", z=(-2, 30), below=8, off=0.3)
BOOT = lambda h, sole=(3.4, 3.0), **k: dict(
    dict(name="shoes", z=(-2, h), below=min(h - 3, 14), off=1.2, taut=1.6, shoe=dict(sole=sole, rim=0.7)), **k
)
FLAT = lambda sole=(1.0, 0.6), **k: dict(
    dict(name="shoes", z=(-2, 9), below=1.2, off=0.75, taut=1.3, shoe=dict(sole=sole, rim=0.3)), **k
)
import math


def bunched(z0, z1, hem, seed=3, arc=(95, 170)):
    """folds for a close top, bunched above its hem and thinning out towards the chest, laid round her without a join: `hem` is its height in front and behind"""
    import random

    r = random.Random(seed)
    at = lambda a: hem[0] + (hem[1] - hem[0]) * (1 - math.cos(math.radians(a))) / 2
    out = []
    h = z0
    a = 0.0
    while h < z1:
        u = (h - z0) / (z1 - z0)
        a += 137.5
        for k in range(2):
            l = r.uniform(*arc)
            c = (a + 180 * k + r.uniform(-20, 20)) % 360
            b, e = c - l / 2, c + l / 2
            m = sum(hem) / 2
            z = lambda q: h + m + (1 - 0.75 * u) * (at(q) - m)
            zb, ze = z(b), z(e)
            out.append(
                (
                    b,
                    zb,
                    e,
                    ze,
                    (zb + ze) / 2 - z(c) + r.uniform(-0.1, 0.35),
                    r.uniform(0.5, 0.62) + 0.25 * u,
                    r.uniform(0.6, 1.0) * (1 - 0.62 * u),
                )
            )
        h += r.uniform(0.75, 1.0) * (1 + 0.9 * u)
    return out


OUTFITS = {}

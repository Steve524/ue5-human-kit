"""hairstyles.py: guide locks for groom.py. Centimetres from her own head: x outward from the parting's side, y forward of her ears, z above her eyes, read off the drawings laid over the model.
line: how high her hair starts, round the head from the forehead (0 degrees) over the ear (90) to the nape (180). part: where the hair divides, x at the forehead and at the crown.
groups: strands only blend between guides of one group. Each guide is one side; the other is its mirror image. sp: how much of the roots' distance from each other is left along the strand."""


def slant(ln, az):
    """how much longer the way straight up from the hairline is than the way across it: 1 where the line runs level, 2 and more down the temples"""
    import numpy as np

    ln = np.array(ln, float)
    a = np.arange(0, 181.0)
    z = np.interp(a, ln[:, 0], ln[:, 1])
    z = np.convolve(np.pad(z, 6, mode="edge"), np.ones(13) / 13, "valid")
    return np.interp(az, a, np.sqrt(1 + (np.gradient(z) / (8.5 * np.pi / 180)) ** 2))


LINE = [
    (0, 7.7),
    (25, 7.4),
    (42, 5.6),
    (54, 3.4),
    (62, 2.0),
    (68, 0.2),
    (73, -1.6),
    (78, -0.4),
    (84, 0.9),
    (95, 1.0),
    (108, -0.6),
    (122, -4.0),
    (142, -7.6),
    (180, -8.6),
]
STYLES = {}


def guided_style(part, guides, **changes):
    """Guide coordinates in cm relative to the eye plane and ear centre."""
    if len(guides) < 4 or any(len(path) < 3 for path in guides):
        raise ValueError("Supply at least four guide paths with at least three control points each")
    return dict(dict(part=part, groups={"main": dict(pts=guides, sp=0.5)},
                     thick=0.5, clump=0.5, rough=0.2, fly=0.015), **changes)

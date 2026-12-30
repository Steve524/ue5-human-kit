"""sheets.py <folder> [<work> <who>]: checks a character's drawings before any 3D work, and with <work> <who> lays them out the way the other scripts expect.
<folder> is what the ue5-portrait skill makes: portrait, portrait-bald, body, body-bald, body-bald-sculpt (.png), each either one wide sheet or one picture for each view (portrait-front.png, body-bald-back.png, ...). portrait-bald.png and body-bald.png may be sheets while the others are single pictures. Where both are there, each single picture is also held against the wide sheet.
Prints one line for each check, FIX first. Writes <work>/refs/<who>_{face,body}.png, refs/bald/..., refs/sculpt/<who>_body.png (bodyfit.py takes her shape from it), and starts roster/<who>.py. Ends with 1 if anything needs fixing."""

import sys, os, pprint, numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path += [HERE, HERE + "/bench"]
import lm, limbs, outline, fitnative

HEADS, FIGURES = ("front", "three", "side"), ("front", "three", "side", "back")
FACE_H, BODY_H = 887, 1024  # the sizes the scripts were tuned on
LOG = []


def tell(ok, what, found, fix=""):
    LOG.append((bool(ok), what, found, fix))


def paper(im):
    return np.median(
        np.concatenate([im[:12].reshape(-1, 3), im[:, :6].reshape(-1, 3), im[:, -6:].reshape(-1, 3)]), 0
    )


def groups(im, n):
    """the n widest groups of columns with somebody in them; the shoulders of neighbouring heads may touch lower down, so ever fewer rows are looked at"""
    m = limbs.mask(im)
    h = len(m)
    for part in (0.92, 0.8, 0.7, 0.6, 0.5):
        row = (m[: int(h * part)].sum(0) > 0.014 * h).astype("u1")[None]
        if fitnative.LIB is not None:
            closed = fitnative.morph_close(row, 9, 1)[0]
        else:
            closed = cv2.morphologyEx(row, cv2.MORPH_CLOSE, np.ones((1, 9)))[0]
        g = limbs.segs(closed)
        g = sorted(sorted(g, key=lambda s: s[0] - s[1])[:n])
        if len(g) == n and min(b - a for a, b in g) > 0.25 * max(b - a for a, b in g):
            return g
    return None


def load(folder, name, views, wide=False):
    """-> the pictures of the views, and the columns where a wide sheet was cut"""
    f = [f"{folder}/{name}-{v}.png" for v in views]
    if not wide and all(map(os.path.exists, f)):
        return [cv2.imread(p) for p in f], None
    im = cv2.imread(f"{folder}/{name}.png")
    if im is None:
        tell(False, name, "missing", f"draw {name}.png or {name}-<view>.png")
        return None, None
    g = groups(im, len(views))
    if g is None:
        tell(False, name, f"no {len(views)} separate figures found", "leave clear paper between the views")
        return None, None
    e = [0] + [int((a[1] + b[0]) // 2) for a, b in zip(g, g[1:])] + [im.shape[1]]
    return [im[:, a:b] for a, b in zip(e, e[1:])], e


def turned(M):
    return (
        np.degrees(np.arctan2(M[0, 2], M[2, 2])),
        np.degrees(np.arcsin(-M[1, 2])),
        np.degrees(np.arctan2(M[1, 0], M[1, 1])),
    )


def even(name, im, P):
    """light on both cheeks, and under the jaw against the cheeks"""
    if fitnative.LIB is not None:
        L = fitnative.gauss2d_aniso(fitnative.bgr_to_lab(im), 4.0)[..., 0].astype(float)
    else:
        L = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 4), cv2.COLOR_BGR2LAB)[..., 0].astype(float)
    at = lambda x, y: L[int(np.clip(y, 0, len(L) - 1)), int(np.clip(x, 0, L.shape[1] - 1))]
    a, b = at(*P[50, :2]), at(*P[280, :2])
    d = abs(a - b) / max(a, b)
    tell(
        d < 0.07,
        f"{name} light, left against right cheek",
        f"{d:.0%} apart",
        "light it evenly from the front",
    )
    h = P[152, 1] - P[10, 1]
    n = np.median(
        [at(P[152, 0] + x * h, P[152, 1] + y * h) for x in (-0.08, 0, 0.08) for y in (0.08, 0.12, 0.16)]
    )
    d = 1 - n / ((a + b) / 2)
    tell(
        d < 0.20,
        f"{name} shade under the jaw",
        f"{d:.0%} darker than the cheeks",
        "no shadow under the jaw: the paint is taken from here",
    )


def heads(name, V):
    """The finder reads a turn as some .87 of what it is and a tilt some 4 degrees too high (measured on ten pictures of known angle), so this only finds what is clearly off."""
    F = [lm.find(v) for v in V]
    way = 0
    if F[0] is None or F[1] is None:
        tell(False, name, "no face found", "draw the front and three-quarter faces larger and clearer")
        return None
    y, p, r = turned(F[0][1])
    P = F[0][0]
    tell(abs(y / 0.87) < 4, f"{name} front turned", f"{y / 0.87:+.0f} degrees", "straight into the camera")
    tell(abs(p - 4) < 6, f"{name} front tilted", f"{p - 4:+.0f} degrees", "level head, camera at eye height")
    tell(abs(r) < 2.5, f"{name} front leaning", f"{r:+.1f} degrees", "eyes on one level")
    t = turned(F[1][1])[0] / 0.87
    tell(
        26 < abs(t) < 53,
        f"{name} three-quarter turned",
        f"{abs(t):.0f} degrees",
        "30 to 45 degrees; the fit finds the exact turn itself",
    )
    way = np.sign(t)
    m = limbs.mask(V[2])
    h = len(m)
    s = F[2] and np.sign(turned(F[2][1])[0])
    s is not None and tell(
        s == way,
        f"{name} profile",
        "faces the same way as the three-quarter view" if s == way else "faces the other way",
        "all views turn the same way",
    )
    tell(
        way > 0, f"{name} facing", "to the right" if way > 0 else "to the left", "every character faces right"
    )
    tall = P[152, 1] - P[10, 1]
    tell(
        tall > 420,
        f"{name} size",
        f"forehead to chin {tall:.0f} pixels",
        "one picture for each view, 700 or more",
    )
    crown = [int(np.nonzero(limbs.mask(v).sum(1) > 8)[0][0]) for v in V]
    k = [c / len(v) for c, v in zip(crown, V)]
    tell(
        min(crown) > 4,
        f"{name} crown",
        f"{min(crown)} pixels of paper above",
        "the whole crown with paper above it",
    )
    q = F[1][0]
    b = (q[152, 1] - q[10, 1]) / len(V[1]) / (tall / len(V[0]))
    tell(
        abs(b - 1) < 0.06,
        f"{name} scale, three-quarter against front",
        f"{b:.2f}",
        "same scale in every view",
    )
    even(name, V[0], P)
    return dict(left=way < 0, turn=abs(t), tall=tall / len(V[0]))


def _cc_main(im):
    m = limbs.mask(im)
    if fitnative.LIB is not None:
        n, l, s = fitnative.cc2d_with_stats(m)
    else:
        n, l, s, _ = cv2.connectedComponentsWithStats(m)
    return np.isin(l, [i for i in range(1, n) if s[i, 4] > 0.02 * m.sum() and s[i, 3] > 0.02 * len(im)])


def bodies(name, V):
    H = []
    for v, im in zip(FIGURES, V):
        m = _cc_main(im)
        y = np.nonzero(m.sum(1) > 3)[0]
        H.append((y[-1] - y[0]) / len(im))
        tell(
            y[0] > 3 and y[-1] < len(im) - 4,
            f"{name} {v}",
            "whole" if y[0] > 3 and y[-1] < len(im) - 4 else "cut off or touching the edge",
            "crown to feet with paper around",
        )
        if v in ("front", "back"):  # paper between arm and trunk, from the armpit down
            t = y[-1] - y[0]
            free = [len(limbs.segs(m[int(y[0] + q * t)])) >= 3 for q in np.arange(0.30, 0.46, 0.01)]
            tell(
                np.mean(free) > 0.7,
                f"{name} {v} arms",
                f"clear of the body on {np.mean(free):.0%} of the rows from ribs to hips",
                "hold the arms 20 to 30 degrees out, paper visible from armpit to hand",
            )
    pale = max(outline.cut(im, white=True).sum() / outline.cut(im).sum() for im in V) > 1.03
    tell(
        not pale,
        f"{name} clothes against paper",
        "pale clothes run into the paper" if pale else "clear",
        "for an outfit with white or cream, paper in a colour she does not wear, such as light blue",
    )
    tell(
        max(H) - min(H) < 0.03 * max(H),
        f"{name} scale",
        f"figures differ by {(max(H) - min(H)) / max(H):.1%} in height",
        "same height in every view",
    )
    return pale


def check_paper(name, V):
    d = max(np.abs(im[:12].reshape(-1, 3) - paper(im)).mean() for im in V)
    tell(d < 6, f"{name} paper", f"uneven by {d:.1f} of 255", "plain paper, no vignette, props or shadow")


def strip(V, h):
    """the views side by side on one sheet h pixels high, and where they meet"""
    q = [
        cv2.resize(
            v,
            (round(v.shape[1] * h / len(v)), h),
            interpolation=cv2.INTER_AREA if len(v) > h else cv2.INTER_CUBIC,
        )
        for v in V
    ]
    return np.hstack(q), tuple(int(x) for x in np.cumsum([0] + [v.shape[1] for v in q]))


def widths(im):
    """how wide she is at the head and from the hips down, where the arms do not matter, in hundredths of her height"""
    m = _cc_main(im)
    y = np.nonzero(m.sum(1) > 3)[0]
    t = y[-1] - y[0]
    qs = np.r_[np.arange(0.02, 0.13, 0.01), np.arange(0.58, 0.96, 0.02)]
    if fitnative.LIB is not None:
        return fitnative.silhouette_widths(m.astype("u1"), int(y[0]), int(t), qs)
    o = []
    for q in qs:
        x = limbs.segs(m[int(y[0] + q * t)])
        o.append((x[-1][1] - x[0][0]) / t * 100 if x else np.nan)
    return np.array(o)


def depth(im, side):
    """side view: front to back of the thighs and calves, and how far the glutes stand out from the thigh. Front and back: the hips between the arms. In hundredths of her height; nan where an arm or hand touches."""
    im = cv2.resize(im, None, fx=2000 / len(im), fy=2000 / len(im), interpolation=cv2.INTER_CUBIC)
    m = _cc_main(im)
    y = np.nonzero(m.sum(1) > 8)[0]
    t = y[-1] - y[0]
    if fitnative.LIB is not None:
        return fitnative.silhouette_depths(m.astype("u1"), int(y[0]), int(t), bool(side))
    row = lambda q: [
        (a / t * 100, b / t * 100) for a, b in limbs.segs(m[int(y[0] + q * t)]) if b - a > 0.012 * t
    ]
    if side:
        back = lambda q: row(q)[0][0]
        return np.array(
            [row(q)[-1][1] - row(q)[0][0] for q in (0.60, 0.63, 0.66, 0.70, 0.75, 0.80)]
            + [max(map(back, np.arange(0.55, 0.66, 0.01))) - min(map(back, np.arange(0.42, 0.58, 0.01)))]
        )
    return np.array(
        [r[1][1] - r[1][0] if len(r) == 3 else np.nan for r in map(row, (0.44, 0.46, 0.48, 0.50, 0.52))]
    )


def same(folder, name, views):
    """single pictures against the approved wide sheet they were redrawn from: same face, same build. Two different young women's fronts are only 1.0 apart, hence the narrow limit."""
    if not os.path.exists(f"{folder}/{name}.png"):
        return
    W, _ = load(folder, name, views, True)
    for v, w in zip(views, W or []):
        p = f"{folder}/{name}-{v}.png"
        if not os.path.exists(p):
            continue
        im = cv2.imread(p)
        if views is HEADS:
            a, b = lm.find(w), lm.find(im)
            if a is None or b is None:
                print("eye ", f"{name}-{v}: no face found, lay it over the sheet and judge by eye")
                continue
            t = turned(a[1])[0] - turned(b[1])[0]
            a, b = a[0][:468, :2], b[0][:468, :2]
            a, b = a - a.mean(0), b - b.mean(0)
            k = (a * b).sum() / (b * b).sum()
            e = np.linalg.norm(a - b * k, axis=1).mean() / np.ptp(a[:, 1]) * 100
            tell(
                e < (1.5 if v == "side" else 0.6) and abs(t) < 4,
                f"{name}-{v} against the sheet",
                f"features {e:.1f}% of the face's height apart, turn {t:+.0f} degrees",
                "same features, same angle: redraw from the sheet",
            )
        else:
            d = widths(im) - widths(w)
            tell(
                np.nanmedian(np.abs(d)) < 0.8 and np.nanpercentile(np.abs(d), 90) < 2,
                f"{name}-{v} against the sheet",
                f"head and legs differ by {np.nanmedian(np.abs(d)):.1f}, nine tenths of them by less than {np.nanpercentile(np.abs(d), 90):.1f} hundredths of the height",
                "same build: redraw from the sheet",
            )
            a, b = depth(w, v == "side"), depth(im, v == "side")
            g = b / a - 1
            if np.isnan(g).all():
                print("eye ", f"{name}-{v}: the arms touch the hips, measure them by hand")
                continue
            what = "thigh depth and glutes" if v == "side" else "hips"
            worst = g[np.nanargmax(np.abs(g))]
            tell(
                not np.any((np.abs(g) >= 0.05) & (np.abs(b - a) > 0.5)),
                f"{name}-{v} {what}",
                f"at worst {worst * 100:+.0f}% of the sheet's",
                "same body: redraw from the sheet and keep what an arm used to cover as full as it was",
            )


def main(folder, work=None, who=None):
    S = {}
    for n, views in (
        ("portrait", HEADS),
        ("portrait-bald", HEADS),
        ("body", FIGURES),
        ("body-bald", FIGURES),
    ):
        S[n], _ = load(folder, n, views)
        same(folder, n, views)
    A = {n: S[n] and (check_paper(n, S[n]), heads(n, S[n]))[1] for n in ("portrait", "portrait-bald")}
    pale = [S[n] and (check_paper(n, S[n]), bodies(n, S[n]))[1] for n in ("body", "body-bald")]
    a, b = A.values()
    if a and b:
        tell(
            a["left"] == b["left"],
            "portrait and portrait-bald",
            "face the same way" if a["left"] == b["left"] else "face different ways",
            "edit the finished portrait, do not draw it anew",
        )
        tell(
            abs(a["tall"] / b["tall"] - 1) < 0.04,
            "portrait and portrait-bald scale",
            f"{a['tall'] / b['tall']:.2f}",
            "same framing",
        )
        tell(
            abs(a["turn"] - b["turn"]) < 6,
            "portrait and portrait-bald three-quarter",
            f"turned {a['turn']:.0f} and {b['turn']:.0f} degrees",
            "the same turn in both",
        )
    S["body-bald-sculpt"], _ = load(folder, "body-bald-sculpt", FIGURES, True)
    S["body-bald-sculpt"] and bodies("body-bald-sculpt", S["body-bald-sculpt"])
    for ok, what, found, fix in sorted(LOG, key=lambda l: l[0]):
        print("ok  " if ok else "FIX ", what + ":", found, "" if ok else "-> " + fix)
    bad = sum(not l[0] for l in LOG)
    print(len(LOG), "checks,", bad, "to fix")
    if work and not bad:
        if not (all(S.values()) and a and b):
            sys.exit("not laid out: views missing")
        p = f"{HERE}/roster/{who}.py"
        R = {}
        [os.makedirs(work + "/refs/" + d, exist_ok=True) for d in ("bald", "sculpt")]
        if os.path.exists(p):
            sys.exit(f"{p} is there already; take it away first to start over")
        for n, f, h in (
            ("portrait", f"{who}_face", FACE_H),
            ("portrait-bald", f"bald/{who}_face", FACE_H),
            ("body", f"{who}_body", BODY_H),
            ("body-bald", f"bald/{who}_body", BODY_H),
            ("body-bald-sculpt", f"sculpt/{who}_body", BODY_H),
        ):
            im, R[n] = strip(S[n], h)
            cv2.imwrite(f"{work}/refs/{f}.png", im)
        d = dict(
            drawings=os.path.abspath(folder).replace("\\", "/"),
            faces_left=bool(a["left"]),
            white_sheet=bool(any(pale)),
            edges_hair=R["portrait"],
            edges_bald=R["portrait-bald"],
        )
        open(p, "w", encoding="utf8", newline="\n").write(
            "{\n" + "".join(f" {k!r}: {pprint.pformat(v)},\n" for k, v in d.items()) + "}\n"
        )
        print("laid out in", work + "/refs, started", p)
    return bad


if __name__ == "__main__":
    sys.exit(1 if main(*sys.argv[1:]) else 0)

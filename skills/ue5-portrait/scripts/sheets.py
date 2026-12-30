"""Check portrait and body drawings without modifying the package."""

import argparse
import importlib.util
import itertools
import os
from pathlib import Path

import cv2
import numpy as np


def _load_native():
    path = Path(__file__).resolve().parent / "portraitnative.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("portraitnative", path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod if getattr(mod, "LIB", None) is not None else None


_NATIVE = _load_native()


def _median_bgr(samples):
    if _NATIVE is not None:
        return _NATIVE.median_u8_3(samples)
    return np.median(samples, 0)


def mask(im):
    bg = _median_bgr(np.concatenate([im[:40].reshape(-1, 3), im[:, :6].reshape(-1, 3)]))
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    b = cv2.cvtColor(np.uint8([[bg]]), cv2.COLOR_BGR2LAB)[0, 0]
    if _NATIVE is not None:
        m = _NATIVE.mask_threshold(lab, b)
        m = _NATIVE.morph_open(m, 3, 3)
        return _NATIVE.morph_close(m, 5, 5)
    lab_i = lab.astype(int)
    d = np.abs(lab_i - b.astype(int))
    m = ((d[..., 0] * 0.7 + d[..., 1] * 1.6 + d[..., 2] * 1.6) > 24).astype("u1")
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3)))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5)))


def segs(r):
    if _NATIVE is not None:
        return _NATIVE.segs(r, 4)
    d = np.diff(np.r_[0, r.astype(int), 0])
    a, b = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    return [(x, y) for x, y in zip(a, b) if y - x > 4]


def cut(img, tol=20, white=False):
    """person against plain paper; the soft shadow under the feet is paper too (same hue, only darker)"""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    e = np.concatenate([lab[:12].reshape(-1, 3), lab[:, :8].reshape(-1, 3), lab[:, -8:].reshape(-1, 3)])
    p = _median_bgr(e)
    if _NATIVE is not None:
        m = _NATIVE.cut_threshold(lab, p, tol)
        m = _NATIVE.morph_open(m, 3, 3)
        m = _NATIVE.morph_close(m, 5, 5)
    else:
        d = lab.astype(int) - p.astype(int)
        m = (
            (np.abs(d[..., 1:]).sum(2) > 9)
            | (d[..., 0] < -45)
            | (np.abs(d[..., 0]) * 0.35 + np.abs(d[..., 1:]).sum(2) > tol)
        )
        m = cv2.morphologyEx(m.astype("u1"), cv2.MORPH_OPEN, np.ones((3, 3)))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5)))
    if not white:
        return m
    # white cloth on cream: whatever the paper cannot reach from the edges without crossing a drawn line is person too
    g = cv2.bilateralFilter(img, 7, 18, 5)
    h, w = m.shape
    f = np.zeros((h + 2, w + 2), "u1")
    f[1:-1, 1:-1] = m
    for x in range(4, w, 40):
        for y in (3, h - 4):
            if f[y + 1, x + 1] == 0:
                cv2.floodFill(
                    g, f, (x, y), 0, (2, 2, 2), (2, 2, 2), 4 | cv2.FLOODFILL_MASK_ONLY | (2 << 8)
                )
    r = (f[1:-1, 1:-1] != 2).astype("u1")
    if _NATIVE is not None:
        r = _NATIVE.morph_open(r, 5, 5)
    else:
        r = cv2.morphologyEx(r, cv2.MORPH_OPEN, np.ones((5, 5)))
    r[: int(0.2 * h)] = 0
    r[int(0.47 * h) :] = 0  # shirt only: lower down it would close the gap between the legs
    return np.maximum(m, r)


def find(img, detector):
    """478 x (x,y,z) in pixels of img, or None; tries paddings for tight or side views"""
    import mediapipe as mp

    w = img.shape[1]
    for s in (0, 0.25, 0.5):
        p = int(s * w)
        im = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_REPLICATE)
        r = detector.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(im, cv2.COLOR_BGR2RGB).copy())
        )
        if r.face_landmarks:
            H, W = im.shape[:2]
            return np.array(
                [[q.x * W - p, q.y * H - p, q.z * W] for q in r.face_landmarks[0]]
            ), r.facial_transformation_matrixes[0]
    return None


HEADS, FIGURES = ("front", "three", "side"), ("front", "three", "side", "back")
LOG = []


def tell(ok, what, found, fix=""):
    LOG.append((bool(ok), what, found, fix))


def paper(im):
    return _median_bgr(
        np.concatenate([im[:12].reshape(-1, 3), im[:, :6].reshape(-1, 3), im[:, -6:].reshape(-1, 3)])
    )


def groups(im, n):
    """the n widest groups of columns with somebody in them; the shoulders of neighbouring heads may touch lower down, so ever fewer rows are looked at"""
    m = mask(im)
    h = len(m)
    for part in (0.92, 0.8, 0.7, 0.6, 0.5):
        if _NATIVE is not None:
            col = _NATIVE.col_active(m, int(h * part), 0.014 * h)
            g = segs(_NATIVE.morph_close(col[None], 9, 1)[0])
        else:
            g = segs(
                cv2.morphologyEx(
                    (m[: int(h * part)].sum(0) > 0.014 * h).astype("u1")[None],
                    cv2.MORPH_CLOSE,
                    np.ones((1, 9)),
                )[0]
            )
        g = sorted(sorted(g, key=lambda s: s[0] - s[1])[:n])
        if len(g) == n and min(b - a for a, b in g) > 0.25 * max(b - a for a, b in g):
            return g
    return None


def load(folder, name, views, wide=False):
    """-> the pictures of the views, and the columns where a wide sheet was cut"""
    f = [f"{folder}/{name}-{v}.png" for v in views]
    if not wide and any(map(os.path.exists, f)):
        images = []
        for p in f:
            im = cv2.imread(p) if os.path.isfile(p) else None
            if im is None:
                tell(False, Path(p).name, "missing or unreadable", "supply all single views")
                return None, None
            images.append(im)
        return images, None
    im = cv2.imread(f"{folder}/{name}.png")
    if im is None:
        tell(False, name, "missing", f"draw {name}.png or {name}-<view>.png")
        return None, None
    g = groups(im, len(views))
    if g is None:
        tell(
            False, name, f"no {len(views)} separate figures found", "leave clear paper between the views"
        )
        return None, None
    e = [0] + [int((a[1] + b[0]) // 2) for a, b in itertools.pairwise(g)] + [im.shape[1]]
    return [im[:, a:b] for a, b in itertools.pairwise(e)], e


def turned(M):
    if _NATIVE is not None:
        return _NATIVE.turned(np.asarray(M, dtype=np.float32))
    return (
        np.degrees(np.arctan2(M[0, 2], M[2, 2])),
        np.degrees(np.arcsin(-M[1, 2])),
        np.degrees(np.arctan2(M[1, 0], M[1, 1])),
    )


def even(name, im, P):
    """light on both cheeks, and under the jaw against the cheeks"""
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


def heads(name, V, detector):
    """The finder reads a turn as some .87 of what it is and a tilt some 4 degrees too high (measured on ten pictures of known angle), so this only finds what is clearly off."""
    F = [find(v, detector) for v in V]
    way = 0
    if F[0] is None or F[1] is None:
        tell(False, name, "no face found", "draw the front and three-quarter faces larger and clearer")
        return None
    y, p, r = turned(F[0][1])
    P = F[0][0]
    tell(
        abs(y / 0.87) < 4, f"{name} front turned", f"{y / 0.87:+.0f} degrees", "straight into the camera"
    )
    tell(
        abs(p - 4) < 6,
        f"{name} front tilted",
        f"{p - 4:+.0f} degrees",
        "level head, camera at eye height",
    )
    tell(abs(r) < 2.5, f"{name} front leaning", f"{r:+.1f} degrees", "eyes on one level")
    t = turned(F[1][1])[0] / 0.87
    tell(26 < abs(t) < 53, f"{name} three-quarter turned", f"{abs(t):.0f} degrees", "aim for 45 degrees")
    way = np.sign(t)
    s = F[2] and np.sign(turned(F[2][1])[0])
    s is not None and tell(
        s == way,
        f"{name} profile",
        "faces the same way as the three-quarter view" if s == way else "faces the other way",
        "all views turn the same way",
    )
    tell(
        way > 0,
        f"{name} facing",
        "to the right" if way > 0 else "to the left",
        "every character faces right",
    )
    tall = P[152, 1] - P[10, 1]
    tell(
        tall > 420,
        f"{name} size",
        f"forehead to chin {tall:.0f} pixels",
        "one picture for each view, 700 or more",
    )
    crown = [int(np.nonzero(mask(v).sum(1) > 8)[0][0]) for v in V]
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
    return {"left": way < 0, "turn": abs(t), "tall": tall / len(V[0])}


def bodies(name, V):
    H = []
    for v, im in zip(FIGURES, V):
        m = mask(im)
        n, l, s, _ = cv2.connectedComponentsWithStats(m)
        m = np.isin(l, [i for i in range(1, n) if s[i, 4] > 0.02 * m.sum() and s[i, 3] > 0.02 * len(im)])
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
            free = [len(segs(m[int(y[0] + q * t)])) >= 3 for q in np.arange(0.30, 0.46, 0.01)]
            tell(
                np.mean(free) > 0.7,
                f"{name} {v} arms",
                f"clear of the body on {np.mean(free):.0%} of the rows from ribs to hips",
                "hold the arms 20 to 30 degrees out, paper visible from armpit to hand",
            )
    pale = max(cut(im, white=True).sum() / cut(im).sum() for im in V) > 1.03
    tell(
        not pale,
        f"{name} clothes against paper",
        "pale clothes run into the paper" if pale else "clear",
        "for an outfit with white or cream, paper in a colour absent from the outfit, such as light blue",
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
    tell(
        d < 6, f"{name} paper", f"uneven by {d:.1f} of 255", "plain paper, no vignette, props or shadow"
    )


def widths(im):
    """width at the head and from the hips down, where the arms do not matter, in hundredths of total height"""
    m = mask(im)
    n, l, s, _ = cv2.connectedComponentsWithStats(m)
    m = np.isin(l, [i for i in range(1, n) if s[i, 4] > 0.02 * m.sum() and s[i, 3] > 0.02 * len(im)])
    y = np.nonzero(m.sum(1) > 3)[0]
    t = y[-1] - y[0]
    o = []
    for q in np.r_[np.arange(0.02, 0.13, 0.01), np.arange(0.58, 0.96, 0.02)]:
        x = segs(m[int(y[0] + q * t)])
        o.append((x[-1][1] - x[0][0]) / t * 100 if x else np.nan)
    return np.array(o)


def depth(im, side):
    """side view: front to back of the thighs and calves, and how far the glutes stand out from the thigh. Front and back: the hips between the arms. In hundredths of total height; nan where an arm or hand touches."""
    im = cv2.resize(im, None, fx=2000 / len(im), fy=2000 / len(im), interpolation=cv2.INTER_CUBIC)
    m = mask(im)
    n, l, s, _ = cv2.connectedComponentsWithStats(m)
    m = np.isin(l, [i for i in range(1, n) if s[i, 4] > 0.02 * m.sum() and s[i, 3] > 0.02 * len(im)])
    y = np.nonzero(m.sum(1) > 8)[0]
    t = y[-1] - y[0]
    row = lambda q: [
        (a / t * 100, b / t * 100) for a, b in segs(m[int(y[0] + q * t)]) if b - a > 0.012 * t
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


def same(folder, name, views, detector):
    """single pictures against the approved wide sheet they were redrawn from: same face, same build. Two different young women's fronts are only 1.0 apart, hence the narrow limit."""
    if not os.path.exists(f"{folder}/{name}.png"):
        return
    W, _ = load(folder, name, views, True)
    for v, w in zip(views, W or []):
        p = f"{folder}/{name}-{v}.png"
        if not os.path.exists(p):
            continue
        im = cv2.imread(p)
        if im is None:
            continue
        if views is HEADS:
            a, b = find(w, detector), find(im, detector)
            if a is None or b is None:
                print("eye ", f"{name}-{v}: no face found, lay it over the sheet and judge by eye")
                continue
            t = turned(a[1])[0] - turned(b[1])[0]
            a, b = a[0][:468, :2], b[0][:468, :2]
            if _NATIVE is not None:
                e = _NATIVE.procrustes_error(a, b)
            else:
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


def main(folder, detector):
    LOG.clear()
    A = {}
    for n in ("portrait", "portrait-bald", "body", "body-bald", "body-bald-sculpt"):
        views = HEADS if n.startswith("portrait") else FIGURES
        images, _ = load(folder, n, views, n == "body-bald-sculpt")
        if images is None:
            continue
        try:
            check_paper(n, images)
            if views is HEADS:
                A[n] = heads(n, images, detector)
            else:
                bodies(n, images)
            if n != "body-bald-sculpt":
                same(folder, n, views, detector)
        except (IndexError, cv2.error):
            tell(False, n, "unmeasurable view", "check for blank, cropped or broken outlines")
    a, b = A.get("portrait"), A.get("portrait-bald")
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
    for ok, what, found, fix in sorted(LOG, key=lambda l: l[0]):
        print("ok  " if ok else "FIX ", what + ":", found, "" if ok else "-> " + fix)
    bad = sum(not l[0] for l in LOG)
    print(len(LOG), "checks,", bad, "to fix")
    return int(bool(bad))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", required=True, type=Path, help="MediaPipe face_landmarker.task")
    args = parser.parse_args()
    if not args.folder.is_dir():
        parser.error("Choose a character folder")
    if not args.model.is_file():
        parser.error("Missing Face Landmarker model. See CHECK.md")
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(args.model.resolve())),
        num_faces=1,
        min_face_detection_confidence=0.1,
        min_face_presence_confidence=0.1,
        output_facial_transformation_matrixes=True,
    )
    with vision.FaceLandmarker.create_from_options(options) as detector:
        raise SystemExit(main(args.folder, detector))

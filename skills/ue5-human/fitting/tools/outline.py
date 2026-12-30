"""outline.py: silhouettes of the standing figures of a body turnaround, or of a render laid out the same way. figure(img,box) -> scale (px per unit height sole..chin), rows of runs [(x0,x1)...].
Heights are counted from the sole in parts of the height of the chin, so hair does not matter."""

import importlib.util
from pathlib import Path
import numpy as np, cv2


def _load_native():
    path = Path(__file__).resolve().parent / "fitnative.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("fitnative", path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod if getattr(mod, "LIB", None) is not None else None


_NATIVE = _load_native()


def cut(img, tol=20, white=False):
    """person against plain paper; the soft shadow under the feet is paper too (same hue, only darker)"""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    e = np.concatenate([lab[:12].reshape(-1, 3), lab[:, :8].reshape(-1, 3), lab[:, -8:].reshape(-1, 3)])
    p = _NATIVE.median_u8_3(e) if _NATIVE is not None else np.median(e, 0)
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
                cv2.floodFill(g, f, (x, y), 0, (2, 2, 2), (2, 2, 2), 4 | cv2.FLOODFILL_MASK_ONLY | (2 << 8))
    r = (f[1:-1, 1:-1] != 2).astype("u1")
    if _NATIVE is not None:
        r = _NATIVE.morph_open(r, 5, 5)
    else:
        r = cv2.morphologyEx(r, cv2.MORPH_OPEN, np.ones((5, 5)))
    r[: int(0.2 * h)] = 0
    r[int(0.47 * h) :] = 0  # her shirt only: lower down it would close the gap between the legs
    return np.maximum(m, r)


def runs(r, least=4):
    if _NATIVE is not None:
        return _NATIVE.segs(r, least)
    d = np.diff(np.r_[0, r.astype(int), 0])
    a, b = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    return [(int(x), int(y)) for x, y in zip(a, b) if y - x >= least]


def panels(m, n=4):
    """the n widest groups of columns with somebody in them"""
    k, l, s, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((3, 3))))
    o = np.argsort(-s[1:, 4])[:n] + 1
    b = sorted((int(s[i, 0]), int(s[i, 0] + s[i, 2]), int(s[i, 1]), int(s[i, 1] + s[i, 3])) for i in o)
    return b


if __name__ == "__main__":
    import sys
    from roster import table

    for w in sys.argv[1:]:
        im = cv2.imread(f"refs/{w}_body.png")
        m = cut(im, white=table("white_sheet")[w])
        cv2.imwrite(f"shots/mask_{w}.jpg", m * 255)
        print(w, im.shape, panels(m))

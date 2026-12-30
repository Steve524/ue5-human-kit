"""make.py <round>: what the reviewers get in review/r<round>: <who>_{face,body}.png strips and one enlarged pair (drawing left, render right) for each of the seven views"""

import sys, os, cv2, numpy as np

sys.path.append(".")
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from roster import table
import fitnative

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = f"review/r{sys.argv[1]}"
os.makedirs(R, exist_ok=True)
fit = lambda i, h: cv2.resize(
    i,
    (int(i.shape[1] * h / i.shape[0]), h),
    interpolation=cv2.INTER_AREA if i.shape[0] > h else cv2.INTER_CUBIC,
)
E = table("edges_hair")


def place(im, top, sole, cx, W=640, H=1400):
    s = (H - 60) / (sole - top)
    M = np.float32([[s, 0, W / 2 - cx * s], [0, s, 30 - top * s]])
    return cv2.warpAffine(
        cv2.GaussianBlur(im, (0, 0), 0.45 / s) if s < 1 else im,
        M,
        (W, H),
        flags=cv2.INTER_LINEAR if s < 1 else cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


sys.path.insert(0, ".")
import lm


def framed(d, r, v, prev, right=True):
    """the render in the drawing's framing: one scale for all three views, from the front view's eyes and face height"""
    H, W = d.shape[:2]
    k = 1100 / H
    out = (int(W * k), 1100)
    bg = lambda im: (
        np.abs(fitnative.gauss2d_aniso(im.astype("f4"), 2.0) - im[3:12, 3:12].reshape(-1, 3).mean(0)).sum(2) > 75
        if fitnative.LIB is not None
        else np.abs(cv2.GaussianBlur(im, (0, 0), 2).astype(int) - im[3:12, 3:12].reshape(-1, 3).mean(0)).sum(2) > 75
    )
    if v != "side":
        a, b = lm.find(d)[0][:468, :2] * k, lm.find(r)[0][:468, :2]
        use = [33, 133, 362, 263, 10, 152, 1, 234, 454]
        a, b = a[use], b[use]
    if v == "front":
        s = np.linalg.norm(a - a.mean(0), axis=1).sum() / np.linalg.norm(b - b.mean(0), axis=1).sum()
    else:
        s = prev[0]
    if v != "side":
        t = a.mean(0) - b.mean(0) * s
    else:
        q = []
        for im in (
            cv2.resize(d, out),
            cv2.resize(r, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC),
        ):
            m = bg(im)
            top = np.nonzero(m.sum(1) > 12)[0][0]
            band = m[top + 300 : top + 620]
            x = np.nonzero(band.sum(0) > 5)[0]
            q.append((x.max() if right else x.min(), top))
        t = np.array(q[0], float) - q[1]
    return s, cv2.warpAffine(
        cv2.GaussianBlur(r, (0, 0), 0.4 / s) if s < 1 else r,
        np.float32([[s, 0, t[0]], [0, s, t[1]]]),
        out,
        flags=cv2.INTER_LINEAR if s < 1 else cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


for w in sys.argv[2:]:
    f = cv2.imread(f"refs/{w}_face.png")
    P = [cv2.imread(f"shots/port_{w}_{v}.png") for v in ("front", "three", "side")]
    cv2.imwrite(f"{R}/{w}_face.png", np.hstack([fit(p, 700) for p in P]))
    q = []
    S_ = None
    for i, (v, p) in enumerate(zip(("front", "three", "side"), P)):
        d = f[:, E[w][i] : E[w][i + 1]]
        S_ = framed(d, p, v, S_, right=not table("faces_left")[w])
        cv2.imwrite(
            f"{R}/{w}_face_{v}.png", np.hstack([fit(d, 1100), np.full((1100, 16, 3), 0, "u1"), S_[1]])
        )
    for v in ("front", "three", "side", "back"):
        d = cv2.imread(f"ward/{w}_01_{v}.png")
        c = cv2.imread(f"ward/{w}_01_{v}_c.png", 0)
        y, x = np.nonzero((c > 0) & (c != 9))
        D = place(d, y.min(), y.max(), (np.percentile(x, 1) + np.percentile(x, 99)) / 2)
        r = cv2.imread(f"shots/o01_{w}_{v}.png")
        b = np.abs(r.astype(int) - r[5, 5]).sum(2) > 40
        y, x = np.nonzero(b[: int(len(b) * 0.985)])
        r = place(r, y.min(), y.max(), (np.percentile(x, 1) + np.percentile(x, 99)) / 2)
        q.append(r)
        cv2.imwrite(f"{R}/{w}_body_{v}.png", np.hstack([D, np.zeros((1400, 16, 3), "u1"), r]))
    cv2.imwrite(f"{R}/{w}_body.png", np.hstack([fit(x, 1200) for x in q]))
print("made", len(os.listdir(R)))

"""neckflat.py <work> <who..>: the drawn shade under her chin, the jaw's dirty edge and the seam to the chest taken out of the face paint. Between the lower edge of her face and her chest the colour runs evenly from one to the other; the skin's grain stays. Changes tex/<who>_face_r9.png in place; run once after wardrobe.py skin, before toning (facetone.py)."""

import sys, os, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fitnative

os.chdir(sys.argv[1])
st = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
S = 512
LIN = lambda c: np.where(c > 10.3, ((np.maximum(c, 0) / 255 + 0.055) / 1.055) ** 2.4, c / 255 / 12.92)
SRGB = lambda c: np.where(c > 0.0031308, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055, c * 12.92) * 255
x = np.linspace(0, 1, S)
top = np.interp(
    np.abs(x - 0.5),
    [0, 0.06, 0.12, 0.18, 0.24, 0.30, 0.335, 0.37, 0.41, 0.44],
    [0.672, 0.668, 0.655, 0.645, 0.632, 0.628, 0.60, 0.625, 0.66, 0.70],
)
yy = np.linspace(0, 1, S)[:, None] * np.ones((1, S))
ax = np.abs(x - 0.5)[None] * np.ones((S, 1))
hole = (yy > top[None]) & (yy < 0.865 + 0.03 * (ax > 0.3)) & (ax < 0.43)


def solve(q):  # Laplace: even between the edges; the two sides are open
    a = q.copy()
    a[hole] = np.median(q[(yy > 0.88) & (yy < 0.93) & (ax < 0.25)], 0)
    sc = [(64, 900), (128, 900), (256, 900), (512, 500)]
    prev = None
    for n, it in sc:
        qi = cv2.resize(q, (n, n), interpolation=cv2.INTER_AREA)
        h = cv2.resize(hole.astype("f4"), (n, n), interpolation=cv2.INTER_AREA) > 0.01
        b = cv2.resize(a if prev is None else prev, (n, n), interpolation=cv2.INTER_LINEAR)
        b[~h] = qi[~h]
        out = (~h) & (np.abs(np.linspace(0, 1, n) - 0.5)[None] >= 0.425)
        if fitnative.LIB is not None:
            b = fitnative.laplace_inpaint(h.astype(np.uint8), (~out).astype(np.uint8), b, it)
        else:
            for _ in range(it):
                p = np.pad(b, ((1, 1), (1, 1), (0, 0)), mode="edge")
                w = np.pad((~out).astype("f4"), 1, mode="edge")[..., None]
                s = (
                    p[:-2, 1:-1] * w[:-2, 1:-1]
                    + p[2:, 1:-1] * w[2:, 1:-1]
                    + p[1:-1, :-2] * w[1:-1, :-2]
                    + p[1:-1, 2:] * w[1:-1, 2:]
                )
                c = w[:-2, 1:-1] + w[2:, 1:-1] + w[1:-1, :-2] + w[1:-1, 2:]
                b[h] = (s / np.maximum(c, 1e-3))[h]
        prev = b
    return prev


for w in sys.argv[2:]:
    f = f"tex/{w}_face_r9.png"
    im = cv2.imread(f)
    N = len(im)
    if fitnative.LIB is not None:
        L = fitnative.srgb_to_lin_log(im, 2e-3)
    else:
        L = np.log(LIN(im.astype("f4")) + 2e-3).astype("f4")
    lo = cv2.GaussianBlur(L, (0, 0), N / 200)
    q = solve(cv2.resize(lo, (S, S), interpolation=cv2.INTER_AREA))
    big = cv2.resize(cv2.GaussianBlur(q, (0, 0), 2), (N, N), interpolation=cv2.INTER_CUBIC)
    m = cv2.resize(
        cv2.GaussianBlur(cv2.erode(hole.astype("f4"), np.ones((3, 3))), (0, 0), 3.5),
        (N, N),
        interpolation=cv2.INTER_LINEAR,
    )[..., None]
    grain = np.clip(L - cv2.GaussianBlur(L, (0, 0), N / 500), -0.12, 0.12)
    o = L * (1 - m) + (big + grain) * m
    l2 = cv2.GaussianBlur(o, (0, 0), N / 110)
    if fitnative.LIB is not None:
        asym = fitnative.neckflat_asym(l2)
    else:
        d = np.clip(l2[:, ::-1] - l2, 0, 0.6)
        d = np.minimum(d, d.min(2, keepdims=True) + 0.12)
        X = np.abs(np.linspace(0, 1, N) - 0.5)[None] * np.ones((N, 1))
        Y = np.linspace(0, 1, N)[:, None] * np.ones((1, N))
        k = st(0.06, 0.12, Y) * (1 - st(0.62, 0.66, Y)) * (1 - st(0.28, 0.33, X))
        k = (
            k
            * (1 - (1 - st(0.25, 0.28, X)) * st(0.25, 0.28, Y) * (1 - st(0.40, 0.43, Y)))
            * (1 - (1 - st(0.13, 0.16, X)) * st(0.33, 0.36, Y))
        )
        asym = d * k[..., None].astype("f4")
    o = o + cv2.GaussianBlur(asym, (0, 0), N / 200)  # a spot that the other side of her face does not have
    if fitnative.LIB is not None:
        cv2.imwrite(f, fitnative.lin_log_to_srgb(o, 2e-3))
    else:
        cv2.imwrite(f, np.clip(SRGB(np.exp(o) - 2e-3), 0, 255).astype("u1"))
    print("neck evened", w)

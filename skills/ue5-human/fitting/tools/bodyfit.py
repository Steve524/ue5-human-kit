"""bodyfit.py <work> <who>: her body laid on the silhouettes of her turnaround. <who>_base.bin (Creator's points, cm, front +y) -> <who>_shape.bin.
Heights and widths are in parts of H, sole to chin. Every slice is stretched to the drawn width (front and back views) and depth (side view); arms by their thickness along their length.
The figure is refs/sculpt/<who>_body.png, bald, barefoot and all but unclothed, so the outline is her skin. Without it the dressed sheet with hair is used:
there HID says from which height hair hides the back or the front, which is left as it was, and CLOTH is taken off for the clothes."""

import sys, os, json, numpy as np, cv2

R = os.path.dirname(os.path.abspath(__file__))
H_, N = sys.argv[1], sys.argv[2].lower()
sys.path[:0] = [H_, R]
import fitnative
from outline import cut, runs, panels
from lm import find
from roster import table


def gs(arr, s):
    if fitnative.LIB is not None:
        return fitnative.gauss1d(arr, s)
    from scipy.ndimage import gaussian_filter1d

    return gaussian_filter1d(arr, s)

BODY = f"{H_}/refs/sculpt/{N}_body.png"
BARE = os.path.exists(BODY)
HID = (2, 2) if BARE else table("hair_hides")[N]  # back, front
CLOTH = 0 if BARE else 0.35


def st(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


im = cv2.imread(BODY if BARE else f"{H_}/refs/{N}_body.png")
m = cut(im, white=not BARE and table("white_sheet")[N])
P = panels(m)
a, b, _, sole = P[0]
g = find(cv2.resize(im[:260, a:b], None, fx=3, fy=3))
chin = g[0][152, 1] / 3
px = sole - chin
raw = np.fromfile(f"{H_}/{N}_base.bin", "<f4").reshape(-1, 3).astype(float)
q = raw.copy()
nf = 24049
f = raw[:nf]
mid = f[(abs(f[:, 0]) < 0.5) & (f[:, 1] > 4) & (f[:, 2] > f[:, 2].max() - 26)]
# chin: the lowest forward point of the face's middle line
fr = mid[mid[:, 1] > mid[:, 1].max() - 6]
H = fr[:, 2].min() + 0.6
x, y, z = raw.T
ax = abs(x)
K = H / 143.0
arm = np.maximum(st(17 * K, 21 * K, ax) * (z > 96 * K), st(23 * K, 27 * K, ax))
body = (arm < 0.25) & (np.arange(len(raw)) >= nf)
F = np.arange(0.05, 0.90, 0.005)
zs = F * H
n = len(F)
nan = np.full(n, np.nan)
S = {k: nan.copy() for k in "wide inner outer front back armw armx".split()}


def row(pi, fy):
    a, b, _, s = P[pi]
    y0 = int(round(s - fy * px))
    r = [tuple(t) for t in runs(m[y0, a:b])]
    if (
        0.5 <= fy < 0.6 and pi != 2
    ):  # a slit between the thighs, or a light seam, is not the edge of her trunk
        g = [r[0]] if r else []
        for t in r[1:]:
            if t[0] - g[-1][1] < 0.015 * px:
                g[-1] = (g[-1][0], t[1])
            else:
                g.append(t)
        r = g
    return r, b - a


crotch = None
for i, fy in enumerate(F):
    W = []
    I = []
    O = []
    AW = []
    AX = []
    for pi in (0, 3):
        r, w = row(pi, fy)
        if fy < 0.5:  # legs: the two widest runs near the middle, or one when the thighs touch
            r = [t for t in r if t[1] - t[0] > 0.03 * px]
            c = [t for t in r if abs((t[0] + t[1]) / 2 - w / 2) < 0.155 * px and t[1] - t[0] > 0.035 * px]
            if len(c) == 2:
                I.append((c[1][0] - c[0][1]) / 2 / px)
                O.append((c[1][1] - c[0][0]) / 2 / px)
            elif len(c) == 1:
                W.append((c[0][1] - c[0][0]) / 2 / px)
        elif len(r) >= 3 and fy < 0.80:
            c = max(
                (t for t in r if t[0] < w / 2 + 0.03 * px and t[1] > w / 2 - 0.03 * px),
                key=lambda t: t[1] - t[0],
                default=None,
            )
            if c:
                W.append((c[1] - c[0]) / 2 / px)
            L = [t for t in r if t[1] <= c[0]]
            Q = [t for t in r if t[0] >= c[1]] if c else []
            for G in (L, Q):
                if G and fy > 0.545:
                    t = max(G, key=lambda t: t[1] - t[0])
                    AW.append((t[1] - t[0]) / px)
                    AX.append(abs((t[0] + t[1]) / 2 - (c[0] + c[1]) / 2) / px)
    if I:
        S["inner"][i] = np.mean(I)
        S["outer"][i] = np.mean(O)
    elif W:
        S["wide"][i] = np.mean(W)
    if len(AW) > 1:
        S["armw"][i] = np.mean(AW)
        S["armx"][i] = np.mean(AX)
    r, w = row(2, fy)
    if r:
        lo, hi = r[0][0] / px, r[-1][1] / px
        S["back"][i], S["front"][i] = (lo, hi) if not table("faces_left")[N] else (-hi, -lo)
if HID[0] < 2:
    S["back"][F > HID[0]] = np.nan
if HID[1] < 2:
    S["front"][F > HID[1]] = np.nan


def fill(v, s=2.0):
    k = ~np.isnan(v)
    if k.sum() < 2:
        return v
    w = np.interp(np.arange(n), np.nonzero(k)[0], v[k])
    return gs(w, s)


def slices(q):
    """her own outline now"""
    o = {k: nan.copy() for k in "wide inner outer front back".split()}
    X, Y, Z = q.T
    for i, h in enumerate(zs):
        s = body & (abs(z - h) < 0.75 * K)
        if s.sum() < 8:
            continue
        o["outer"][i] = abs(X[s]).max()
        o["inner"][i] = (X * np.sign(x))[s].min()
        o["front"][i] = Y[s].max()
        o["back"][i] = Y[s].min()
    return o


A = slices(raw)
leg = ~np.isnan(S["inner"])
torso = ~np.isnan(S["wide"])
off = CLOTH * st(0.40, 0.50, F)  # cloth outside the skin
tw = np.where(leg, (S["outer"] - S["inner"]) * H, np.nan)
for it in range(4):
    A = slices(q)
    X = q[:, 0]
    sg = np.sign(x)
    aX = X * sg
    Y = q[:, 1]
    # widths
    dout = np.zeros(n)
    din = np.zeros(n)
    lw = A["outer"] - A["inner"]
    e = np.where(leg, tw - lw, 0)
    share = 0.5
    c = (S["outer"] + S["inner"]) / 2 * H - (A["outer"] + A["inner"]) / 2
    e = np.nan_to_num(e)
    sh = np.clip(np.nan_to_num(np.where(leg, c, 0)), -1.2, 1.2) * 0.5
    dout = np.where(leg, e * 0.5 + sh, np.where(torso, S["wide"] * H - off - A["outer"], np.nan))
    din = np.where(leg, -e * 0.5 + sh, 0.0)
    dout[F > 0.79] = np.nan
    dout[F > 0.86] = 0
    dout[F < 0.065] = 0
    dout, din = fill(dout, 1.6), fill(din, 1.6)
    zi = lambda v: np.interp(z, zs, v, left=0, right=0)
    ao, ai = zi(np.nan_to_num(fill(A["outer"]))), zi(np.nan_to_num(fill(A["inner"])))
    t = np.clip((aX - ai) / np.maximum(ao - ai, 1e-3), 0, 1)
    q[:, 0] += (
        sg
        * (
            zi(dout) * t
            + zi(din) * (1 - t) * np.where(z < zs[leg].max() if leg.any() else False, 1, 0) * st(0, 1.0, ax)
        )
        * (1 - arm)
        * (np.arange(len(q)) >= nf)
    )
    # depths, the drawing slid so that the legs agree
    fs, bs = S["front"] * H, S["back"] * H
    k = (F > 0.10) & (F < 0.50)
    slide = np.nanmedian(((A["front"] + A["back"]) / 2 - (fs + bs) / 2)[k])
    fs, bs = fs + slide - off, bs + slide + off
    mid_ = np.clip(fill((fs + bs) / 2 - (A["front"] + A["back"]) / 2, 6.0), -1.8, 1.8)
    d_ = fs - bs - (A["front"] - A["back"])
    both_ = ~np.isnan(d_)
    df = np.where(both_, mid_ + d_ / 2, fs - A["front"])
    db = np.where(both_, mid_ - d_ / 2, bs - A["back"])
    df = np.clip(df, -5, 6)
    db = np.clip(db, -6, 5)
    if HID[0] < 2:
        db[F > min(HID[0] + 0.08, 0.85)] = 0
    if HID[1] < 2:
        df[F > min(HID[1] + 0.05, 0.85)] = 0
    df[F > 0.845] = 0
    db[F > 0.80] = 0
    foot = st(0.055, 0.10, F)
    df, db = fill(df, 1.6) * foot, fill(db, 1.6) * foot
    yf, yb = zi(np.nan_to_num(fill(A["front"]))), zi(np.nan_to_num(fill(A["back"])))
    t = np.clip((Y - yb) / np.maximum(yf - yb, 1e-3), 0, 1)
    q[:, 1] += (zi(df) * t + zi(db) * (1 - t)) * (1 - arm) * (np.arange(len(q)) >= nf)
# arms: the thickness of the drawn arm against hers at the same distance from the shoulder
k = ~np.isnan(S["armw"])
hx = np.arange(20, 44, 1.0) * K
bodyv = np.arange(len(raw)) >= nf
C = []
for h in hx:
    s = bodyv & (arm > 0.6) & (abs(ax - h) < 1.0 * K)
    C.append(
        ((y[s].min() + y[s].max()) / 2, (z[s].min() + z[s].max()) / 2, 0) if s.sum() > 6 else (np.nan,) * 3
    )
C = np.array(C)
ok = ~np.isnan(C[:, 0])
hx, C = hx[ok], C[ok]
c3 = np.stack([hx, gs(C[:, 0], 1.5), gs(C[:, 1], 1.5)], 1)
tan = np.gradient(c3, axis=0)
tan /= np.linalg.norm(tan, axis=1, keepdims=True)
L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c3, axis=0), axis=1))] + np.linalg.norm(
    c3[0] - np.array([15.5 * K, c3[0, 1], 0.875 * H])
)
p = np.stack([ax, y, z], 1)
fine = np.linspace(0, 1, 400)
c3f = np.stack([np.interp(fine * (len(c3) - 1), np.arange(len(c3)), c3[:, i]) for i in range(3)], 1)
tf = np.stack([np.interp(fine * (len(c3) - 1), np.arange(len(c3)), tan[:, i]) for i in range(3)], 1)
Lf = np.interp(fine * (len(c3) - 1), np.arange(len(c3)), L)
if fitnative.LIB is not None:
    near = fitnative.nearest_pt(c3f, p)[1]
else:
    from scipy.spatial import cKDTree

    near = cKDTree(c3f).query(p)[1]
d = p - c3f[near]
al = (d * tf[near]).sum(1, keepdims=True) * tf[near]
rad = d - al
s_ = Lf[near]
up = np.cross(tf[near], np.array([0, 1.0, 0]))
up /= np.linalg.norm(up, axis=1, keepdims=True)
hgt = (rad * up).sum(1)
A_ = bodyv & (arm > 0.6)
fa = F[k]
xa = gs(S["armx"][k], 3)
slope = np.gradient(xa, fa)
wa = gs(S["armw"][k], 2) * H / np.sqrt(1 + slope**2)
sa = np.sqrt((0.875 - fa) ** 2 + (xa - 0.115) ** 2) * H
o = np.argsort(sa)
sg_ = np.arange(12, 46, 1.0) * K
mine = np.array(
    [
        np.ptp(hgt[A_ & (abs(s_ - v) < 1.0 * K)]) if (A_ & (abs(s_ - v) < 1.0 * K)).sum() > 6 else np.nan
        for v in sg_
    ]
)
want = np.interp(sg_, sa[o], wa[o])
good = (sg_ > sa.min()) & (sg_ < min(sa.max(), 44 * K)) & ~np.isnan(mine)
ratio = np.clip(want[good] / mine[good], 0.75, 1.5)
ratio = gs(ratio, 2) if good.any() else ratio
rr = np.interp(
    s_, np.r_[2 * K, sg_[good], sg_[good].max() + 4 * K], np.r_[1 + (ratio[0] - 1) * 0.6, ratio, 1]
)
q += (
    (np.sign(x)[:, None] * np.array([[1, 0, 0]]) + np.array([[0, 1, 1]]))
    * rad
    * ((rr - 1) * arm * bodyv)[:, None]
)
# evened out where it moved; points on one spot stay on one spot
D = q - raw
T = np.load(R + "/topology.npz")["tris"]
e = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0)
cn = np.bincount(e.ravel(), minlength=len(q))
_, gi = np.unique(np.round(raw, 3), axis=0, return_inverse=True)
gi = gi.ravel()
cnt = np.bincount(gi)
weld = lambda D: np.stack([np.bincount(gi, D[:, i]) / cnt for i in range(3)], 1)[gi]
fade = st(0.90, 0.84, z / H)
D *= np.maximum(fade, arm * (z < 0.9 * H))[:, None]
for _ in range(10):
    D = weld(D)
    M = np.zeros_like(D)
    np.add.at(M, e[:, 0], D[e[:, 1]])
    np.add.at(M, e[:, 1], D[e[:, 0]])
    h = cn > 0
    D[h] = 0.5 * D[h] + 0.5 * M[h] / cn[h][:, None]
D[:nf] = 0
D = np.where(np.isin(gi, gi[:nf])[:, None], 0, D)
q = raw + D
q.astype("<f4").tofile(f"{H_}/{N}_shape.bin")
B = slices(q)
r = lambda v: np.round(v, 1)
print(
    N,
    "H",
    round(H, 1),
    "moved up to",
    np.linalg.norm(D, axis=1).max().round(1),
    "arm ratio",
    np.round(ratio[::5], 2),
)
slide = np.nanmedian(
    ((B["front"] + B["back"]) / 2 - (S["front"] + S["back"]) * H / 2)[(F > 0.10) & (F < 0.50)]
)
for fy in (0.08, 0.16, 0.24, 0.3, 0.36, 0.42, 0.48, 0.54, 0.6, 0.64, 0.7, 0.76, 0.8):
    i = abs(F - fy).argmin()
    print(
        "  %.2f" % fy,
        "sheet width",
        r(S["wide"][i] * H * 2) if torso[i] else (r(S["inner"][i] * H), r(S["outer"][i] * H)),
        "was",
        r(A["outer"][i] * 2) if torso[i] else (r(A["inner"][i]), r(A["outer"][i])),
        "now",
        r(B["outer"][i] * 2) if torso[i] else (r(B["inner"][i]), r(B["outer"][i])),
        "depth sheet",
        r((S["front"][i] - S["back"][i]) * H),
        "was",
        r(slices(raw)["front"][i] - slices(raw)["back"][i]),
        "now",
        r(B["front"][i] - B["back"][i]),
    )

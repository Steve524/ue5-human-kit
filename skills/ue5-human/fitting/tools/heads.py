"""heads.py <work> <who>: how her bald head differs from the sheet without hair (refs/bald/<who>_face.png), side on and from the front: skull, ears, neck. Writes heads/<who>.json beside this file, a grid of shifts that final.mould() lays on.
Needs hd/<who>_baldside.png and hd/<who>_baldfront.png (hd/bald.py: the drawing in the place of the picture), shots/bald_<who>_{side,front}.png."""

import sys, os, json, numpy as np, cv2
from scipy.interpolate import RBFInterpolator
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from roster import table
import fitnative

H, W = sys.argv[1:3]
os.chdir(H)
D = os.path.dirname(os.path.abspath(__file__))
way = 1 if table("faces_left")[W] else -1
PC = 600 / np.tan(np.radians(3.5)) / 300
J = json.load(open(f"fit_{W}.json"))["handles"]
zc = J["64"][2]
P = json.load(open(D + "/posture.json"))[W]
FWD = P["fwd"]
# ear on the drawing and on the first picture, in pixels of the picture: top, back, lobe, front notch
EAR = table("ear_heads")[W]


def pap(im):
    if fitnative.LIB is not None:
        L = fitnative.bgr_to_lab(im)
        b = np.median(L[:12].reshape(-1, 3), 0)
        d = fitnative.lab_diff_mask(fitnative.gauss2d_aniso(L, 1.0), b, 0.7, 1.6, 1.6, 20.0)
        return fitnative.morph_close(fitnative.morph_open(d, 5, 5), 25, 25)
    L = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype("f4")
    b = np.median(L[:12].reshape(-1, 3), 0)
    d = np.abs(cv2.GaussianBlur(L, (0, 0), 1) - b)
    m = cv2.morphologyEx(
        ((d[..., 0] * 0.7 + d[..., 1] * 1.6 + d[..., 2] * 1.6) > 20).astype("u1"),
        cv2.MORPH_OPEN,
        np.ones((5, 5)),
    )
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25)))


flip = (lambda im: im[:, ::-1]) if way == 1 else (lambda im: im)
A = pap(flip(cv2.imread(f"hd/{W}_baldside.png")))
B = pap(flip(cv2.imread(f"shots/bald_{W}_side.png")))
ear = [np.array([(1199 - x if way == 1 else x, y) for x, y in e], float) for e in EAR]  # looking to the right
src = []
dst = []
c = np.array([(np.nonzero(B[400])[0][0] + np.nonzero(B[400])[0][-1]) / 2, 430.0])


def ray(M, a):
    r = np.arange(30, 520, 0.5)
    x = (c[0] + np.cos(a) * r).astype(int).clip(0, 1199)
    y = (c[1] - np.sin(a) * r).astype(int).clip(0, 1199)
    on = np.nonzero(M[y, x])[0]
    return r[on[-1]]


from scipy.ndimage import median_filter, gaussian_filter1d

AN = np.radians(np.arange(22, 206, 6))
m_ = np.array([ray(B, a) for a in AN])
raw_d = np.clip(np.array([ray(A, a) for a in AN]) - m_, -45, 45)
if fitnative.LIB is not None:
    d_ = fitnative.gauss1d_axis(fitnative.median_axis(raw_d, 5, mode="nearest"), 1.0, mode="reflect")
else:
    d_ = gaussian_filter1d(median_filter(raw_d, 5, mode="nearest"), 1.0)
for a, m, d in zip(AN, m_, d_):
    u = np.array([np.cos(a), -np.sin(a)])
    src.append(c + u * m)
    dst.append(c + u * (m + d))
base = table("nape_from")[W]
front_ = table("face_front")[W]
row = lambda M, y, k: float(np.nonzero(M[y])[0][k])
for y in range(660, base, 40):
    src.append((row(B, y, 0), y))
    dst.append((row(A, y, 0), y))
jaw = int(J["8"][2] and 600 + (zc - 1.5 - J["8"][2]) * PC)
for y in range(jaw + 45, front_, 25):
    src.append((row(B, y, -1), y))
    dst.append((row(A, y, -1), y))
for y in (front_ + 20, front_ + 80):
    src.append((row(B, y, 0) + 20, y))
    dst.append(src[-1])  # the shoulder blades fit already
kb, kf = dst[-1][0] - src[-1][0], 0
n_ = [(s, d) for s, d in zip(src, dst) if s[1] >= front_ - 45]
dn = np.mean([d[0] - s[0] for s, d in n_])
print(W, "neck base forward cm", round(dn / PC, 2), "jaw row", jaw)
src += list(ear[1])
dst += list(ear[0])
e0 = ear[1].mean(0)
# the face itself fits already
for k in ("1", "4", "13", "17", "8", "33", "263", "61", "291", "70", "300", "50", "280", "152"):
    if k in J:
        x = 600 + (J[k][1] + 0 - 0) * PC
        y = 600 + (zc - 1.5 - J[k][2]) * PC
        src.append((x, y))
        dst.append((x, y))
for x, y in (
    (c[0] + 250, 400),
    (c[0] + 250, 480),
    (c[0] + 260, 560),
    (c[0] + 240, 640),
    (c[0] + 230, 720),
    (c[0] + 175, 560),
    (c[0] + 170, 660),
    (c[0] + 190, 440),
):
    src.append((x, y))
    dst.append((x, y))
src, dst = np.array(src, float), np.array(dst, float)
toy = lambda p: np.stack([FWD + (p[..., 0] - 600) / PC, zc - 1.5 - (p[..., 1] - 600) / PC], -1)
s, d = toy(src), toy(dst)
q = d - s
_, i = np.unique(s.round(1), axis=0, return_index=True)
f = RBFInterpolator(s[i], q[i], kernel="thin_plate_spline", smoothing=0.3)
Y = np.arange(-16, 20, 1.0)
Z = np.arange(zc - 22, zc + 22, 1.0)
g = np.stack(np.meshgrid(Y, Z, indexing="ij"), -1)
G = f(g.reshape(-1, 2)).reshape(g.shape)
G = np.clip(G, -3.5, 3.5)
if fitnative.LIB is not None:
    G_ = np.stack([fitnative.gauss2d_aniso(G[..., i], 2.0, mode="nearest") for i in (0, 1)], -1)
else:
    from scipy.ndimage import gaussian_filter

    G_ = np.stack([gaussian_filter(G[..., i], 2.0, mode="nearest") for i in (0, 1)], -1)
k_ = np.clip((-1 - Y) / 3, 0, 1)[:, None, None]
G = G * (1 - k_) + G_ * k_  # no notch at the back of the skull
zb = zc - 1.5 - (front_ - 600) / PC
st = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
low = st(zb - 9, zb, Z)
at = (
    np.array([f(np.stack([Y, np.full_like(Y, zb)], 1))]).reshape(-1, 2).clip(-3.5, 3.5)
)  # below the collar the shift runs out
for k, z in enumerate(Z):
    if z < zb:
        G[:, k] = at * low[k] * [1, 0]
# from the front: widths of skull and neck
FA, FB = pap(cv2.imread(f"hd/{W}_baldfront.png")[:, :1200]), pap(cv2.imread(f"shots/bald_{W}_front.png"))
w = lambda M, y: np.ptp(np.nonzero(M[y, :1000] if 0 else M[y])[0])
sx = []
top = min(np.nonzero(FA.any(1))[0][0], np.nonzero(FB.any(1))[0][0])


def width(M, y):
    r = np.nonzero(np.diff(np.r_[0, M[y], 0]))[0].reshape(-1, 2)
    r = r[np.argmax(np.where((r[:, 0] < 640) & (r[:, 1] > 560), r[:, 1] - r[:, 0], 0))]
    return float(r[1] - r[0])


eart = int(min(ear[0][:, 1].min(), ear[1][:, 1].min())) - 15
for y in range(170, eart, 30):
    sx.append((zc - 1.5 - (y - 600) / PC, np.clip(width(FA, y) / width(FB, y), 0.92, 1.10)))
for y in range(jaw + 30, base - 20, 25):
    sx.append((zc - 1.5 - (y - 600) / PC, np.clip(width(FA, y) / width(FB, y), 0.85, 1.15)))
sk = [k for z, k in sx if z > zc]
nk = [k for z, k in sx if z < zc]
print(W, "skull width", np.round(sk, 2), "neck width", np.round(nk, 2))
sx = sorted(
    [(zb - 5, 1.0), (zc - 1.5 - (eart + 60 - 600) / PC, 1.0), (zc - 1.5 - (jaw - 30 - 600) / PC, 1.0)]
    + [(z, float(k)) for z, k in sx]
    + [(zc + 25, float(sk[0]))]
)
os.makedirs(D + "/heads", exist_ok=True)
json.dump(
    dict(
        y0=float(Y[0]),
        z0=float(Z[0]),
        dy=[[round(float(v), 3) for v in r] for r in G[..., 0]],
        dz=[[round(float(v), 3) for v in r] for r in G[..., 1]],
        wide=[[round(z, 2), round(k, 4)] for z, k in sx],
    ),
    open(f"{D}/heads/{W}.json", "w"),
)
im = cv2.imread(f"shots/bald_{W}_side.png")
im = flip(im).copy()
[
    cv2.arrowedLine(im, tuple(map(int, a)), tuple(map(int, b)), (0, 0, 220), 2, tipLength=0.3)
    for a, b in zip(src, dst)
]
cv2.imwrite(f"hd/{W}_heads.jpg", im[:1000])

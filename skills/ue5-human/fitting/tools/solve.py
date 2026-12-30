"""solve.py <work> <who> <round>: the numbers of Creator's face model that lay her face on all three views of her portrait sheet at once.
In: basis.bin, base_coef.json (the model), refs/<who>_lm.npz (sheet), fit_<who>.json with coefs and cameras, shots/fit_<who>_*.png (how those coefs look now). Out: fit_<who>_coef.json.
Landmarks are compared view by view with what the same finder sees in the picture, so its own bias falls out."""

import sys, json, os, numpy as np, cv2
from scipy.spatial import cKDTree

H, N, K = sys.argv[1], sys.argv[2], int(sys.argv[3])
O = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
sys.path.insert(0, H)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm import find
from roster import table
import fitnative

J = json.load(open(f"{H}/fit_{N}.json"))
R = dict(np.load(f"{H}/refs/{N}_lm.npz"))
ix = np.array(json.load(open(f"{H}/basis_ix.json")))
k0 = np.array(json.load(open(f"{H}/base_coef.json")))
nv = 24049
V0 = np.fromfile(f"{H}/base_verts.bin", "<f4").reshape(-1, 3).astype(float)
B = np.memmap(f"{H}/basis.bin", "<f4", "r", shape=(len(ix), nv, 3))
coef = np.array(J["coef"])
x0 = coef[ix] - k0[ix]


def moved(x, ids):
    return V0[ids] + np.tensordot(x, (np.asarray(B[:, ids]) - V0[ids]).astype(float) / 2.0, 1)


Vn = np.fromfile(f"{H}/fit_{N}_verts.bin", "<f4").reshape(-1, 3).astype(float)  # as she is now
tri = np.fromfile(f"{H}/face_t.bin", "<i4").reshape(-1, 3)
fv = np.fromfile(f"{H}/face_v.bin", "<f4").reshape(-1, 3)
tri = tri[(tri < nv).all(1)]


def cam(v):
    a, p = np.radians(v["yaw"]), np.radians(v["pitch"])
    r = np.array([np.cos(a), -np.sin(a), 0])
    f = -np.array([np.sin(a) * np.cos(p), np.cos(a) * np.cos(p), np.sin(p)])
    u = -np.cross(f, r)
    u = u if u[2] > 0 else -u
    return (
        r,
        u,
        f,
        2 * v["dist"] * np.tan(np.radians(v["fov"] / 2)) / v["size"],
        v["size"] / 2,
        np.array(v["at"]),
    )


def project(q, v):
    r, u, f, k, m, t = cam(v)
    if fitnative.LIB is not None:
        return fitnative.project_perspective(q, r, u, f, t, v["dist"], k, m)
    d = q - t
    s = v["dist"] / (v["dist"] + d @ f)
    return np.stack([m + (d @ r) * s / k, m - (d @ u) * s / k], -1), d @ f


if fitnative.LIB is not None:
    nor = fitnative.vertex_normals(Vn, tri)
else:
    nor = np.zeros_like(Vn)
    fn = np.cross(Vn[tri[:, 1]] - Vn[tri[:, 0]], Vn[tri[:, 2]] - Vn[tri[:, 0]])
    [np.add.at(nor, tri[:, i], fn) for i in range(3)]
    nor /= np.linalg.norm(nor, axis=1, keepdims=True) + 1e-9
    if ((Vn - Vn.mean(0)) * nor).sum() < 0:
        nor = -nor


def under(P, v):
    """the mesh points that lie under these pixels, nearest to the camera"""
    s, dep = project(Vn, v)
    r, u, f, k, *_ = cam(v)
    face = (nor @ f) < 0.12
    idx = np.nonzero(face)[0]
    if fitnative.LIB is not None and len(idx):
        local = fitnative.ball_nearest_2d(s[idx], dep[idx], P, 0.16 / k, 0.35 / k, 0.8)
        return np.where(local >= 0, idx[np.maximum(local, 0)], -1)
    T = cKDTree(s[idx])
    o = np.full(len(P), -1)
    for i, p in enumerate(P):
        c = T.query_ball_point(p, 0.16 / k)
        if not c:
            d, c0 = T.query(p)
            c = [c0] if d < 0.35 / k else []
        if c:
            c = idx[np.array(c)]
            near = c[dep[c] < dep[c].min() + 0.8]
            o[i] = near[np.linalg.norm(s[near] - p, axis=1).argmin()]
    return o


def similar(a, b, w):
    if fitnative.LIB is not None:
        return fitnative.similar_2d(a, b, w)
    w = w / w.sum()
    ma, mb = (w[:, None] * a).sum(0), (w[:, None] * b).sum(0)
    x, y = a - ma, b - mb
    c = (w * (x * y).sum(1)).sum()
    s = (w * (x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0])).sum()
    n = (w * (x * x).sum(1)).sum()
    M = np.array([[c, -s], [s, c]]) / n
    return (a - ma) @ M.T + mb


oval = [
    10,
    338,
    297,
    332,
    284,
    251,
    389,
    356,
    454,
    323,
    361,
    288,
    397,
    365,
    379,
    378,
    400,
    377,
    152,
    148,
    176,
    149,
    150,
    136,
    172,
    58,
    132,
    93,
    234,
    127,
    162,
    21,
    54,
    103,
    67,
    109,
]
wide = [
    33,
    133,
    263,
    362,
    159,
    145,
    386,
    374,
    1,
    4,
    2,
    98,
    327,
    61,
    291,
    0,
    17,
    13,
    14,
    152,
    148,
    377,
    176,
    400,
    37,
    267,
    40,
    270,
    84,
    314,
    91,
    321,
    64,
    294,
    168,
    6,
    197,
    195,
    5,
    70,
    63,
    105,
    66,
    107,
    336,
    296,
    334,
    293,
    300,
    46,
    53,
    52,
    65,
    55,
    285,
    295,
    282,
    283,
    276,
]
w = np.ones(478)
w[oval] = 1.2
w[[10, 109, 338, 67, 297, 103, 332, 54, 284, 21, 251]] = 0
w[wide] = 2.2
w[468:] = 0
brow = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300, 46, 53, 52, 65, 55, 285, 295, 282, 283, 276]
w[brow] = O.get("brow", 0.8)
eq = []
err = {}
turn = {}
SEEN = SIDE = None
ang = lambda M: (float(np.degrees(np.arctan2(M[0, 2], M[2, 2]))), float(np.degrees(np.arcsin(-M[1, 2]))))
LEFT = J["views"]["three"]["yaw"] > 0
for v, wv in (("front", 1.0), ("three", O.get("three", 0.8)), ("side", O.get("side", 0.6))):
    im = cv2.imread(f"{H}/shots/fit_{N}_{v}.png")
    g = find(im)
    if v not in R:
        print(v, "no face on the sheet")
        continue
    W = J["views"][v]
    if (
        g is None and v == "side" and SEEN is not None
    ):  # the finder misses some side views: her own points as the front view named them, carried over
        o = SEEN
        P = project(Vn[np.maximum(o, 0)], W)[0]
        g = (P, None)
    elif g is None:
        print(v, "no face")
        continue
    else:
        P = g[0][:, :2]
        o = under(P, W)
    if v == "front":
        SEEN = o
    if v == "side":
        SIDE = P
    ok = None
    ok = w.copy() * (o >= 0)
    r, u, f, k, m, t = cam(W)
    if v == "three":
        far = (np.where(o >= 0, Vn[o, 0], 0) * (1 if LEFT else -1)) < -2.6
        ok[far] = 0
    if v == "side":
        ok *= np.isin(
            np.arange(478),
            [
                1,
                2,
                4,
                5,
                6,
                8,
                9,
                168,
                197,
                195,
                0,
                11,
                12,
                13,
                14,
                15,
                16,
                17,
                18,
                200,
                199,
                175,
                152,
                94,
                19,
            ]
            + ([291, 263, 386, 374, 327, 294, 334, 282] if LEFT else [61, 33, 159, 145, 98, 64, 105, 52]),
        )
    q = similar(R[v][:, :2], P, ok)
    d = (q - P) * k
    d[:, 1] *= -1
    n = ok > 0
    err[v] = float(np.sqrt((ok[:, None] * d**2).sum() / ok.sum()))
    a, b = ang(R[v + "_m"]), ang(g[1]) if g[1] is not None else ang(R[v + "_m"])
    turn[v] = (b[0] - a[0], a[1] - b[1])  # the finder's yaw runs against the camera's
    for i in np.nonzero(n)[0]:
        eq.append((o[i], r, d[i, 0], wv * ok[i]))
        eq.append((o[i], u, d[i, 1], wv * ok[i]))
    for a, b in zip(P[n], q[n]):
        cv2.line(im, tuple(int(z) for z in a), tuple(int(z) for z in b), (0, 0, 255), 1)
        cv2.circle(im, tuple(int(z) for z in b), 1, (0, 150, 0), -1)
    cv2.imwrite(f"{H}/shots/fitted_{N}_{v}.jpg", im)


def profile(im, left, paper):
    """the outline of a face seen from the side: for every row, how far it reaches"""
    d = np.abs(im.astype(int) - paper).max(2) > 26
    d = cv2.morphologyEx(d.astype("u1"), cv2.MORPH_OPEN, np.ones((5, 5)))
    d = d if left else d[:, ::-1]
    o = np.where(d.any(1), d.argmax(1), -1).astype(float)
    return np.where(o < 0, np.nan, o if left else im.shape[1] - 1 - o)


# the outline from the bridge of the nose to the chin, laid over one another by tip of nose, chin and size
try:
    im = cv2.imread(f"{H}/shots/fit_{N}_side.png")
    W = J["views"]["side"]
    r, u, f, k, m, t = cam(W)
    a = profile(im, LEFT, im[5, 5].astype(int))
    s = cv2.imread(f"{H}/refs/{N}_face.png")
    e = table("edges_hair")[N][2]
    s = s[:, e:]
    paper = np.median(s[:12].reshape(-1, 3), axis=0).astype(int)
    b = profile(s, LEFT, paper)
    sg = -1 if LEFT else 1
    rs = R["side"] - np.array([e, 0, 0])
    top, low = int(rs[168, 1]), int(rs[152, 1]) + 4
    sm = lambda z: np.convolve(np.nan_to_num(z, nan=np.nanmean(z)), np.ones(3) / 3, "same")
    Rr = np.arange(top, low)
    ref = np.stack([sm(b)[top:low], Rr], 1)
    P = SIDE
    t0, l0 = int(P[168, 1]) - 25, int(P[152, 1]) + 30
    mine = np.stack([sm(a)[t0:l0], np.arange(t0, l0)], 1)
    from scipy.optimize import least_squares

    tip = lambda c: c[np.argmax(sg * c[:, 0])]
    c0 = (l0 - t0 - 45) / (low - top)
    T = cKDTree(mine)

    def lay(z):
        c, q = z[0] * np.cos(z[1]), z[0] * np.sin(z[1])
        return (ref - tip(ref)) @ np.array([[c, q], [-q, c]]) + z[2:]

    z = least_squares(
        lambda z: np.r_[T.query(lay(z))[0], 8 * (z[1] / 0.1)], [c0, 0, *tip(mine)], loss="soft_l1", f_scale=4
    ).x
    q = lay(z)
    err["outline"] = float(np.sqrt(np.mean(T.query(q)[0] ** 2)) * k)
    near = T.query(q)[1]
    mid = np.nonzero((abs(Vn[:, 0]) < 0.35) & (Vn[:, 1] > 4))[0]
    sp, _ = project(Vn[mid], W)
    M = cKDTree(sp)
    for i in range(0, len(q), 3):
        d, j = M.query(mine[near[i]])
        if d * k < 0.35:
            dv = (q[i] - mine[near[i]]) * k
            eq.append((mid[j], r, dv[0], O.get("outline", 1.6)))
            eq.append((mid[j], u, -dv[1], O.get("outline", 1.6) * 0.6))
    for a_ in q[::2]:
        cv2.circle(im, tuple(int(c) for c in a_), 1, (200, 60, 0), -1)
    cv2.imwrite(f"{H}/shots/fitted_{N}_side.jpg", im)
except Exception as e_:
    print("outline", repr(e_))
# her ears, drawn as far out as the sheet has them (cm from the middle)
if O.get("ear"):
    e = np.nonzero(
        (abs(Vn[:, 0]) > 7.7)
        & (Vn[:, 1] < 2.5)
        & (Vn[:, 2] > J["handles"]["38"][2] - 5)
        & (Vn[:, 2] < J["handles"]["39"][2] + 4)
    )[0]
    far = np.abs(Vn[e, 0]).max()
    err["ear"] = float(far - O["ear"])
    X = np.array([1.0, 0, 0])
    for i in np.random.default_rng(0).choice(e, min(70, len(e)), False):
        eq.append(
            (
                i,
                X,
                np.sign(Vn[i, 0]) * (O["ear"] - far) * np.clip((abs(Vn[i, 0]) - 7.4) / (far - 7.4), 0, 1),
                O.get("earw", 0.9),
            )
        )
# solve for the change: landmarks, a face near the ordinary, and no lumps between neighbouring regions
P_ = np.array([v for v in json.load(open(f"{H}/presets.json")).values()])[:, ix]
sd = np.maximum(P_.std(0), 0.25 * np.median(P_.std(0)))
step = O.get("step", 0.8)
I = np.array([e[0] for e in eq])
D = np.array([e[1] for e in eq])
y = np.array([e[2] for e in eq])
w_ = np.array([e[3] for e in eq])
w_ = w_ * np.minimum(1, 0.5 / np.maximum(abs(y), 1e-6))
un, inv = np.unique(I, return_inverse=True)
Bu = (np.asarray(B[:, un]) - V0[un]) / 2.0
if fitnative.LIB is not None:
    G = fitnative.solve_jacobian(Bu, inv, D, sd)
else:
    G = np.einsum("kij,ij->ki", Bu[:, inv], D).T * sd
lam, smo = O.get("near", 0.10) * np.sqrt(len(eq)) / 10, O.get("smooth", 3.0)
E = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]]]), 1), axis=0)
rng = np.random.default_rng(1)
front = E[(V0[E[:, 0], 1] > 0) & (V0[E[:, 0], 2] > 140)]
E = front[rng.choice(len(front), min(3500, len(front)), False)]
eu, ei = np.unique(E.ravel(), return_inverse=True)
Be = (np.asarray(B[:, eu]) - V0[eu]).astype(float) / 2.0
ei = ei.reshape(-1, 2)
L = (Be[:, ei[:, 0]] - Be[:, ei[:, 1]]).reshape(len(ix), -1).T * sd
x = x0 / sd
if fitnative.LIB is not None:
    dx = fitnative.solve_step(G, w_, y, L, x, lam, smo)
else:
    A = (G * w_[:, None]).T @ (G * w_[:, None]) + lam * np.eye(len(ix)) + smo * (L.T @ L)
    rhs = (G * w_[:, None]).T @ (y * w_) - lam * x - smo * (L.T @ (L @ x))
    dx = np.linalg.solve(A, rhs)
x = x + step * dx
new = coef.copy()
new[ix] = k0[ix] + x * sd
json.dump(dict(coef=new.tolist(), turn=turn, err=err), open(f"{H}/fit_{N}_coef.json", "w"))
print(
    N,
    "round",
    K,
    "rms cm",
    {a: round(b, 3) for a, b in err.items()},
    "turn",
    {a: (round(b[0], 1), round(b[1], 1)) for a, b in turn.items()},
    "size of face numbers",
    round(float(np.sqrt((x**2).mean())), 2),
    "left after",
    round(float(np.sqrt(np.average((G @ dx - y) ** 2, weights=w_))), 3),
)

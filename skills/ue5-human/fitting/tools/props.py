"""props.py <work> <who> <nn..>: jewellery, headphones, hair bands and shoes of the illustrated outfits, built in centimetres round her standing body -> ward/prop_<who>_<nn>.npz (points, triangles, material of each triangle); props_fbx.py makes the mesh, final.py hangs it on the bone named in BONE.
Heights are measured from her eyes or, for shoes, from the floor."""

import sys, os, json, glob, numpy as np
from scipy.ndimage import gaussian_filter1d as _g1_fallback
from scipy.spatial import ConvexHull

H, WHO = sys.argv[1:3]
os.chdir(H)
sys.path[:0] = [".", ".", os.path.dirname(os.path.abspath(__file__))]
import raster, fitnative


def g1(arr, sigma, axis=-1, mode="reflect", **kw):
    if fitnative.LIB is not None and not kw and mode in ("reflect", "nearest"):
        return fitnative.gauss1d_axis(np.asarray(arr, dtype=np.float64), float(sigma), axis=axis, mode=mode)
    return _g1_fallback(arr, sigma, axis=axis, mode=mode, **kw)

unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
st = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
J = json.load(open(f"fit_{WHO}.json"))["handles"]
EYE = (J["22"][2] + J["18"][2]) / 2
rd = lambda n, k, t: np.fromfile(f"ward/posed_{WHO}_{n}_{k}.bin", t)


def body(nn):
    P = [(rd(n, "v", "<f4").reshape(-1, 3), rd(n, "t", "<i4").reshape(-1, 3)) for n in ("body", "face")] + [
        (z["p"].astype("f4"), z["t"].astype("i4"))
        for z in map(np.load, glob.glob(f"ward/{WHO}_{nn:02d}_*.npz"))
    ]
    o = np.cumsum([0] + [len(v) for v, _ in P])
    return np.concatenate([v for v, _ in P]), np.concatenate([t + a for (_, t), a in zip(P, o)])


class Thing:
    def __init__(s):
        s.V = []
        s.T = []
        s.M = []
        s.n = 0
        s.names = []

    def add(s, mat, v, t):
        if mat not in s.names:
            s.names.append(mat)
        s.V.append(np.asarray(v, float))
        s.T.append(np.asarray(t, int) + s.n)
        s.M.append(np.full(len(t), s.names.index(mat)))
        s.n += len(v)

    def both(s, mat, v, t):
        s.add(mat, v, t)
        s.add(mat, np.asarray(v) * [-1, 1, 1], np.asarray(t)[:, ::-1])

    def save(s, nn, bone):
        if bone == "foot":  # one shoe for each foot, or they stay behind when she walks
            V, T, M = np.concatenate(s.V), np.concatenate(s.T), np.concatenate(s.M)
            left = V[T[:, 0], 0] > 0
            for sd, k in (("l", left), ("r", ~left)):
                q = Thing()
                u, i = np.unique(T[k], return_inverse=True)
                q.V, q.T, q.M, q.n, q.names = [V[u]], [i.reshape(-1, 3)], [M[k]], len(u), s.names
                q.save(nn, "foot_" + sd)
            return
        np.savez(
            f"ward/prop_{WHO}_{nn:02d}_{bone}.npz",
            v=np.concatenate(s.V),
            t=np.concatenate(s.T),
            m=np.concatenate(s.M),
            names=s.names,
        )
        print("made", WHO, nn, bone, s.names, s.n, "points")


def grid_t(a, b, wrap_a=False, wrap_b=True):
    i, j = np.meshgrid(np.arange(a if wrap_a else a - 1), np.arange(b if wrap_b else b - 1), indexing="ij")
    i, j = i.ravel(), j.ravel()
    p = lambda x, y: (x % a) * b + (y % b)
    return np.concatenate(
        [
            np.stack([p(i, j), p(i + 1, j), p(i + 1, j + 1)], 1),
            np.stack([p(i, j), p(i + 1, j + 1), p(i, j + 1)], 1),
        ]
    )


def frame(c, up=None, closed=False):
    t = unit(np.roll(c, -1, 0) - np.roll(c, 1, 0)) if closed else unit(np.gradient(c, axis=0))
    if up is None:
        up = np.array([0, 0, 1.0]) if abs(t[0][2]) < 0.9 else np.array([0, 1.0, 0])
    up = np.broadcast_to(np.asarray(up, float), c.shape)
    a = unit(up - (up * t).sum(1, keepdims=True) * t)
    return t, a, np.cross(t, a)


def sweep(c, sec, up=None, closed=False):
    """a section (n x 2, or one per place) drawn along c: first axis along up, second across; ends shut"""
    c = np.asarray(c, float)
    t, a, b = frame(c, up, closed)
    sec = np.broadcast_to(sec, (len(c),) + np.asarray(sec).shape[-2:])
    v = (c[:, None] + a[:, None] * sec[..., :1] + b[:, None] * sec[..., 1:]).reshape(-1, 3)
    n = sec.shape[1]
    T = grid_t(len(c), n, closed)
    if not closed:
        v = np.concatenate([v, c[:1], c[-1:]])
        k = np.arange(n)
        e = len(c) * n
        T = np.concatenate(
            [
                T,
                np.stack([np.full(n, e), k, (k + 1) % n], 1),
                np.stack([np.full(n, e + 1), e - n + (k + 1) % n, e - n + k], 1),
            ]
        )
    return v, T


def oval(a, b, n=12, p=2.0):
    u = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(u), np.sin(u)
    return np.stack([a * np.sign(c) * np.abs(c) ** (2 / p), b * np.sign(s) * np.abs(s) ** (2 / p)], 1)


def ball(c, r, n=10):
    r = np.broadcast_to(r, 3)
    a = np.linspace(0, np.pi, n)[:, None]
    u = np.linspace(0, 2 * np.pi, n * 2, endpoint=False)[None]
    return np.asarray(c) + np.stack(
        [np.sin(a) * np.cos(u), np.sin(a) * np.sin(u), np.cos(a) * np.ones_like(u)], -1
    ).reshape(-1, 3) * r, grid_t(n, n * 2)


def lathe(prof, c, axis, ex=(1, 1), turn=(0, 0, 1.0), n=40, pleat=(0, 0)):
    """profile (along the axis, radius) turned round axis at c; ex: how much wider it is along turn and across"""
    prof = np.array(prof, float)
    axis = unit(np.array(axis, float))
    a = np.array(turn, float)
    a = unit(a - (a @ axis) * axis)
    b = np.cross(axis, a)
    u = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return (
        np.asarray(c)
        + axis * prof[:, None, :1]
        + prof[:, None, 1:]
        * (1 - pleat[1] * (0.5 + 0.5 * np.cos(pleat[0] * u[None, :, None])) ** 6)
        * (np.cos(u)[None, :, None] * a * ex[0] + np.sin(u)[None, :, None] * b * ex[1])
    ).reshape(-1, 3), grid_t(len(prof), n)


def smooth(P, n=200):
    from scipy.interpolate import CubicSpline

    P = np.array(P, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1) ** 0.5)]
    q = CubicSpline(d, P)(np.linspace(0, d[-1], 2000))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    u = np.linspace(0, s[-1], n)
    return np.stack([np.interp(u, s, q[:, i]) for i in range(q.shape[1])], 1)


class Front:
    """the frontmost place of skin or cloth at x, z"""

    def __init__(s, nn):
        V, T = body(nn)
        s.V = V
        s.T = T
        s.o, s.s = raster.draw(
            np.c_[(V[:, 0] + 30) * 8, (V[:, 2] - EYE + 90) * 8],
            T,
            (480, 880),
            V[:, 1:2].astype("f4"),
            depth=V[:, 1].astype("f4"),
        )

    def __call__(s, x, z):
        i = np.clip(((np.asarray(z) + 90) * 8).astype(int), 0, 879)
        j = np.clip(((np.asarray(x) + 30) * 8).astype(int), 0, 479)
        return s.o[i, j, 0]


def necklace(K, F, pts, mat, r=0.075, every=0, bead=0.0, off=0.18, sides=True):
    """pts: half of it seen from the front (x, z from the eyes), from the middle up to the neck; on round behind the neck. Hangs taut over what is beneath"""
    q = smooth(pts, 140)
    x, z = q[:, 0], q[:, 1]
    y = F(x, z) + off
    n = len(y)
    y = np.maximum(g1(y, 3, mode="nearest"), y)
    half = np.c_[x, y, z + EYE]
    if sides:  # on round her neck, just off the skin at every angle and height
        n_ = len(rd("body", "v", "<f4")) // 3 + len(rd("face", "v", "<f4")) // 3
        q_ = F.V[:n_]
        z0 = half[-1, 2]
        q_ = q_[(q_[:, 2] > z0 - 1.5) & (q_[:, 2] < z0 + 5) & (np.abs(q_[:, 0]) < 9)]
        m_ = q_[np.abs(q_[:, 2] - z0 - 3) < 1]
        yc = (m_[:, 1].min() + m_[:, 1].max()) / 2
        an = np.arctan2(np.abs(q_[:, 0]), -(q_[:, 1] - yc))
        ra = np.hypot(q_[:, 0], q_[:, 1] - yc)
        a0 = np.arctan2(half[-1, 0], -(half[-1, 1] - yc))
        aa = np.linspace(a0, 0, 60)
        f_ = (a0 - aa) / a0
        zz = z0 + 1.5 * st(0, 0.22, f_)
        r0 = np.hypot(half[-1, 0], half[-1, 1] - yc)
        rr = np.array(
            [
                (lambda m: np.percentile(ra[m], 55) if m.any() else np.nan)(
                    (np.abs(an - a) < 0.16) & (np.abs(q_[:, 2] - z_) < 0.6)
                )
                for a, z_ in zip(aa, zz)
            ]
        )
        ok = np.isfinite(rr)
        rr = g1(np.interp(aa[::-1], aa[ok][::-1], rr[ok][::-1])[::-1], 1.5, mode="nearest") + off
        w_ = 1 - st(0, 0.12, f_)
        rr = rr * (1 - w_) + r0 * w_
        back = np.c_[rr * np.sin(aa), yc - rr * np.cos(aa), zz]
    else:
        back = half[-1:]
    c = np.concatenate([half, back[1:]])
    full = np.concatenate([(c * [-1, 1, 1])[::-1], c[1:]])
    full = lay(F, full, off * 0.8) if sides else full
    thin = np.clip(1 - 0.45 * st(4.5, 7.5, np.abs(full[:, 0])) - 0.45 * (full[:, 1] < 0), 0.5, 1)[
        :, None, None
    ]
    K.add(mat, *sweep(full, oval(r, r, 8)[None] * thin, up=[0, 0.7, 0.7]))
    if every:
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(full, axis=0), axis=1))]
        for u in np.arange(every / 2, s[-1], every):
            c_ = [np.interp(u, s, full[:, i]) for i in range(3)]
            K.add(mat, *ball(c_, bead * (0.6 if c_[1] < 1 else 1), 6))
    return half[0]


def lay(F, c, off):
    """a closed chain drawn tight round the neck: evened out behind the collarbones and kept just off what lies under it"""
    from scipy.spatial import cKDTree

    V, T = F.V, F.T
    q = V[T]
    n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    m = q.mean(1)
    k = (m[:, 2] > c[:, 2].min() - 3) & (m[:, 2] < EYE - 9.5) & (np.abs(m[:, 0]) < 14)
    m, n, q = m[k], unit(n[k]), q[k]
    ce = np.array([0, 1.5])
    n *= np.sign(((m[:, :2] - ce) * n[:, :2]).sum(1) + n[:, 2] * 0.6)[:, None]
    bc = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [1 / 3] * 3])
    p = np.einsum("kc,ncd->nkd", bc, q).reshape(-1, 3)
    n = np.repeat(n, len(bc), 0)
    tr = cKDTree(p) if fitnative.LIB is None else None
    c = np.array(c)
    w = np.maximum(st(3.2, 5.5, np.abs(c[:, 0])), (c[:, 1] < ce[1]))[:, None]
    for i in range(120):
        c = c + w * (0.5 * (np.roll(c, 1, 0) + np.roll(c, -1, 0)) - c) * 0.8
        d, j = fitnative.knn_pt(p, c, 6) if fitnative.LIB is not None else tr.query(c, k=6)
        h = np.median(((c[:, None] - p[j]) * n[j]).sum(2), 1)
        nn = unit(n[j].mean(1))
        c = c + w * nn * np.clip(off - h, -0.12, 0.3)[:, None] * (d[:, 0] < 3)[:, None]
    for _ in range(4):
        c = c + w * (0.5 * (np.roll(c, 1, 0) + np.roll(c, -1, 0)) - c) * 0.5
    return c


def box(c, s, rot=0):
    v = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]) * s
    t = np.array(
        [
            [0, 1, 3],
            [0, 3, 2],
            [4, 6, 7],
            [4, 7, 5],
            [0, 4, 5],
            [0, 5, 1],
            [2, 3, 7],
            [2, 7, 6],
            [0, 2, 6],
            [0, 6, 4],
            [1, 5, 7],
            [1, 7, 3],
        ]
    )
    return v + c, t


def bands(K, style):  # round the ends of plaits
    c, t, r = json.load(open(f"hair/{WHO}_{style}_band.json"))
    for d in (-0.24, 0.24):
        K.both(
            "matt_black",
            *sweep(
                np.array(c)
                + np.array(t) * d
                + (
                    lambda u: (
                        np.stack([np.cos(u), np.sin(u)], 1)
                        @ np.stack(
                            [unit(np.cross(t, [0, 1.0, 0])), unit(np.cross(t, np.cross(t, [0, 1.0, 0])))]
                        )
                        * (r * 0.66)
                    )
                )(np.linspace(0, 2 * np.pi, 28, endpoint=False)),
                oval(0.27, 0.17, 8),
                up=np.array(t),
                closed=True,
            ),
        )


def headphones(K):
    y0 = 1.5
    e = EYE + 1.2  # as high over her eyes as drawn
    for sg, add in ((1, K.both),):
        c = np.array([8.15, y0, e - 1.8])
        ax = [1, 0.06, 0.05]
        add(
            "black_leather",
            *lathe(
                [
                    (-1.5, 0),
                    (-1.6, 3.0),
                    (-1.5, 3.8),
                    (-1.1, 4.4),
                    (-0.4, 4.6),
                    (0.3, 4.4),
                    (0.5, 3.85),
                    (0.75, 4.1),
                    (1.2, 4.1),
                    (1.45, 3.7),
                ],
                c,
                ax,
                (1.1, 1.0),
                n=288,
                pleat=(44, 0.016),
            ),
        )
        add(
            "black_plastic",
            *lathe(
                [
                    (1.3, 3.6),
                    (1.4, 4.05),
                    (1.8, 4.15),
                    (2.2, 3.95),
                    (2.35, 3.3),
                    (2.35, 3.05),
                    (2.2, 2.95),
                    (2.2, 2.85),
                    (2.5, 2.75),
                    (2.6, 2.0),
                    (2.6, 0),
                ],
                c,
                ax,
                (1.16, 1.0),
                n=72,
            ),
        )
        add(
            "steel_dark",
            *lathe(
                [(2.42, 2.72), (2.6, 2.72), (2.66, 2.62), (2.62, 2.5), (2.45, 2.5)], c, ax, (1.16, 1.0), n=72
            ),
        )
        arm = smooth(
            [
                (10.5, y0 + 0.1, e + 1.6),
                (10.36, y0, e + 3.4),
                (9.6, y0 - 0.1, e + 5.4),
                (8.6, y0 - 0.2, e + 7.4),
            ],
            30,
        )
        w = np.interp(np.arange(30), [0, 8, 20, 29], [1.45, 1.15, 1.05, 1.4])[:, None, None]
        add(
            "black_plastic",
            *sweep(
                arm, oval(1, 1, 20, 3.5)[None] * np.concatenate([np.full_like(w, 0.28), w], 2), up=[1, 0, 0]
            ),
        )
    u = np.linspace(-1.02, 1.02, 90) * np.pi / 2 * 0.93
    R = np.array([9.95, 12.15])
    band = np.stack(
        [
            np.sign(u) * np.abs(np.sin(u)) ** 0.8 * (R[0] + 0.1),
            np.full(90, y0 - 0.2),
            e - 0.1 + np.cos(u) * R[1],
        ],
        1,
    )
    K.add(
        "black_plastic",
        *sweep(band, oval(0.33, 1.7, 24, 3.2), up=unit(np.stack([np.sin(u), u * 0, np.cos(u)], 1))),
    )
    m = np.abs(u) < 1.46
    tp = 1 - 0.75 * st(0.75, 1.4, np.abs(u))[:, None]
    ln = band[m] - unit(np.stack([np.sin(u), u * 0, np.cos(u)], 1))[m] * 0.95 * tp[m]
    K.add(
        "black_leather",
        *sweep(
            ln,
            oval(1, 1, 20, 2.6)[None] * np.concatenate([0.8 * tp, 1.25 * (0.6 + 0.4 * tp)], 1)[m][:, None],
            up=unit(np.stack([np.sin(u), u * 0, np.cos(u)], 1))[m],
        ),
    )


SOLE = (
    (0.88, 0),
    (1.00, 0.05),
    (1.07, 0.18),
    (1.11, 0.36),
    (1.10, 0.50),
    (1.045, 0.54),
    (1.045, 0.60),
    (1.10, 0.65),
    (1.09, 0.86),
    (1.03, 0.96),
    (0.98, 1.0),
)  # round the sole from below: how wide, how high; a groove at half height


def trainers(K, upper="cream", sole="white_rubber", off=0.75, h_sole=(3.0, 2.4), toe=5.6, collar=10.5):
    """from the foot's own footprint: a thick sole and a closed upper"""
    V = rd("body", "v", "<f4").reshape(-1, 3)
    for sg in (1, -1):
        f = V[(V[:, 0] * sg > 0) & (V[:, 2] < 7)]
        fp = f[:, :2]
        a = fp[np.argmin(fp[:, 1])]
        b = fp[np.argmax(fp[:, 1])]
        ax = unit(b - a)
        la = np.array([ax[1], -ax[0]])
        s = (fp - a) @ ax
        l = (fp - a) @ la
        L0, L1 = s.min() - 0.9, s.max() + 1.7
        S = np.linspace(0, 1, 60)
        S = np.where(
            S > 0.84,
            1 - 0.16 * (np.maximum(1 - S, 0) / 0.16) ** 1.8,
            np.where(S < 0.12, 0.12 * (S / 0.12) ** 1.6, S),
        )
        lo = np.zeros(60)
        hi = np.zeros(60)
        for i, x in enumerate(S):
            m = np.abs(s - (L0 + (L1 - L0) * x)) < 1.1
            lo[i], hi[i] = (l[m].min(), l[m].max()) if m.sum() > 3 else (np.nan, np.nan)
        ok = np.isfinite(lo)
        lo, hi = (g1(np.interp(S, S[ok], q[ok]), 3, mode="nearest") for q in (lo, hi))
        mid = (lo + hi) / 2
        w = (hi - lo) / 2 + off
        k_ = int(np.searchsorted(S, 0.74))
        w[k_:] = np.maximum(w[k_:], w[k_] * (1 - 0.12 * (S[k_:] - S[k_]) / 0.26))
        mid[k_:] = mid[k_:] * 0.35 + mid[k_] * 0.65
        mid = g1(mid, 2, mode="nearest")
        end = np.minimum(1, np.sqrt(np.clip(1 - ((S - 0.17) / 0.17) ** 2, 0, 1)) * (S < 0.17) + (S >= 0.17))
        tip = np.minimum(
            1, (np.clip(1 - (np.maximum(S - 0.80, 0) / 0.20) ** 2.6, 0, 1)) ** 0.5 * (S > 0.80) + (S <= 0.80)
        )
        w = w * np.maximum(end * tip, 0.02)
        x_ = L0 + (L1 - L0) * S
        P = lambda q, z: np.c_[a + q[:, :1] * ax + q[:, 1:] * la, z]

        def loop(g):
            r = np.c_[x_, mid + w * g]
            e = np.c_[x_, mid - w * g][::-1]
            o = np.concatenate([r, e])
            c = o.mean(0)
            return o, c

        ztop = np.interp(
            S, [0, 0.35, 0.7, 1], [h_sole[0] + 0.5, h_sole[0] * 0.95, h_sole[1], h_sole[1] + 0.1]
        )
        rock = (
            0.9 * st(0.78, 1.0, S) + 0.3 * st(0.1, 0, S)
            if 0
            else 0.9 * st(0.78, 1.0, S)
            + 0.35 * (1 - st(0, 0.12, S))
            + 1.25 * np.exp(-(((S - 0.40) / 0.050) ** 4))
        )
        R_ = []  # toe up, a hollow under the arch
        ztop = (
            ztop
            + 0.35 * np.exp(-(((S - 0.12) / 0.12) ** 2))
            - 0.35 * np.exp(-(((S - 0.5) / 0.15) ** 2))
            + 0.45 * st(0.84, 0.95, S)
        )  # heel high, waist low, a bumper up over the toe
        for g, t in SOLE:
            o, _ = loop(g)
            o[:, 0] -= (0.9 * t**2 + 0.5 * (1 - min(t / 0.25, 1)) ** 2) * np.r_[
                st(0.86, 1.0, S), st(0.86, 1.0, S)[::-1]
            ]
            z = rock + (ztop - rock) * t
            R_.append(P(o, np.r_[z, z[::-1]]))
        v = np.concatenate(R_ + [P(np.array([[x_.mean(), mid.mean()]]), np.array([0.3]))])
        n = 120
        T = grid_t(len(SOLE), n)
        k = np.arange(n)
        T = np.concatenate([T, np.stack([np.full(n, len(SOLE) * n), (k + 1) % n, k], 1)])
        K.add(sole, v, T if sg > 0 else T)
        # upper: arches from side to side of the sole
        top = np.interp(
            S,
            [0, 0.05, 0.16, 0.30, 0.42, 0.60, 0.80, 0.93, 1],
            [5, 8.4, collar, collar + 0.4, collar - 0.2, 8.2, toe + 0.2, toe - 1.4, h_sole[1] + 0.5],
        )
        u = np.linspace(0, np.pi, 25)
        arch = []
        for i in range(60):
            c_ = np.cos(u)
            s_ = np.sin(u)
            r = np.c_[
                np.full(25, x_[i] - 1.15 * st(0.86, 1.0, S[i])),
                mid[i]
                + w[i]
                * 0.97
                * np.sign(c_)
                * np.abs(c_) ** 0.75
                * (1 - 0.22 * s_ * np.interp(S[i], [0.1, 0.45, 0.8], [1.2, 1.0, 0.1])),
            ]
            arch.append(P(r, ztop[i] - 0.2 + (max(top[i] - ztop[i], 0.2)) * s_**0.7))
        K.add(upper, np.concatenate(arch), grid_t(60, 25, wrap_b=False))
        A = np.array(arch)
        N_ = np.cross(np.gradient(A, axis=0), np.gradient(A, axis=1))
        N_ *= np.sign((N_ * (A - A.mean((0, 1)))).sum(2, keepdims=True))
        N_ = unit(N_)

        def plate(
            i0, i1, j0, j1, h=0.16, mat=upper, cut=lambda i, j: 0.0, seam=True
        ):  # a sewn-on piece, raised with a rounded border and a stitch line inside it
            I, J = np.meshgrid(np.linspace(i0, i1, 28), np.linspace(j0, j1, 22), indexing="ij")
            a_, b_ = np.linspace(0, 1, 28)[:, None], np.linspace(0, 1, 22)[None]
            I = I + cut(a_, b_)
            if fitnative.LIB is not None:
                cyx = np.stack([I.ravel(), J.ravel()], -1)
                at = lambda G: fitnative.map_coords_2d(G, cyx, order=1, mode="nearest").reshape(*I.shape, G.shape[-1])
            else:
                from scipy.ndimage import map_coordinates as mc

                at = lambda G: np.stack([mc(G[..., c], [I, J], order=1, mode="nearest") for c in range(3)], -1)
            e_ = np.minimum(
                np.minimum(a_, 1 - a_) * (i1 - i0) * 0.45, np.minimum(b_, 1 - b_) * (j1 - j0) * 0.45
            )
            q = at(A) + at(N_) * (h * np.sqrt(np.clip(e_ / 0.35, 0, 1)) - 0.03)[..., None]
            K.add(mat, q.reshape(-1, 3), grid_t(28, 22, wrap_b=False))
            i_ = np.r_[np.full(16, 2), np.arange(2, 26), np.full(16, 25), np.arange(25, 1, -1)]
            j_ = np.r_[
                np.linspace(2, 19, 16).astype(int),
                np.full(24, 19),
                np.linspace(19, 2, 16).astype(int),
                np.full(24, 2),
            ]
            K.add(
                mat + "_seam",
                *sweep(
                    g1(q[i_, j_], 1.0, axis=0, mode="wrap"), oval(0.09, 0.10, 6), up=[0, 0, 1.0], closed=True
                ),
            ) if seam else 0
            return q

        plate(49, 57, 1, 23, 0.18, cut=lambda a, b: (1 - a) * 2.5 * (1 - (2 * b - 1) ** 2))
        for j0, j1 in ((0, 7), (17, 24)):
            plate(30, 50, j0, j1, 0.14)
        for j0, j1 in ((5, 9.5), (14.5, 19)):
            plate(22, 42, j0, j1, 0.20)
        for j0, j1 in ((0, 9), (15, 24)):
            plate(3, 16, j0, j1, 0.16)
        for i in range(28, 50, 3):
            K.add(
                "lace",
                *sweep(
                    np.concatenate([A[i][7:18] + N_[i][7:18] * 0.24]), oval(0.11, 0.32, 10), up=N_[i][7:18]
                ),
            )
        for g_, z_ in ((1.045, 0.56), (1.0, 0.985)):
            o, _ = loop(g_)
            o[:, 0] -= (0.9 * z_**2) * np.r_[st(0.86, 1.0, S), st(0.86, 1.0, S)[::-1]]
            zz = rock + (ztop - rock) * z_
            ln = P(o, np.r_[zz, zz[::-1]])
            K.add(
                upper + "_seam", *sweep(ln, oval(0.14, 0.10, 6), up=[0, 0, 1.0], closed=True)
            )  # in the groove, and where sole meets upper
        for s0 in (0.16, 0.24, 0.56, 0.66, 0.76, 0.86):  # notches of the tread
            i = int(s0 * 59)
            for q_ in (1, -1):
                c = P(np.array([[x_[i], mid[i] + q_ * w[i] * 1.05]]), np.array([rock[i] + 0.30]))[0]
                K.add(upper + "_seam", *box(c, (0.55, 0.28, 0.62)))


def cross(K, mat, c, h=3.0, w=2.1, r=0.14, F=None):
    """hangs from c; lies against what is beneath it"""
    c = np.array(c) + [0, 0.12, 0]
    sl = (
        0.0
        if F is None
        else max(
            0.0,
            max(
                (float(F(0.0, c[2] - EYE - h * t)) - float(F(0.0, c[2] - EYE))) / (h * t)
                for t in (0.33, 0.66, 1.0)
            ),
        )
    )
    for v, t in (
        box(c + [0, 0, -h * 0.5], (r * 2, r * 1.4, h)),
        box(c + [0, 0, -h * 0.36], (w, r * 1.4, r * 2)),
        ball(c + [0, 0, 0.12], 0.16, 6),
    ):
        v = np.array(v, float)
        v[:, 1] += np.maximum(c[2] - v[:, 2], 0) * sl + 0.12
        K.add(mat, v, t)


def hair_tie(K, at, r=1.05, wind=3, mat="tie"):
    """a thin elastic wound round gathered hair; at: from the middle between her ears at eye height, as `tie` in hairstyles.py"""
    V = rd("face", "v", "<f4").reshape(-1, 3)
    q = V[np.abs(V[:, 2] - EYE) < 2]
    ear = q[np.abs(q[:, 0]) > np.percentile(np.abs(q[:, 0]), 97)][:, 1].mean()
    c = np.array([0, ear, EYE]) + at
    ax = unit(np.array([0, -0.55, -0.83]))
    u = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    b = np.cross(ax, [1.0, 0, 0])
    for i in range(wind):
        K.add(
            mat,
            *sweep(
                c
                + ax * (i - (wind - 1) / 2) * 0.36
                + r * (np.cos(u)[:, None] * np.array([1.15, 0, 0]) + np.sin(u)[:, None] * b),
                oval(0.2, 0.2, 8),
                up=np.broadcast_to(ax, (40, 3)),
                closed=True,
            ),
        )


HAT = dict(
    at=(0.0, 3.1, 2.8), tilt=25.0, crown=(9.5, 11.2), high=13.5, brim=19.3
)  # from between her ears at eye height; tipped back by so many degrees; half the crown's width and length at the brim, its height, the brim's radius


def straw_hat(K, at, tilt, crown, high, brim):
    """a woven hat: coiled crown with a pinched top, a band of zigzags, an openwork brim"""
    V = rd("face", "v", "<f4").reshape(-1, 3)
    q = V[np.abs(V[:, 2] - EYE) < 2]
    ear = q[np.abs(q[:, 0]) > np.percentile(np.abs(q[:, 0]), 97)][:, 1].mean()
    c = np.array([0, ear, EYE]) + at
    t = np.radians(tilt)
    R = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    n = 720
    u = np.linspace(0, 2 * np.pi, n, endpoint=False)
    cs, sn = np.cos(u), np.sin(u)

    def sheet(
        rad, h, pick
    ):  # rad: rows x 2 half axes, h: rows (x n); pick: which material each cell has, "" for a hole
        X = np.stack(
            [
                rad[:, :1] * cs,
                rad[:, 1:] * sn,
                np.broadcast_to(h if h.ndim == 2 else h[:, None], (len(rad), n)),
            ],
            -1,
        )
        T = grid_t(len(rad), n)
        m = len(rad) - 1
        i, j = np.meshgrid(np.arange(m), np.arange(n), indexing="ij")
        g = np.tile(pick(i.ravel() / m, j.ravel() / n), 2)
        for a in np.unique(g):
            if a:
                k, w = np.unique(T[g == a], return_inverse=True)
                K.add(a, (X.reshape(-1, 3) @ R.T + c)[k], w.reshape(-1, 3))

    # crown: up the side, over the shoulder, to the middle of the top; coils of straw stand out a little
    s = np.linspace(0, 1, 150)
    side = np.where(
        s < 0.62,
        1 - 0.13 * (s / 0.62) ** 1.3,
        0.87 * np.sqrt(np.clip(1 - np.clip((s - 0.62) / 0.38, 0, 1) ** 2.6, 0, 1)),
    )
    z = np.where(
        s < 0.62,
        high * 0.80 * s / 0.62,
        high * (0.80 + 0.20 * np.sin(np.clip((s - 0.62) / 0.38, 0, 1) * np.pi / 2) ** 0.8),
    )
    coil = 0.07 * np.abs(np.sin(s * np.pi * 34))
    rad = np.maximum(side, 0.004)[:, None] * np.array(crown) + coil[:, None] * (side > 0.1)[:, None]
    H = np.repeat(z[:, None], n, 1)
    xx, yy = rad[:, :1] * cs, rad[:, 1:] * sn
    H = H - st(0.55, 0.8, s)[:, None] * (
        2.6 * np.exp(-((xx / 2.3) ** 2) - ((yy + 1.0) / 7.0) ** 4)
        + 1.3 * np.exp(-(((np.abs(xx) - 6.0) / 2.0) ** 2) - ((yy - 6.5) / 3.0) ** 2)
    )

    def crownmat(a, b):
        k = np.floor(b * n / 2) + np.floor(a * 75)
        zz = np.abs((b * 26) % 1 - 0.5) * 2
        band = (a > 0.10) & (a < 0.33)
        y = (a - 0.10) / 0.23
        w = np.abs(y - 0.15 - 0.7 * zz) < 0.15
        o = np.where((k % 3) == 0, "straw_dark", "straw_brown").astype(object)
        o[band] = np.where(w, "straw", "straw_dark")[band]
        o[band & (np.abs(y - 0.5) > 0.43)] = "straw_brown"
        o[a < 0.07] = "straw_dark"
        return o

    sheet(rad, H, crownmat)
    # brim, both sides of it: leaves cut out of it in two rings, the edge rolled
    r_ = np.linspace(0, 1, 64)
    base = np.array(crown)
    lip = lambda e: base + (brim - base) * e
    curl = lambda e: -0.9 * np.sin(e * np.pi) * 0.6 + 0.9 * e**3

    def brimmat(a, b):
        ring = lambda lo, hi, m, sh, fat: (
            lambda e, q: (e > 0) & (e < 1) & (np.abs(q) < fat * np.sin(np.clip(e, 0, 1) * np.pi) ** 0.8)
        )((a - lo) / (hi - lo), ((b * m + sh + 0.35 * (a - lo) / (hi - lo)) % 1) - 0.5)
        hole = ring(0.18, 0.46, 52, 0, 0.27) | ring(0.54, 0.86, 64, 0.3, 0.27)
        near = ring(0.14, 0.50, 52, 0, 0.42) | ring(0.50, 0.90, 64, 0.3, 0.42)
        k = np.floor(a * 40) + np.floor(b * n / 3)
        o = np.where(k % 2 == 0, "straw_brown", "straw_dark").astype(object)
        o[near & (k % 3 != 0)] = "straw"
        o[hole] = ""
        return o

    for d in (0.09, -0.09):
        sheet(np.stack([lip(e) for e in r_]), curl(r_) + d, brimmat)
    e = np.stack([brim * cs, brim * sn, np.full(n, 0.9)], 1)[::4] @ R.T + c
    K.add("straw_brown", *sweep(e, oval(0.24, 0.24, 8), closed=True))
    return R, c


def under_hat(R, c, crown, high, style="face", name="05"):
    """the same hair for wearing with the hat: whatever stood higher than the brim is pressed in beneath the crown"""
    src = f"hair/{WHO}_{style}_0.bin"  # a copy of what groom.py wrote, kept before hair_abc.exe takes it
    b = np.fromfile(src, "u1")
    n, k = np.frombuffer(b[:8], "<i4")
    A = np.frombuffer(b[8:], "<f4").copy()
    Y = A[: n * k * 3].reshape(-1, 3)
    q = (Y - c) @ R
    e = np.hypot(q[:, 0] / (crown[0] - 0.5), q[:, 1] / (crown[1] - 0.5))
    lim = np.interp(q[:, 2], [-2.2, -0.9, high * 0.6, high], [9.0, 1.0, 0.86, 0.3])
    w = np.where(q[:, 2] > -2.2, np.minimum(1, lim / np.maximum(e, 1e-3)), 1.0)
    q[:, :2] *= w[:, None]
    top = high - 4.6
    q[:, 2] = np.where(q[:, 2] > top, top - 0.02 * (q[:, 2] - top), q[:, 2])
    Y[:] = q @ R.T + c
    with open(f"hair/{WHO}_{name}.bin", "wb") as g:
        np.array([n, k], "<i4").tofile(g)
        A.tofile(g)
    import shutil

    [shutil.copy(f"hair/{WHO}_{style}_{x}", f"hair/{WHO}_{name}_{x}") for x in ("1.abc", "map.json")]
    print("hair under the hat", round(float((w < 1).mean()), 2), "of it pressed in")


def flat(nn, z0, z1, n=180, reach=17, cloth=False):
    """how far cloth or skin reaches from her middle at each angle between two heights; the middle"""
    V, _ = body(nn)
    V = V[len(rd("body", "v", "<f4")) // 3 + len(rd("face", "v", "<f4")) // 3 :] if cloth else V
    q = V[(V[:, 2] > z0) & (V[:, 2] < z1) & (np.abs(V[:, 0]) < reach)]
    c = np.array([0, (q[:, 1].min() + q[:, 1].max()) / 2])
    d = q[:, :2] - c
    a = np.arctan2(d[:, 0], d[:, 1])
    r = np.hypot(*d.T)
    u = np.linspace(-np.pi, np.pi, n, endpoint=False)
    R = np.array(
        [
            (lambda m: np.percentile(r[m], 96) if m.sum() > 3 else np.nan)(
                np.abs(np.angle(np.exp(1j * (a - b)))) < 0.05
            )
            for b in u
        ]
    )
    k = np.isfinite(R)
    return c, u, g1(np.interp(u, u[k], R[k], period=2 * np.pi), 2, mode="wrap")


def ribbon(K, mat, c, wide, out, thick=0.16, cup=0.0, m=13, folds=0.0):
    """a strip of cloth along c: its half width there (vector), which way is outwards, how far its middle bulges; two sides and an edge"""
    c, wide, out = (np.asarray(q, float) for q in (c, wide, out))
    s = np.linspace(-1, 1, m)
    w = c[:, None] + wide[:, None] * s[None, :, None]
    o = (
        unit(out)[:, None]
        * (
            np.asarray(cup).reshape(-1, 1) * (1 - s**2)
            + np.asarray(folds).reshape(-1, 1) * np.sin(s * np.pi * 2.5)
        )[..., None]
    )
    loop = np.concatenate([w + o, (w + o - unit(out)[:, None] * thick)[:, ::-1]], 1)
    n = 2 * m
    T = grid_t(len(c), n)
    k = np.arange(1, m)
    e = (len(c) - 1) * n
    cap = lambda b: np.concatenate(
        [np.stack([b + k - 1, b + k, b + n - 1 - k], 1), np.stack([b + k - 1, b + n - 1 - k, b + n - k], 1)]
    )
    K.add(mat, loop.reshape(-1, 3), np.concatenate([T, cap(0)[:, ::-1], cap(e)]))


def sash(
    K,
    nn,
    mat,
    z,
    at,
    loops=(8.6, -4.6, 3.4),
    tails=((-5.6, -23.0), (5.3, -23.0), 3.4),
    off=0.30,
    reach=17,
    clear=0.35,
    lean=-0.30,
    slant=1.25,
    cloth=False,
):
    """a sash round the waist between two heights, tied in a bow in front. at: x and height of the knot; loops: how far out, how far down their ends hang, half their height there; tails: where the ends hang (x, z from the knot), half their width"""
    c, u, R = flat(nn, z[0] - 1, z[1] + 1, reach=reach, cloth=cloth)
    n = len(u)
    m = 9
    h = np.linspace(0, 1, m)
    P = []
    for i, t in enumerate(h):
        r = R + off + 0.10 * np.sin(t * np.pi) + 0.10 * np.sin(t * 9.4 + 1.2 * np.sin(u * 2))
        P.append(
            np.c_[
                c[0] + r * np.sin(u),
                c[1] + r * np.cos(u),
                np.full(n, z[0] + (z[1] - z[0]) * t),
            ]
        )
    ins = [np.c_[c[0] + (R - 0.4) * np.sin(u), c[1] + (R - 0.4) * np.cos(u), np.full(n, q)] for q in (z[1], z[0])]
    K.add(mat, np.concatenate(P + ins), grid_t(m + 2, n, wrap_a=True))
    y0 = c[1] + np.interp(np.arctan2(at[0], 10.0), u, R) * np.cos(np.arctan2(at[0], 10.0)) + off
    k0 = np.array([at[0], y0 + 1.0, at[1]])
    F = Front(nn)
    a = np.linspace(0, np.pi * 2, 28, endpoint=False)
    q = []
    for s in np.linspace(-1, 1, 15):
        w = (1.35 + 0.35 * abs(s) ** 2) * np.sqrt(max(1 - abs(s) ** 6, 0.05))
        q.append(
            np.c_[
                k0[0] + w * np.cos(a) * (1 + 0.05 * np.sin(a * 5)),
                k0[1] + (1.15 * np.sin(a) + 0.10 * np.sin(6 * a)) * (1 - 0.25 * s * s),
                np.full(28, k0[2] + 2.0 * s),
            ]
        )
    q = np.concatenate(q + [k0[None] + [0, 0, -2.0], k0[None] + [0, 0, 2.0]])
    N = 15 * 28
    b = np.arange(28)
    K.add(
        mat,
        q,
        np.concatenate(
            [
                grid_t(15, 28),
                np.stack([np.full(28, N), (b + 1) % 28, b], 1),
                np.stack([np.full(28, N + 1), N - 28 + b, N - 28 + (b + 1) % 28], 1),
            ]
        ),
    )
    for sg in (-1, 1):
        ox, dz, hh = loops
        t = np.linspace(0, 1, 40)
        back = t > 0.5
        s = np.where(back, 2 - 2 * t, 2 * t)  # out along the front, round the end, back behind
        x = k0[0] + sg * (0.8 + ox * np.sin(s * np.pi / 2) ** 0.9)
        zz = k0[2] + dz * s**1.25
        dp = 0.5 + 1.7 * np.sin(np.pi * np.minimum(s, 1) * 0.62) * np.where(back, -0.35, 1.0)
        yy = k0[1] - 0.2 + dp
        half = 1.1 + (hh - 1.1) * s**0.8
        w_ = np.c_[sg * np.full(40, lean) * s, np.zeros(40), np.ones(40)] * half[:, None]
        e_ = np.exp(-(((t - 0.5) / 0.09) ** 2))
        ribbon(
            K,
            mat,
            np.c_[x, yy, zz],
            w_,
            np.c_[sg * 0.9 * e_ + 0.0, np.where(back, -1.0, 1.0) * (1 - e_), np.zeros(40)],
            0.14,
            cup=0.35 * s,
            folds=0.16 * (1 - s * 0.75),
        )
    for i, (tx, tz) in enumerate(tails[:2]):
        t = np.linspace(0, 1, 44)
        x = k0[0] + tx * (0.10 + 0.90 * t**0.85)
        zz = k0[2] - 1.2 + (tz + 1.2) * t
        half = 1.0 + (tails[2] - 1.0) * st(0, 0.55, t)
        yy = np.array(
            [
                np.max(F(x_ + np.linspace(-1, 1, 5) * h_ * 0.9, np.full(5, z_ - EYE)))
                for x_, z_, h_ in zip(x, zz, half)
            ]
        )
        yy = (
            np.maximum.accumulate(g1(yy, 2, mode="nearest"))
            + clear
            + 0.5 * (1 - t)
            + 0.35 * np.sin(t * 5 + i * 1.7) * t
        )
        sg = np.sign(tx)
        w_ = np.c_[np.ones(44), np.zeros(44), -sg * 0.0 * t] * half[:, None]
        w_[:, 2] = sg * slant * st(0.80, 1, t)
        ribbon(
            K,
            mat,
            np.c_[x, yy, zz],
            w_,
            np.tile([0, 1.0, 0.1], (44, 1)),
            0.16,
            cup=0.25,
            folds=0.22 * (1 - t) ** 1.2,
        )


def buttons(K, nn, mat, at, r=0.65):
    """flat buttons with a rim and four holes' hollow, lying on the cloth: x, height of each"""
    F = Front(nn)
    for x, z in at:
        g = lambda a, b: float(F(a, b - EYE))
        y = g(x, z)
        s = np.array([-(g(x + 0.5, z) - g(x - 0.5, z)), 1.0, -(g(x, z + 0.6) - g(x, z - 0.6)) / 1.2])
        K.add(
            mat,
            *lathe(
                [
                    (-0.05, r * 0.96),
                    (0.12, r),
                    (0.24, r * 0.94),
                    (0.25, r * 0.80),
                    (0.17, r * 0.66),
                    (0.16, r * 0.3),
                    (0.12, 0),
                ],
                [x, y + 0.02, z],
                s,
                n=28,
            ),
        )


def heels(K, mat, top=(5.6, 5.2), low=(4.5, 4.4), sole=0.5, back=0.45):
    """block heels: length and width where they meet the shoe and on the floor. The floor lies `sole` under the ball of her foot"""
    V = rd("body", "v", "<f4").reshape(-1, 3)
    for sg in (1, -1):
        f = V[(V[:, 0] * sg > 0) & (V[:, 2] < 9)]
        y0, y1 = f[:, 1].min(), f[:, 1].max()
        fl = f[:, 2].min() - sole
        hl = f[f[:, 1] < y0 + top[0] + 1]
        bot = hl[hl[:, 2] < hl[:, 2].min() + 2.2]
        xm = (bot[:, 0].min() + bot[:, 0].max()) / 2
        q = f[(f[:, 1] > y0 + (y1 - y0) * 0.6)]
        ax = unit(np.array([q[:, 0].mean() - xm, q[:, 1].mean() - hl[:, 1].mean()]))
        la = np.array([ax[1], -ax[0]])
        a = np.array([xm, y0 - back])
        R_ = []
        for t in np.linspace(0, 1, 9):
            L_, W_ = (low[i] + (top[i] - low[i]) * t**1.6 for i in (0, 1))
            o = oval(L_ / 2, W_ / 2, 40, 3.2)
            p = a + (o[:, :1] + L_ / 2 + 0.35 * (1 - t)) * ax + o[:, 1:] * la
            z = np.full(40, fl + 0.02)
            if t > 0:
                d = np.array([np.min(hl[np.argsort(np.hypot(*(hl[:, :2] - c).T))[:12]][:, 2]) for c in p])
                z = fl + (g1(d, 3, mode="wrap") + 0.25 - fl) * t
            R_.append(np.c_[p, z])
        v = np.concatenate(R_ + [R_[0].mean(0)[None]])
        k = np.arange(40)
        T = np.concatenate([grid_t(9, 40), np.stack([np.full(40, 360), (k + 1) % 40, k], 1)])
        K.add(mat, v, T if sg > 0 else T)


from roster import table


def make(nn):
    parts = {}
    builders = dict(
        headphones=headphones,
        trainers=trainers,
        heels=heels,
        hair_tie=hair_tie,
        bands=bands,
        straw_hat=straw_hat,
    )
    for bone, kind, options in table("props")[WHO].get(nn, []):
        item = parts.setdefault(bone, Thing())
        if kind == "necklace":
            necklace(item, Front(nn), **options)
        elif kind in ("sash", "buttons"):
            {"sash": sash, "buttons": buttons}[kind](item, nn, **options)
        else:
            builders[kind](item, **options)
    for bone, item in parts.items():
        item.save(nn, bone)


for number in sys.argv[3:]:
    make(int(number))

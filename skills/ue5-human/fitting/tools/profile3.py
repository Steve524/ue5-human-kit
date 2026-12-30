"""profile3.py <work> <who..> [dry]: ear, corner of the jaw and neck brought to the drawn profile. Reads tmp-free data: PTS below, points on ours and on the drawing in the level picture of tmp/prof1.py (1000 px, 25.4 px to the cm), and the outlines of the two necks. Adds a "push3" lattice to heads/<who>.json and moves the posed meshes."""

import sys, os, json, numpy as np, cv2

sys.path[:0] = [".", ".", os.path.dirname(os.path.abspath(__file__))]
from scipy.interpolate import RBFInterpolator
from roster import table
import fitnative

R = os.path.dirname(os.path.abspath(__file__))
os.chdir(sys.argv[1])
K = 25.4
fwd_ = lambda w: json.load(open(R + "/posture.json"))[w][
    "fwd"
]  # how far forward her head stood when the lattice was made (final.py samples it there)
# ear: top, back, lobe, front of the top; jaw: from under the lobe to the throat. (ours, drawn); neck: how much narrower from the front
PTS = table("profile")


def save(h, j):  # beside it first, then in its place: other programs may be reading the file
    import time

    with open(j + ".new", "w") as q:
        json.dump(h, q)
    for i in range(40):
        try:
            os.replace(j + ".new", j)
            return
        except OSError:
            time.sleep(0.25)
    raise OSError(j + " is held by another program")


def level(
    w, size
):  # pictures' pixels <-> (y,z) as the profile camera of final.py sees her (3 m off, 7.5 degrees wide without hair)
    zt = json.load(open(f"fit_{w}.json"))["handles"]["64"][2] - 1
    k = size / 2 / np.tan(np.radians(3.75)) / 300
    sg = -1 if table("faces_left")[w] else 1
    return lambda q: np.c_[fwd_(w) + sg * (q[:, 0] - size / 2) / k, zt - (q[:, 1] - size / 2) / k]


st = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))


def mk(q):
    a = (np.abs(q.astype(int) - np.median(q[:30].reshape(-1, 3), 0)).sum(2) > 45).astype("u1")
    if fitnative.LIB is not None:
        a = fitnative.morph_close(a, 9, 9)
        n, L, S = fitnative.cc2d_with_stats(a)
    else:
        a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((9, 9)))
        n, L, S, _ = cv2.connectedComponentsWithStats(a)
    return L == 1 + np.argmax(S[1:, 4])


def line(p, n=9):
    p = np.array(p, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n)
    return np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]


B = table("edges_bald")


def outline(w, X, px):  # her own outline in the level picture, from the mesh
    import raster

    T = np.fromfile(f"ward/posed_{w}_face_t.bin", "<i4").reshape(-1, 3)[
        np.fromfile(f"ward/posed_{w}_face_m.bin", "<i4") == 8
    ]
    X = np.where(np.abs(X[:, :1]) > 9, np.nan, X)
    T = T[~np.isnan(X[T][..., 0]).any(1)]
    m = np.zeros((1000, 1000), "u1")
    cv2.fillPoly(m, [px[t].round().astype("i4") for t in T[:1]], 1)
    for t in T:
        cv2.fillConvexPoly(m, px[t].round().astype("i4"), 1)
    return m > 0


NIP = table("profile_nip")  # small things for the second go


def field(w):
    d = PTS[w]
    sg = -1 if table("faces_left")[w] else 1  # +1: she looks to the right of the picture
    o = cv2.resize(cv2.imread(f"shots/nohair/port_{w}_side.png"), (1000, 1000))
    im = cv2.imread(f"refs/bald/{w}_face.png")[:, B[w][2] : B[w][3]]
    A = np.load(f"tmp/lev_{w}.npz")["A"]
    im = cv2.warpAffine(im, A, (1000, 1000), borderMode=cv2.BORDER_REPLICATE)
    a, b = mk(im), mk(o)
    edge = lambda m, y, back: (lambda q: q.min() if (sg > 0) == back else q.max())(np.where(m[y])[0])
    src = []
    dst = []
    for y in range(500, 731, 23):
        src.append((edge(b, y, True), y))
        dst.append((edge(a, y, True), y))
    fr = []
    for y in range(700, 791, 18):
        fr.append(((edge(b, y, False), y), (edge(a, y, False), y)))
    src += [f[0] for f in fr]
    dst += [f[1] for f in fr]
    lx = dst[10][0] - src[10][0]
    fx = (
        [(edge(b, y, False) - sg * k, y) for y in (330, 400, 470, 550, 600, 640) for k in (12, 90)]
        + [
            (500 + sg * a_, y)
            for a_, y in ((110, 330), (120, 420), (125, 500), (-60, 250), (60, 250), (-160, 300), (-190, 380))
        ]
        + [(500 - sg * t, 940) for t in (260, 130, 0, -130)]
    )
    src += fx
    dst += fx
    low = [(src[10][0], 800), (src[10][0] - sg * 20, 850)]
    src += low
    dst += [(low[0][0] + lx * 0.6, 800), (low[1][0] + lx * 0.25, 850)]
    med = (np.array(src, float), np.array(dst, float))
    lat = (
        np.r_[med[0], line(d["ear"][:3], 5), [d["ear"][3]], line(d["jaw"])],
        np.r_[med[1], line(d["EAR"][:3], 5), [d["EAR"][3]], line(d["JAW"])],
    )
    return med, lat, sg


from roster import everybody

EYES = {w: table("adjustments")[w]["eyes"] for w in everybody() if "eyes" in table("adjustments")[w]}
SPOT = {}
_s = table("spots")
SPOT.update({w: _s[w] for w in sys.argv[2:] if w in _s and _s[w]})
if "stretch" in sys.argv:  # the whole head taller or deeper, features and all, by the hairless portraits
    for w in [a for a in sys.argv[2:] if a != "stretch"]:
        d = table("stretch")[w]
        H = json.load(open(f"fit_{w}.json"))["handles"]
        e = (H["22"][2] + H["18"][2]) / 2 + 0.12
        fn = f"ward/posed_{w}_face_v.bin"
        X = np.fromfile(fn, "<f4").reshape(-1, 3).astype(float)
        q = X[(np.abs(X[:, 2] - e) < 2) & (np.abs(X[:, 0]) < 9.5)]
        y0, y1 = q[:, 1].min(), q[:, 1].max()
        c = q[np.abs(q[:, 0]) > np.percentile(np.abs(q[:, 0]), 97)][:, 1].mean()

        def mv(p):
            b = e - p[:, 2]
            k = 1 - st(9, 13, np.abs(p[:, 0]))
            u = np.interp(b, *zip(*d["up"]))
            f, r = (np.interp(b, [t[0] for t in d["deep"]], [t[i] for t in d["deep"]]) for i in (1, 2))
            return np.c_[
                b * 0,
                (
                    f * np.clip((p[:, 1] - c) / (y1 - c), 0, 1.05)
                    - r * np.clip((c - p[:, 1]) / (c - y0), 0, 1.05)
                )
                * k,
                u * k,
            ]

        s_ = 1.0
        o0 = np.floor([-14, X[:, 1].min() - 2, e - 20])
        sh = np.ceil((np.array([14, X[:, 1].max() + 3, e + 18]) - o0) / s_).astype(int) + 1
        G = np.stack(np.meshgrid(*[np.arange(n) for n in sh], indexing="ij"), -1).reshape(-1, 3) * s_ + o0
        j = f"{R}/heads/{w}.json"
        h = json.load(open(j))
        h.setdefault("push3", []).append(
            dict(f=fwd_(w), o=o0.tolist(), s=s_, grid=mv(G).reshape(*sh, 3).round(3).tolist())
        )
        save(h, j)
        u = mv(X)
        (X + u).astype("<f4").tofile(fn)
        print(
            w,
            "stretched, most",
            np.abs(u).max(0).round(2),
            "ears at",
            round(c, 1),
            "depth",
            round(y1 - y0, 1),
        )
    sys.exit()
if "spot" in sys.argv:
    for w in [a for a in sys.argv[2:] if a in SPOT]:
        H = json.load(open(f"fit_{w}.json"))["handles"]
        e = (H["22"][2] + H["18"][2]) / 2 + 0.12
        fn = f"ward/posed_{w}_face_v.bin"
        X = np.fromfile(fn, "<f4").reshape(-1, 3).astype(float)
        q = X[np.abs(X[:, 2] - e) < 2]
        ey = q[np.abs(q[:, 0]) > np.percentile(np.abs(q[:, 0]), 97)][:, 1].mean()

        def mv(p):
            D = np.zeros_like(p)
            for (x, b, y, *far), (rx, rz), (ox, oz, oy) in SPOT[w]:
                g = (
                    np.exp(-(((np.abs(p[:, 0]) - x) / rx) ** 2) - ((e - p[:, 2] - b) / rz) ** 2)
                    * st(y - 1.5, y, p[:, 1] - ey)
                    * (st(0, 0.5, np.abs(p[:, 0])) if x > 0.6 else 1)
                    * (1 - st(far[0], far[0] + 2.0, p[:, 1] - ey) if far else 1)
                )
                D += np.c_[np.sign(p[:, 0]) * ox * g, -oy * g, -oz * g]
            return D

        s_ = 0.5
        o0 = np.floor([-10, X[:, 1].min() - 2, e - 13])
        sh = np.ceil((np.array([10, X[:, 1].max() + 2, e + 2]) - o0) / s_).astype(int) + 1
        G = np.stack(np.meshgrid(*[np.arange(n) for n in sh], indexing="ij"), -1).reshape(-1, 3) * s_ + o0
        j = f"{R}/heads/{w}.json"
        h = json.load(open(j))
        h.setdefault("push3", []).append(
            dict(f=fwd_(w), o=o0.tolist(), s=s_, grid=mv(G).reshape(*sh, 3).round(3).tolist())
        )
        save(h, j)
        u = mv(X)
        (X + u).astype("<f4").tofile(fn)
        k = (np.abs(X[:, 2] - e + 4.15) < 0.4) & (X[:, 1] - ey > 7)
        print(w, "most", np.abs(u).max(0).round(2), "nose region x moved", np.abs(u[k]).max(0).round(2))
    sys.exit()
if (
    "smooth" in sys.argv
):  # ledges and creases left by moving skin about, evened out: places in the level profile of 1200 px, reach in cm, turns. Read from the mesh, so never the same twice; the list may stay
    from scipy.spatial import cKDTree
    import scipy.sparse as sp

    for w in [a for a in sys.argv[2:] if a not in ("smooth", "dry")]:
        fn = f"ward/posed_{w}_face_v.bin"
        X = np.fromfile(fn, "<f4").reshape(-1, 3).astype(float)
        T = np.fromfile(f"ward/posed_{w}_face_t.bin", "<i4").reshape(-1, 3)
        T = T[np.fromfile(f"ward/posed_{w}_face_m.bin", "<i4") == 8]
        pts, reach, turns = table("smooth")[w]
        c = level(w, 1200)(np.array(line(pts, 40)))
        V, iv = np.unique(X.round(3), axis=0, return_inverse=True)
        t = iv.ravel()[T]
        n = len(V)
        g = np.r_[t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]
        A = sp.coo_matrix((np.ones(len(g)), (g[:, 0], g[:, 1])), (n, n)).tocsr()
        A = ((A + A.T) > 0).astype(float)
        dg = np.asarray(A.sum(1)).ravel()
        on = dg > 0
        L = sp.diags(1 / np.maximum(dg, 1)) @ A
        if fitnative.LIB is not None:
            dc = fitnative.nearest_2d(c, V[:, 1:])
            k = (np.exp(-((dc / reach) ** 2)) * st(0.3, 1.5, np.abs(V[:, 0])))[:, None]
            k[k < 0.03] = 0
            W = V.copy()
            for _ in range(turns):
                W[on] += (0.6 * k * (L @ W - W))[on]
            D = W - V
            q = np.nonzero(on & ((k[:, 0] > 0) | (dc < reach * 3)))[0]
            s_ = 0.35
            o0 = np.r_[-10, V[q, 1:].min(0) - 0.5]
            hi = np.r_[10, V[q, 1:].max(0) + 0.5]
            sh = np.ceil((hi - o0) / s_).astype(int) + 1
            G = np.stack(np.meshgrid(*[np.arange(m) for m in sh], indexing="ij"), -1).reshape(-1, 3) * s_ + o0
            dd0 = fitnative.nearest_pt(V[q], G)[0]
            Gr = (
                fitnative.idw_points(V[q], D[q], G, k=8, sigma=0.35, eps=1e-9, mode=1)
                * (1 - st(0.8, 1.8, dd0))[:, None]
            ).reshape(*sh, 3)
            cx = (X - o0) / s_
            u = np.stack(
                [fitnative.map_coords_3d_mode(Gr[..., j], cx, mode="constant", cval=0.0) for j in range(3)], 1
            )
        else:
            k = (np.exp(-((cKDTree(c).query(V[:, 1:])[0] / reach) ** 2)) * st(0.3, 1.5, np.abs(V[:, 0])))[:, None]
            k[k < 0.03] = 0
            W = V.copy()
            for i in range(turns):
                W[on] += (0.6 * k * (L @ W - W))[on]
            D = W - V
            q = np.nonzero(on & ((k[:, 0] > 0) | (cKDTree(c).query(V[:, 1:])[0] < reach * 3)))[0]
            s_ = 0.35
            o0 = np.r_[-10, V[q, 1:].min(0) - 0.5]
            hi = np.r_[10, V[q, 1:].max(0) + 0.5]
            sh = np.ceil((hi - o0) / s_).astype(int) + 1
            G = np.stack(np.meshgrid(*[np.arange(m) for m in sh], indexing="ij"), -1).reshape(-1, 3) * s_ + o0
            dd, ii = cKDTree(V[q]).query(G, 8)
            wt = np.exp(-((dd / 0.35) ** 2)) + 1e-9
            Gr = (
                (D[q][ii] * wt[..., None]).sum(1) / wt.sum(1)[:, None] * (1 - st(0.8, 1.8, dd[:, 0]))[:, None]
            ).reshape(*sh, 3)
            from scipy.ndimage import map_coordinates

            u = np.stack([map_coordinates(Gr[..., j], ((X - o0) / s_).T, order=1, cval=0.0) for j in range(3)], 1)
        print(
            w, "evened, most", np.abs(u).max(0).round(2), "wanted", np.abs(D).max(0).round(2), "lattice", sh
        )
        if "dry" in sys.argv:
            (X + u).astype("<f4").tofile(f"tmp/try_{w}.bin")
            continue
        j = f"{R}/heads/{w}.json"
        h = json.load(open(j))
        h.setdefault("push3", []).append(dict(f=fwd_(w), o=o0.tolist(), s=s_, grid=Gr.round(3).tolist()))
        save(h, j)
        (X + u).astype("<f4").tofile(fn)
    sys.exit()
if (
    "jawline" in sys.argv
):  # the whole edge of the jaw, corner and all, carried on to the drawn line; an outline does not show it
    for w in [a for a in sys.argv[2:] if a not in ("jawline", "dry")]:
        a_, b_, s_ = (np.array(q, float) for q in table("jaw_points")[w])
        fn = f"ward/posed_{w}_face_v.bin"
        X = np.fromfile(fn, "<f4").reshape(-1, 3).astype(float)
        c = level(w, 1200)
        p, q, s = c(a_), c(b_), c(s_)
        f = RBFInterpolator(np.r_[p, s], np.r_[q - p, s * 0], kernel="thin_plate_spline", smoothing=0.02)
        lo, hi = np.r_[p, s].min(0), np.r_[p, s].max(0)

        def mv(P):
            v = P[:, 1:]
            g = (
                f(np.clip(v, lo, hi))
                * (
                    np.prod(1 - st(0, 1.5, np.maximum(np.maximum(lo - v, v - hi), 0)), 1)
                    * st(2.0, 4.5, np.abs(P[:, 0]))
                )[:, None]
            )
            return np.c_[g[:, :1] * 0, g]

        s_ = 0.5
        o0 = np.r_[-11, lo - 1.6]
        h_ = np.r_[11, hi + 1.6]
        sh = np.ceil((h_ - o0) / s_).astype(int) + 1
        G = np.stack(np.meshgrid(*[np.arange(n) for n in sh], indexing="ij"), -1).reshape(-1, 3) * s_ + o0
        u = mv(X)
        print(w, "jaw line, most", np.abs(u).max(0).round(2), "lattice", sh)
        if "dry" in sys.argv:
            (X + u).astype("<f4").tofile(f"tmp/try_{w}.bin")
            continue
        j = f"{R}/heads/{w}.json"
        h = json.load(open(j))
        h.setdefault("push3", []).append(
            dict(f=fwd_(w), o=o0.tolist(), s=s_, grid=mv(G).reshape(*sh, 3).round(3).tolist())
        )
        save(h, j)
        (X + u).astype("<f4").tofile(fn)
    sys.exit()
if (
    "ears" in sys.argv
):  # the whole ear, folds and all, by matching points (ours, drawn) in the level picture of 1000 px: a round nudge smaller than the ear stretches it
    from scipy.spatial import ConvexHull

    for w in [a for a in sys.argv[2:] if a != "ears" and a != "dry"]:
        a_, b_ = (np.array(q, float) for q in table("ear_points")[w])
        fn = f"ward/posed_{w}_face_v.bin"
        X = np.fromfile(fn, "<f4").reshape(-1, 3).astype(float)
        c = level(w, 1000)
        p, q = c(a_), c(b_)
        e_ = X[np.abs(X[:, 0]) > np.percentile(np.abs(X[(np.abs(X[:, 2] - p[:, 1].mean()) < 4)][:, 0]), 93)]
        e_ = e_[np.abs(e_[:, 2] - p[:, 1].mean()) < 4]
        print(
            w,
            "ear by the points",
            p.min(0).round(1),
            p.max(0).round(1),
            "by the mesh",
            e_[:, 1:].min(0).round(1),
            e_[:, 1:].max(0).round(1),
        )
        hl = ConvexHull(p)
        far = lambda v: np.maximum((v @ hl.equations[:, :2].T + hl.equations[:, 2]).max(1), 0)
        t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        ring = p.mean(0) + np.c_[np.cos(t), np.sin(t)] * 6.0
        f = RBFInterpolator(
            np.r_[p, ring], np.r_[q - p, ring * 0], kernel="thin_plate_spline", smoothing=0.02
        )

        def mv(P):
            g = f(P[:, 1:]) * ((1 - st(0.5, 2.2, far(P[:, 1:]))) * st(5.6, 6.7, np.abs(P[:, 0])))[:, None]
            return np.c_[g[:, :1] * 0, g]

        s_ = 0.4
        o0 = np.r_[-11, p.min(0) - 2.6]
        hi = np.r_[11, p.max(0) + 2.6]
        sh = np.ceil((hi - o0) / s_).astype(int) + 1
        G = np.stack(np.meshgrid(*[np.arange(n) for n in sh], indexing="ij"), -1).reshape(-1, 3) * s_ + o0
        u = mv(X)
        print("  most", np.abs(u).max(0).round(2), "lattice", sh)
        if "dry" in sys.argv:
            (X + u).astype("<f4").tofile(f"tmp/try_{w}.bin")
            continue
        j = f"{R}/heads/{w}.json"
        h = json.load(open(j))
        h.setdefault("push3", []).append(
            dict(f=fwd_(w), o=o0.tolist(), s=s_, grid=mv(G).reshape(*sh, 3).round(3).tolist())
        )
        save(h, j)
        (X + u).astype("<f4").tofile(fn)
    sys.exit()
if "eyes" in sys.argv:
    for w in [a for a in sys.argv[2:] if a in EYES]:
        H = json.load(open(f"fit_{w}.json"))["handles"]
        e = (H["22"][2] + H["18"][2]) / 2
        fn = f"ward/posed_{w}_face_v.bin"
        X = np.fromfile(fn, "<f4").reshape(-1, 3).astype(float)
        mv = lambda p: np.c_[
            p[:, 0] * 0,
            EYES[w][1]
            * (1 - st(1.75, 3.0, np.hypot(np.abs(p[:, 0]) - 3.15, p[:, 2] - e)))
            * st(2, 5, p[:, 1] - X[:, 1].min() - 4),
            EYES[w][0]
            * st(-4.4, -1.4, p[:, 2] - e)
            * (1 - st(3.2, 8.5, p[:, 2] - e))
            * (1 - st(5.2, 7.4, np.abs(p[:, 0]))),
        ]
        o0 = np.floor([-9, X[:, 1].min() - 2, e - 6])
        hi = np.array([9, X[:, 1].max() + 2, e + 10])
        sh = np.ceil(hi - o0).astype(int) + 1
        G = np.stack(np.meshgrid(*[np.arange(n) for n in sh], indexing="ij"), -1).reshape(-1, 3) + o0
        j = f"{R}/heads/{w}.json"
        h = json.load(open(j))
        h.setdefault("push3", []).append(
            dict(f=fwd_(w), o=o0.tolist(), grid=mv(G).reshape(*sh, 3).round(3).tolist())
        )
        save(h, j)
        (X + mv(X)).astype("<f4").tofile(fn)
        print(w, "eyes up, forward", EYES[w], "eye height", round(e, 2))
    sys.exit()
# edge of the jaw from its corner to the chin, front view: (cm below the eyes, how wide of what she has); neck: just under it. Then the fold between the two is evened out. edge: (y, how far below the eyes) of the jaw's lower edge on her mesh
JAWF = {w: table("adjustments")[w]["jaw"] for w in everybody() if "jaw" in table("adjustments")[w]}
if "jaw" in sys.argv:
    from scipy.spatial import cKDTree
    import scipy.sparse as sp

    for w in [a for a in sys.argv[2:] if a in JAWF]:
        d = JAWF[w]
        H = json.load(open(f"fit_{w}.json"))["handles"]
        e = (H["22"][2] + H["18"][2]) / 2
        fn = f"ward/posed_{w}_face_v.bin"
        X = np.fromfile(fn, "<f4").reshape(-1, 3).astype(float)
        T = np.fromfile(f"ward/posed_{w}_face_t.bin", "<i4").reshape(-1, 3)
        T = T[np.fromfile(f"ward/posed_{w}_face_m.bin", "<i4") == 8]
        skin = np.unique(T)
        u, iv = np.unique(X.round(3), axis=0, return_inverse=True)
        iv = iv.ravel()
        V = u.copy()
        t = iv[T]
        n = len(V)
        g = np.r_[t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]
        A = sp.coo_matrix((np.ones(len(g)), (g[:, 0], g[:, 1])), (n, n)).tocsr()
        A = ((A + A.T) > 0).astype(float)
        dg = np.asarray(A.sum(1)).ravel()
        on = dg > 0
        L = sp.diags(1 / np.maximum(dg, 1)) @ A
        top = X[:, 2].max()
        nose = X[skin][(X[skin, 2] > e - 5) & (X[skin, 2] < e - 1)][:, 1].max()
        b = V[:, 2] * -1 + e
        edge = e - np.interp(V[:, 1], *zip(*d["edge"]))
        up = st(-0.6, 0.3, V[:, 2] - edge)
        f = np.interp(b, *zip(*d["jaw"])) * up + np.interp(b, *zip(*d["neck"])) * (1 - up)
        W = V.copy()
        W[:, 0] *= 1 + (f - 1) * st(0, 3, np.abs(V[:, 0]))
        near = (
            np.exp(-(((W[:, 2] - edge) / 1.7) ** 2))
            * st(2.0, 4.0, V[:, 1])
            * (1 - st(12.2, 13.4, b))
            * st(5.5, 7.5, b)
            * st(0.8, 3.0, np.abs(V[:, 0]))
        )
        for i in range(d["even"]):
            W[on] += (near[:, None] * 0.6 * (L @ W - W))[on]

        for bx, bb, br, mx, my, mz in d[
            "bumps"
        ]:  # small moves of nose and mouth, both sides: where (cm from the middle, below the eyes), how far they reach, how much
            q = np.exp(-(((np.abs(V[:, 0]) - bx) / br) ** 2 + ((b - bb) / br) ** 2)) * st(6.0, 8.0, V[:, 1])
            W += np.c_[np.sign(V[:, 0]) * mx, V[:, 0] * 0 + my, V[:, 0] * 0 + mz] * q[:, None]
        D = W - V
        k = on & (b > -1) & (b < 17)
        o0 = np.floor([-11, V[k, 1].min() - 1, e - 17])
        s_ = 0.5
        sh = np.ceil((np.array([11, V[k, 1].max() + 1, e + 1]) - o0) / s_).astype(int) + 1
        G = np.stack(np.meshgrid(*[np.arange(n_) for n_ in sh], indexing="ij"), -1).reshape(-1, 3) * s_ + o0
        dd, ii = cKDTree(V[k]).query(G, 12)
        wt = np.exp(-((dd / 0.45) ** 2)) + 1e-9
        gr = (D[k][ii] * wt[..., None]).sum(1) / wt.sum(1)[:, None] * (1 - st(1.5, 3, dd[:, 0]))[:, None]
        q = (X - o0) / s_
        i = np.floor(q).astype(int)
        ok = ((i >= 0) & (i < sh - 1)).all(1)
        r = q - i
        mv = np.zeros_like(X)
        Gr = gr.reshape(*sh, 3)
        for c in range(8):
            c_ = np.array([c & 1, c >> 1 & 1, c >> 2])
            w_ = np.prod(np.where(c_, r, 1 - r), 1)
            j = (i + c_)[ok]
            mv[ok] += w_[ok, None] * Gr[j[:, 0], j[:, 1], j[:, 2]]
        print(w, "jaw moved, most", np.abs(mv).max(0).round(2), "lattice", sh)
        if "dry" in sys.argv:
            (X + mv).astype("<f4").tofile(f"tmp/try_{w}.bin")
            continue
        j = f"{R}/heads/{w}.json"
        h = json.load(open(j))
        h.setdefault("push3", []).append(dict(f=fwd_(w), o=o0.tolist(), s=s_, grid=Gr.round(3).tolist()))
        save(h, j)
        (X + mv).astype("<f4").tofile(fn)
    sys.exit()
for w in [a for a in sys.argv[2:] if a not in ("dry", "neck")]:
    med, lat, sg = field(w)
    NECK = PTS[w]["neck"]
    zc = json.load(open(f"fit_{w}.json"))["handles"]["64"][2]
    H = json.load(open(f"fit_{w}.json"))["handles"]
    FWD = json.load(open(R + "/posture.json"))[w]["fwd"]
    fn = f"ward/posed_{w}_face_v.bin"
    X = np.fromfile(fn, "<f4").reshape(-1, 3).astype(float)
    # where the photograph has her: her nose and crown on it
    from importlib import import_module

    o = mk(cv2.resize(cv2.imread(f"shots/nohair/port_{w}_side.png"), (1000, 1000)))
    ys = np.where(o.any(1))[0]
    top = ys[0]
    F = K * 300
    Y = X[:, 1]
    Q = 300 / (300 - np.where(np.abs(X[:, 0]) < 9, 0, 0))
    crown = X[:, 2].max()
    z0 = crown + top / K  # row 0
    nose = X[(X[:, 2] > zc - 1.5) & (X[:, 2] < zc + 3)][:, 1].max()
    r = o[430:520]
    nx = max(np.where(q)[0].max() for q in r) if sg > 0 else min(np.where(q)[0].min() for q in r)
    y0 = nose - sg * nx / K  # y = y0 + sg*x/K
    PX = lambda P: np.c_[(P[:, 1] - y0) * K * sg, (z0 - P[:, 2]) * K]
    if "neck" in sys.argv:  # what is still wrong at the neck, by the mesh itself
        A = np.load(f"tmp/lev_{w}.npz")["A"]
        im = cv2.imread(f"refs/bald/{w}_face.png")[:, B[w][2] : B[w][3]]
        a = mk(cv2.warpAffine(im, A, (1000, 1000), borderMode=cv2.BORDER_REPLICATE))
        b = outline(w, X, PX(X))
        edge = lambda m, y, back: (lambda q: q.min() if (sg > 0) == back else q.max())(np.where(m[y])[0])
        s_ = []
        t_ = []
        for y in range(480, 850, 20):
            v = edge(a, y, True) + sg * (6 if y > 760 else 0)
            u_ = edge(b, y, True)
            v = u_ + (v - u_) * (1 - st(800, 870, y))
            v = u_ - sg * min((u_ - v) * sg, 3) if table("nape_limit")[w] or y > 780 else v
            s_.append((u_, y))
            t_.append((v, y))
        for y in range(690, 800, 20):
            s_.append((edge(b, y, False), y))
            t_.append((edge(a, y, False), y))
        print(w, "back of the neck off by px", [int(q[0] - p[0]) for p, q in zip(s_, t_)])
        n = len(s_)
        fx = (
            [(edge(b, y, False) - sg * k, y) for y in (330, 400, 470, 550, 600, 640) for k in (12, 90, 180)]
            + [
                (500 + sg * a_, y)
                for a_, y in (
                    (0, 340),
                    (0, 430),
                    (0, 520),
                    (20, 560),
                    (60, 600),
                    (100, 630),
                    (-60, 250),
                    (60, 250),
                    (-160, 300),
                    (-190, 380),
                )
            ]
            + [(500 - sg * t, 940) for t in (260, 130, 0, -130)]
        )
        med = (np.array(s_ + fx, float), np.array(t_ + fx, float))
        p_, q_ = NIP[w]
        lat = (np.array(s_ + fx + p_, float), np.array(t_ + fx + q_, float))
        NECK = 0
    f = [RBFInterpolator(s, t - s, kernel="thin_plate_spline", smoothing=60.0) for s, t in (med, lat)]
    print(w, "left over px", [np.abs(g(s) - (t - s)).max().round(1) for g, (s, t) in zip(f, (med, lat))])
    chin = H["8"][2]
    jl = line(PTS[w]["JAW"], 30)

    def mv(P):
        p = PX(P)
        if "neck" in sys.argv:
            a0, a1 = (
                np.interp(
                    p[:, 1],
                    [q[1] for q in s_ if (q[0] - 500) * sg < 0],
                    [q[0] for q in s_ if (q[0] - 500) * sg < 0],
                ),
                np.interp(
                    p[:, 1],
                    [q[1] for q in s_ if (q[0] - 500) * sg > 0],
                    [q[0] for q in s_ if (q[0] - 500) * sg > 0],
                    left=500 + sg * 400,
                ),
            )
            p[:, 0] = (
                np.minimum(np.maximum(p[:, 0] * sg, a0 * sg), a1 * sg) * sg
            )  # as deep as the skin, wherever the neck stood before it was carried forward
        k = (st(300, 345, p[:, 1]) * (1 - st(880, 960, p[:, 1])))[:, None]
        q = st(3.2, 6.0, np.abs(P[:, 0]))[:, None]
        g = (f[0](p) * (1 - q) + f[1](p) * q) * k
        g = np.clip(g, -75, 75)
        e = np.interp(p[:, 0] * sg, jl[:, 0] * sg, jl[:, 1], left=-1, right=9999)
        e = np.where(e < 0, jl[0, 1] - 20, e)
        under = st(0, 45, p[:, 1] + g[:, 1] - e) * (1 - st(740, 860, p[:, 1]))  # the neck below the jaw
        return np.c_[-P[:, 0] * NECK * under, g[:, 0] * sg / K, -g[:, 1] / K]

    o0 = np.floor([-20, X[:, 1].min() - 2, z0 - 960 / K - 1])
    hi = np.array([20, X[:, 1].max() + 2, z0 - 300 / K + 1])
    sh = np.ceil(hi - o0).astype(int) + 1
    G = np.stack(np.meshgrid(*[np.arange(n) for n in sh], indexing="ij"), -1).reshape(-1, 3) + o0
    D = mv(G)
    print("  picture origin", round(y0, 2), round(z0, 2), "most", np.abs(D).max(0).round(2), "lattice", sh)
    u = mv(X)
    if "dry" in sys.argv:
        (X + u).astype("<f4").tofile(f"tmp/try_{w}.bin")
        continue
    j = f"{R}/heads/{w}.json"
    h = json.load(open(j))
    h.setdefault("push3", []).append(dict(f=fwd_(w), o=o0.tolist(), grid=D.reshape(*sh, 3).round(3).tolist()))
    save(h, j)
    (X + u).astype("<f4").tofile(fn)

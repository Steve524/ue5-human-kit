"""heads3.py <work> <who..> [dry]: her head shaped until features AND outlines lie where the drawings have them, seen from the front, at three quarters and from the side. Everything is worked out here on ward/posed_<who>_face_*.bin, without Unreal.
Features: the portrait sheet with hair, and the sheet without; outlines: the sheet without hair. The view of each drawing (turn, tilt, size) is found along with the shape. Writes "push3" (cm, a 1 cm lattice in posed places) into heads/<who>.json for final.mould() and the turned views into views_<who>.json, adds the same to the posed mesh. Runs again on top of itself."""

import sys, os, json, shutil, numpy as np, cv2
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates
from roster import table

R = os.path.dirname(os.path.abspath(__file__))
os.chdir(sys.argv[1])
sys.path[:0] = [".", ".", os.path.dirname(os.path.abspath(__file__))]
import lm, raster, fitnative

HAIRED = table("edges_hair")
BALD = table("edges_bald")
BROW = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300]
OVAL = [397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172]
FEAT = [
    33,
    246,
    161,
    160,
    159,
    158,
    157,
    173,
    133,
    155,
    154,
    153,
    145,
    144,
    163,
    7,
    263,
    466,
    388,
    387,
    386,
    385,
    384,
    398,
    362,
    382,
    381,
    380,
    374,
    373,
    390,
    249,
    1,
    2,
    4,
    5,
    6,
    98,
    327,
    129,
    358,
    49,
    279,
    48,
    278,
    168,
    197,
    195,
    61,
    185,
    40,
    39,
    37,
    0,
    267,
    269,
    270,
    409,
    291,
    375,
    321,
    405,
    314,
    17,
    84,
    181,
    91,
    146,
    13,
    14,
] + BROW
dry = sys.argv[-1] == "dry"
N = 700
nrm = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def cam(y, p, at, k, roll=0, sh=(0, 0)):  # k: pixels per cm at the head
    y, p = np.radians([y, p])
    d = np.array([np.sin(y) * np.cos(p), np.cos(y) * np.cos(p), np.sin(p)])
    e = at + 300 * d
    f = -d
    u = np.cross([0, 0, 1.0], f)
    u /= np.linalg.norm(u)
    v = np.cross(f, u)
    c, s = np.cos(np.radians(roll)), np.sin(np.radians(roll))
    u, v = u * c + v * s, v * c - u * s
    F = k * 300

    def go(X):
        g = X - e
        z = g @ f
        return np.stack([N / 2 + sh[0] + F * (g @ u) / z, N / 2 + sh[1] - F * (g @ v) / z], -1), z

    return go, u, v, f


def mask_of(im):
    a = np.abs(im.astype(int) - np.median(im[:40, :].reshape(-1, 3), 0)).sum(2) > 42
    if fitnative.LIB is not None:
        a = fitnative.morph_close(fitnative.morph_open(a.astype("u1"), 9, 9), 9, 9)
        n, L, S = fitnative.cc2d_with_stats(a)
    else:
        a = cv2.morphologyEx(a.astype("u1"), cv2.MORPH_OPEN, np.ones((9, 9)))
        a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((9, 9)))
        n, L, S, _ = cv2.connectedComponentsWithStats(a)
    a = (L == 1 + np.argmax(S[1:, 4])).astype("u1")
    f = a.copy()
    c, _ = cv2.findContours(a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(f, c, -1, 1, -1)
    return f


NARROW = table(
    "narrow"
)  # "narrow": the sheets with hair show slimmer cheeks than those without; this much less, between the two
if "narrow" in sys.argv:
    sm = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
    for w in [a for a in sys.argv[2:] if a in NARROW]:
        FWD = json.load(open(R + "/posture.json"))[w]["fwd"]
        J_ = json.load(open(f"fit_{w}.json"))["handles"]
        zc, chin = J_["64"][2], J_["8"][2]
        fn = f"ward/posed_{w}_face_v.bin"
        X = np.fromfile(fn, "<f4").reshape(-1, 3).astype(float)
        zeye = (J_["22"][2] + J_["18"][2]) / 2
        mv = lambda Y: np.c_[
            -NARROW[w]
            * Y[:, 0]
            * sm(3, 6, np.abs(Y[:, 0]))
            * sm(chin - 2, chin + 2.5, Y[:, 2])
            * (1 - sm(zeye + 1, zeye + 6, Y[:, 2]))
            * (0.35 + 0.65 * sm(FWD - 1, FWD + 3, Y[:, 1]))
            * sm(FWD - 6, FWD - 3, Y[:, 1]),
            Y[:, 1:] * 0,
        ]
        o0 = np.floor([-11, X[X[:, 2] > chin][:, 1].min() - 1, chin - 6])
        sh = np.ceil(np.array([11, X[:, 1].max() + 2, X[:, 2].max() + 2]) - o0).astype(int) + 1
        G = np.stack(np.meshgrid(*[np.arange(n) for n in sh], indexing="ij"), -1).reshape(-1, 3) + o0
        j = f"{R}/heads/{w}.json"
        h = json.load(open(j))
        h.setdefault("push3", []).append(dict(o=o0.tolist(), grid=mv(G).reshape(*sh, 3).round(3).tolist()))
        json.dump(h, open(j, "w"))
        u = mv(X)
        (X + u).astype("<f4").tofile(fn)
        print(w, "narrower by", np.abs(u).max().round(2), "cm a side")
    sys.exit()
for w in [a for a in sys.argv[2:] if a != "dry"]:
    V = json.load(open(f"views_{w}.json"))
    zc = json.load(open(f"fit_{w}.json"))["handles"]["64"][2]
    FWD = json.load(open(R + "/posture.json"))[w]["fwd"]
    at0 = np.array([0, 1 + FWD, zc - 1.5])
    way = np.sign(V["side"][0])
    X = np.fromfile(f"ward/posed_{w}_face_v.bin", "<f4").reshape(-1, 3).astype(float)
    Ta = np.fromfile(f"ward/posed_{w}_face_t.bin", "<i4").reshape(-1, 3)
    T = Ta[np.fromfile(f"ward/posed_{w}_face_m.bin", "<i4") == 8]
    used = np.unique(T)
    X0 = X.copy()
    # landmarks on the mesh: found on her bald picture, as it was photographed
    V0 = json.load(open(f"backup/views/views_{w}.json")) if False else V
    Xp = (
        np.fromfile(f"backup/posed_{w}_face_v_l3.bin", "<f4").reshape(-1, 3).astype(float)
        if os.path.exists(f"backup/posed_{w}_face_v_l3.bin")
        else X
    )
    LXv = {}  # each view its own: near the outline a feature found from the front lies elsewhere from the side
    for v in ("front", "three"):
        LX = np.zeros((468, 4), int)
        r = cv2.imread(f"shots/port_{w}_{v}.png")
        n = r.shape[0]
        y, p = V[v]
        p = 4 if 4 < p < 9 else p
        go = cam(y, p, np.array([0, 1 + FWD, zc - 1]), n / (2 * 300 * np.tan(np.radians(3.75))))[0]
        q, z = go(Xp[used])
        q = q - N / 2 + n / 2
        Q = lm.find(r)[0][:468, :2]
        for k in range(468):
            j = np.argsort(((q - Q[k]) ** 2).sum(1))[:14]
            j = j[z[j] < z[j].min() + 1.5][:4]
            j = np.resize(j, 4)
            LX[k] = used[j]
        LXv[v] = LX
    P = lambda X, v="front": X[LXv[v if v in LXv else "front"]].mean(1)
    D = []  # the drawings
    for kind, f, cut, ws in (
        ("port", f"refs/{w}_face.png", HAIRED[w], (1.0, 1.0)),
        ("bald", f"refs/bald/{w}_face.png", BALD[w], (0.6, 0.6)),
    ):
        im = cv2.imread(f)
        for i, v in enumerate(("front", "three")):
            c = im[:, cut[i] : cut[i + 1]]
            D.append(
                dict(
                    k=kind,
                    v=v,
                    L=lm.find(c)[0][:468, :2],
                    m=mask_of(c) if kind == "bald" else None,
                    w=ws[i],
                    cam=[*V[v], 0],
                )
            )
        if kind == "bald":
            c = im[:, cut[2] : cut[3]]
            D.append(dict(k=kind, v="side", L=None, m=mask_of(c), w=1.0, cam=[*V["side"], 0]))
    zeye = P(X)[[33, 263], 2].mean()
    chin = P(X)[152, 2]

    def outline(d):  # drawn points and outward directions
        c = max(cv2.findContours(d["m"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(
            float
        )
        s = np.stack(
            [np.convolve(np.r_[c[-6:, i], c[:, i], c[:6, i]], np.ones(13) / 13, "valid") for i in (0, 1)], 1
        )
        t = np.roll(s, -4, 0) - np.roll(s, 4, 0)
        n = nrm(np.stack([t[:, 1], -t[:, 0]], 1))
        h, wd = d["m"].shape
        g = (c[:, 0] > 4) & (c[:, 0] < wd - 5) & (c[:, 1] > 3) & (c[:, 1] < h - 5)
        s, n = s[g], n[g]
        j = np.rint(s + n * 6).astype(int).clip(0, [wd - 1, h - 1])
        return s, (n if d["m"][j[:, 1], j[:, 0]].mean() < 0.5 else -n)

    for d in D:
        if d["m"] is not None:
            d["o"] = outline(d)

    def mesh_outline(go, X):
        q, z = go(X)
        o, s = raster.draw(np.c_[q[:, 0], N - q[:, 1]], T, (N, N), z[:, None].astype("f4"), depth=-z)
        s = np.ascontiguousarray(s[::-1]).astype("u1")
        c = max(cv2.findContours(s, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float)
        c = c[(c[:, 0] > 2) & (c[:, 0] < N - 3) & (c[:, 1] > 2) & (c[:, 1] < N - 3)]
        s_ = np.stack(
            [np.convolve(np.r_[c[-4:, i], c[:, i], c[:4, i]], np.ones(9) / 9, "valid") for i in (0, 1)], 1
        )
        t = np.roll(s_, -4, 0) - np.roll(s_, 4, 0)
        n = nrm(np.stack([t[:, 1], -t[:, 0]], 1))
        j = np.rint(s_ + n * 6).astype(int).clip(0, N - 1)
        n = n if s[j[:, 1], j[:, 0]].mean() < 0.5 else -n
        s_, n = s_[::4], n[::4]
        dd, ii = cKDTree(q[used]).query(s_, k=1)
        return s_, n, used[ii]

    # where the shape may move: a field that is the same on both sides
    S = X[used]
    S = S[(S[:, 2] > chin - 3) & (S[:, 2] < zeye + 7) & (S[:, 1] > FWD - 1)]
    rng = np.random.default_rng(1)
    C = []
    for c in S[rng.permutation(len(S))]:
        c = np.array([abs(c[0]), c[1], c[2]])
        if not C or np.min(((np.array(C) - c) ** 2).sum(1)) > 1.5**2:
            C.append(c)
    C = np.array(C)
    SG = 2.9
    mir = C * [-1, 1, 1]

    def basis(Y):
        a = np.exp(-((Y[:, None] - C) ** 2).sum(2) / 2 / SG**2)
        b = np.exp(-((Y[:, None] - mir) ** 2).sum(2) / 2 / SG**2)
        return a + b, a - b  # y,z ; x

    W = np.zeros((len(C), 3))
    ear = lambda Y: (
        (np.abs(Y[:, 0]) > 6.9) & (Y[:, 1] < FWD + 3.5) & (Y[:, 2] > zeye - 6) & (Y[:, 2] < zeye + 2.5)
    )
    k0 = N / 38.0
    rep = []
    for it in range(7):
        bs, ba = basis(X0)
        sm = lambda t: (lambda t: t * t * (3 - 2 * t))(np.clip(t, 0, 1))
        fade = lambda Y: (
            sm((Y[:, 2] - (chin - 5)) / 4) * sm((zeye + 9 - Y[:, 2]) / 5) * sm((Y[:, 1] - FWD + 2.5) / 4)
        )
        X = X0 + np.c_[ba @ W[:, 0], bs @ W[:, 1], bs @ W[:, 2]] * fade(X0)[:, None]
        PX = P(X)
        A = []
        B = []
        rows = []
        for d in D:
            side = d["v"] == "side"
            y, p, ro = d["cam"]
            PX = P(X, d["v"])
            F_ = FEAT + OVAL if d["k"] == "bald" else FEAT
            F_ = [i for i in F_ if not (d["k"] == "bald" and i in BROW)]
            for _ in range(6):  # the drawing's size, place and view
                go, u, v, f = cam(y, p, at0, k0, ro)
                src = []
                dst = []
                wt = []
                Js = []
                e_ = 0.4
                gs = [
                    cam(y + e_, p, at0, k0, ro)[0],
                    cam(y, p + e_, at0, k0, ro)[0],
                    cam(y, p, at0, k0, ro + e_)[0],
                ]
                if d["L"] is not None:
                    q = go(PX[F_])[0]
                    src.append(d["L"][F_])
                    dst.append(q)
                    wt.append(np.ones(len(F_)))
                    Js.append(np.stack([(g(PX[F_])[0] - q) / e_ for g in gs], -1))
                    dirn = [None]
                if "s" not in d:
                    if d["L"] is not None:
                        a = d["L"][F_]
                        b = dst[0]
                        s = np.sqrt(((b - b.mean(0)) ** 2).sum() / ((a - a.mean(0)) ** 2).sum())
                        d["s"] = s
                        d["t"] = b.mean(0) - a.mean(0) * s
                    else:
                        mo = mesh_outline(go, X)[0]
                        o = d["o"][0]
                        top = lambda c: c[:, 1].min()
                        hw = -way  # by crown and nose tip
                        cr = lambda c, s: (top(c) * s, (c[:, 0] * hw))
                        s = None
                        yy = go(X[[X[used][:, 2].argmax()]])[0]
                        tip = go(PX[[4]])[0][0]
                        ct = mo[:, 1].min()
                        oy = o[:, 1].min()
                        face = (o[:, 1] - oy > 0.25 * np.ptp(o[:, 1])) & (
                            o[:, 1] - oy < 0.75 * np.ptp(o[:, 1])
                        )
                        it_ = o[face][np.argmax(o[face][:, 0] * hw)]
                        s = (tip[1] - ct) / (it_[1] - oy)
                        d["s"] = s
                        d["t"] = tip - it_ * s
                M_ = []
                b_ = []
                W_ = []
                if d["L"] is not None:
                    a = d["L"][F_]
                    r = a * d["s"] + d["t"] - dst[0]
                    J = Js[0]  # move: s, tx, ty, yaw, pitch, roll
                    for c in (0, 1):
                        M_.append(
                            np.c_[a[:, c] * 1.0, np.full(len(a), c == 0), np.full(len(a), c == 1), -J[:, c]]
                        )
                        b_.append(-r[:, c])
                        W_.append(1 / np.sqrt(1 + (np.linalg.norm(r, axis=1) / k0 / 0.15) ** 2))
                if d["m"] is not None:  # outlines, closest point along the outward direction
                    s_, n_, vi = mesh_outline(go, X)
                    o, on = d["o"]
                    o = o * d["s"] + d["t"]
                    Y = X[vi]
                    ok = (
                        (Y[:, 2] > chin - (1 if side else -1.0))
                        & (Y[:, 2] < zeye + (6 if side else 4))
                        & ~ear(Y)
                        & (Y[:, 1] > FWD + (5 if side else -9))
                    )
                    if not side:
                        ok &= ~((np.abs(Y[:, 2] - zeye - 0.6) < 1.7) & (Y[:, 1] > FWD + 4))
                        ok &= ~(
                            (d["v"] == "front")
                            & (Y[:, 2] > zeye - 6.0)
                            & (Y[:, 2] < zeye + 2.5)
                            & (np.abs(Y[:, 0]) > 5.0)
                        )  # from the front the drawn outline beside the ears is the ears: her cheeks were filled out to it      # her lashes stick out there
                    else:
                        ok &= ~(np.abs(Y[:, 2] - zeye) < 1.2)
                        ok &= ~((Y[:, 2] < chin + 4) & (Y[:, 1] < FWD - 2))
                    dd, ii = cKDTree(o).query(s_)
                    gap = ((o[ii] - s_) * n_).sum(1)
                    ok &= ((on[ii] * n_).sum(1) > 0.6) & (np.abs(gap) < 2.2 * k0) & (dd < 2.6 * k0)
                    s_, n_, vi, gap, ii = s_[ok], n_[ok], vi[ok], gap[ok], ii[ok]
                    q = go(X[vi])[0]
                    J = np.stack([(g(X[vi])[0] - q) / e_ for g in gs], -1)
                    a = d["o"][0][ii]
                    co = 0.5 * np.sqrt(60 / max(len(s_), 1))
                    M_.append(np.c_[(a * n_).sum(1), n_[:, 0], n_[:, 1], -np.einsum("nc,ncj->nj", n_, J)])
                    b_.append(-gap)
                    W_.append(co / np.sqrt(1 + (gap / k0 / 0.4) ** 2))
                M_ = np.vstack(M_)
                b_ = np.r_[*b_]
                W_ = np.r_[*W_] if len(W_) < 3 else np.concatenate(W_)
                reg = np.diag(
                    [
                        1e-3,
                        1e-4,
                        1e-4,
                        (0.06 if d["k"] == "bald" else 0.35) * k0,
                        (0.12 if d["k"] == "bald" else 0.35) * k0,
                        0.6 * k0,
                    ]
                )
                pr = np.r_[0, 0, 0, 0.35 * k0 * (-0) * 1, 0, 0]
                back = np.array([0, 0, 0, -(y - V[d["v"]][0]), -(p - V[d["v"]][1]), -ro])
                g = (
                    fitnative.lstsq(np.r_[M_ * W_[:, None], reg], np.r_[b_ * W_, reg @ back])
                    if fitnative.LIB is not None
                    else np.linalg.lstsq(np.r_[M_ * W_[:, None], reg], np.r_[b_ * W_, reg @ back], rcond=None)[0]
                )
                d["s"] += g[0]
                d["t"] = d["t"] + g[1:3]
                y += g[3] * (0 if side else 1)
                p += g[4]
                ro += g[5]
            d["cam"] = [y, p, ro]
            go, u, v, f = cam(y, p, at0, k0, ro)
            line = dict(
                view=d["k"] + " " + d["v"], turn=round(y - V[d["v"]][0], 1), tilt=round(p - V[d["v"]][1], 1)
            )
            if d["L"] is not None:
                r = (d["L"][F_] * d["s"] + d["t"] - go(PX[F_])[0]) / k0
                line["features"] = round(np.linalg.norm(r, axis=1).mean(), 3)
                bs_, ba_ = basis(PX[F_])
                w_ = d["w"] * np.array([0.4 if i in OVAL else 1.0 for i in F_]) * 0.5
                for e, c in ((u, 0), (-v, 1)):
                    A.append(np.c_[ba_ * e[0], bs_ * e[1], bs_ * e[2]] * w_[:, None])
                    B.append(r[:, c] * w_)
            if d["m"] is not None:
                s_, n_, vi = mesh_outline(go, X)
                o, on = d["o"]
                o = o * d["s"] + d["t"]
                Y = X[vi]
                ok = (
                    (Y[:, 2] > chin - (1 if side else -1.0))
                    & (Y[:, 2] < zeye + (6 if side else 4))
                    & ~ear(Y)
                    & (Y[:, 1] > FWD + (5 if side else 0))
                )
                if not side:
                    ok &= ~((np.abs(Y[:, 2] - zeye - 0.6) < 1.7) & (Y[:, 1] > FWD + 4))
                    ok &= ~(
                        (d["v"] == "front")
                        & (Y[:, 2] > zeye - 6.0)
                        & (Y[:, 2] < zeye + 2.5)
                        & (np.abs(Y[:, 0]) > 5.0)
                    )
                else:
                    ok &= ~(np.abs(Y[:, 2] - zeye) < 1.2)
                    ok &= ~((Y[:, 2] < chin + 4) & (Y[:, 1] < FWD - 2))
                dd, ii = cKDTree(o).query(s_)
                gap = ((o[ii] - s_) * n_).sum(1)
                ok &= ((on[ii] * n_).sum(1) > 0.6) & (np.abs(gap) < 2.2 * k0) & (dd < 2.6 * k0)
                n_, vi, gap = n_[ok], vi[ok], gap[ok] / k0
                line["outline"] = round(np.abs(gap).mean(), 3)
                line["worst"] = round(np.abs(gap).max(), 2)
                e = n_[:, :1] * u - n_[:, 1:] * v
                bs_, ba_ = basis(X[vi])
                co = 0.75 * np.sqrt(60 / max(len(gap), 1))
                A.append(np.c_[ba_ * e[:, :1], bs_ * e[:, 1:2], bs_ * e[:, 2:]] * co)
                B.append(gap * co)
            rows.append(line)
        rep.append(rows)
        if it == 6:
            break
        A = np.vstack(A)
        B = np.concatenate(B)
        n = len(C)
        K = np.exp(-((C[:, None] - C) ** 2).sum(2) / 2 / SG**2)
        I = np.eye(3 * n) * 0.8
        g = (
            fitnative.lstsq(np.r_[A, I], np.r_[B, -0.8 * W.T.ravel()])
            if fitnative.LIB is not None
            else np.linalg.lstsq(np.r_[A, I], np.r_[B, -0.8 * W.T.ravel()], rcond=None)[0]
        )
        W = W + 0.8 * g.reshape(3, n).T
    print(w)
    [print("  ", a, "  ->  ", {k: v for k, v in b.items() if k != "view"}) for a, b in zip(rep[0], rep[-1])]
    U = X - X0
    print(
        "   moved: mean %.2f, most %.2f cm"
        % (np.linalg.norm(U[used], axis=1).mean(), np.linalg.norm(U[used], axis=1).max())
    )
    np.save(f"tmp/h3_{w}.npy", X)
    json.dump(
        [dict(k=d["k"], v=d["v"], cam=d["cam"], s=float(d["s"]), t=list(map(float, d["t"]))) for d in D],
        open(f"tmp/h3_{w}.json", "w"),
    )
    ov = []
    for d in D:  # what it looks like: her outline grey, the drawing's red, features as dots
        go = cam(*d["cam"][:2], at0, k0, d["cam"][2])[0]
        q, z = go(X)
        t = X[T]
        fn = nrm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))
        vn = np.zeros_like(X)
        [np.add.at(vn, T[:, c], fn) for c in range(3)]
        vn = nrm(vn)
        l = np.abs(vn @ nrm(np.array([0.3, 0.8, 0.5]) * [np.sign(d["cam"][0]) or 1, 1, 1]))
        o, s_ = raster.draw(np.c_[q[:, 0], N - q[:, 1]], T, (N, N), l[:, None].astype("f4"), depth=-z)
        I_ = cv2.cvtColor((np.where(s_, 60 + 170 * o[..., 0], 245)[::-1]).astype("u1"), cv2.COLOR_GRAY2BGR)
        if d["m"] is not None:
            [
                cv2.circle(I_, tuple(np.rint(c * d["s"] + d["t"]).astype(int).tolist()), 1, (0, 0, 230), -1)
                for c in d["o"][0]
            ]
        if d["L"] is not None:
            [
                (
                    cv2.circle(
                        I_,
                        tuple(np.rint(d["L"][i] * d["s"] + d["t"]).astype(int).tolist()),
                        2,
                        (0, 0, 230),
                        -1,
                    ),
                    cv2.circle(
                        I_, tuple(np.rint(go(P(X, d["v"]))[0][i]).astype(int).tolist()), 2, (200, 90, 0), -1
                    ),
                )
                for i in FEAT + OVAL
            ]
        ov.append(I_)
    cv2.imwrite(f"tmp/h3_{w}.jpg", np.hstack(ov))
    if dry:
        continue
    j = f"{R}/heads/{w}.json"
    h = json.load(open(j))
    shutil.copy(
        j,
        f"backup/heads_{w}_h3_{len([x for x in os.listdir('backup') if x.startswith(f'heads_{w}_h3_')])}.json",
    )
    o0 = np.floor([-11, X0[used][:, 1].min() - 1, chin - 6])
    sh = np.ceil(np.array([11, X0[used][:, 1].max() + 2, X0[used][:, 2].max() + 2]) - o0).astype(int) + 1
    G = np.stack(np.meshgrid(*[np.arange(n) for n in sh], indexing="ij"), -1).reshape(-1, 3) + o0
    bs, ba = basis(G)
    q = (np.c_[ba @ W[:, 0], bs @ W[:, 1], bs @ W[:, 2]] * fade(G)[:, None]).reshape(*sh, 3)
    h.setdefault("push3", []).append(dict(o=o0.tolist(), grid=q.round(3).tolist()))
    json.dump(h, open(j, "w"))
    X.astype("<f4").tofile(f"ward/posed_{w}_face_v.bin")
    for d in D:
        if d["k"] == "port":
            V[d["v"]] = [round(c, 2) for c in d["cam"][:2]]
    shutil.copy(f"views_{w}.json", f"backup/views_{w}_h3.json")
    json.dump(V, open(f"views_{w}.json", "w"))

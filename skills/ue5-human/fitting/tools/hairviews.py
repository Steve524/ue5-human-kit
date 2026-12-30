"""hairviews.py: her drawings laid over the bald Unreal pictures, view by view (read by groom.py and drawnhair.py with sys.argv <work> <who> <face|body>). VIEWS: drawing, hair mask, distance to the hair in cm, stroke direction and camera, all in the picture's own places. BV, BT: body, face and top as one mesh in cm."""

import sys, os, json, numpy as np, cv2
from scipy.ndimage import gaussian_filter, map_coordinates, distance_transform_edt
from scipy.spatial import cKDTree
from scipy.interpolate import RBFInterpolator
from skimage import measure
from roster import table

H, W, SH = sys.argv[1:4]
os.chdir(H)
sys.path[:0] = [".", ".", os.path.dirname(os.path.abspath(__file__))]
import raster, limbs, fitnative

_GF_FALLBACK = gaussian_filter
_MC_FALLBACK = map_coordinates
_EDT_FALLBACK = distance_transform_edt


def gaussian_filter(arr, sigma, mode="reflect", **kw):
    if fitnative.LIB is not None and not kw and mode in ("reflect", "nearest"):
        a = np.asarray(arr)
        if a.ndim == 2 and (np.isscalar(sigma) or (isinstance(sigma, (tuple, list)) and len(sigma) == 2)):
            return fitnative.gauss2d_aniso(a.astype(np.float32), sigma, mode=mode).astype(a.dtype if a.dtype.kind == "f" else np.float32)
        if a.ndim == 3 and (np.isscalar(sigma) or (isinstance(sigma, (tuple, list)) and len(sigma) == 3)):
            if isinstance(sigma, (tuple, list)) and sigma[2] == 0:
                return fitnative.gauss2d_aniso(a.astype(np.float32), (sigma[0], sigma[1]), mode=mode).astype(a.dtype if a.dtype.kind == "f" else np.float32)
            return fitnative.gauss3d(a.astype(np.float32), sigma, mode=mode).astype(a.dtype if a.dtype.kind == "f" else np.float32)
    return _GF_FALLBACK(arr, sigma, mode=mode, **kw)


def map_coordinates(img, coords, order=1, mode="constant", cval=0.0, **kw):
    if fitnative.LIB is not None and not kw and order in (0, 1) and mode in ("nearest", "constant"):
        a = np.asarray(img)
        if a.ndim == 3 and len(coords) == 3 and order == 1:
            cxyz = np.stack([np.asarray(coords[i], dtype=np.float64).ravel() for i in range(3)], -1)
            return fitnative.map_coords_3d_mode(a, cxyz, mode=mode, cval=float(cval)).reshape(np.asarray(coords[0]).shape)
    return _MC_FALLBACK(img, coords, order=order, mode=mode, cval=cval, **kw)


def distance_transform_edt(mask, return_indices=False, **kw):
    if fitnative.LIB is not None and not kw and not return_indices:
        return fitnative.edt_2d(np.asarray(mask, dtype=np.uint8))
    return _EDT_FALLBACK(mask, return_indices=return_indices, **kw)


rng = np.random.default_rng(4)
way = 1 if table("faces_left")[W] else -1
K = 40
G = lambda x, k, s: fitnative.gauss2d_aniso(x, s) if fitnative.LIB is not None else cv2.GaussianBlur(x, k, s)
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
st = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
FWD = json.load(open("./posture.json"))[W]["fwd"]
J = json.load(open(f"fit_{W}.json"))["handles"]
zc = J["64"][2]
chin = J["8"][2]
eye = (J["22"][2] + J["18"][2]) / 2
BACK = table("hair_back")[W]
TIED = ("body" if SH == "body" else "face") in table("hair_tied")[W]
OVER = table("hair_over_face")[W]
SHEET_ = int(SH[1:]) if SH[0] == "s" else 0  # s01: the figures of outfit 01
P = [
    (
        np.fromfile(f"shape/{W}_{n}_v.bin", "<f4").reshape(-1, 3),
        np.fromfile(f"shape/{W}_{n}_t.bin", "<i4").reshape(-1, 3),
    )
    for n in ("body", "face")
]
if SH == "face":  # as she stands now, in the top of outfit 01 and that of the portrait
    import glob

    P = [
        tuple(
            np.fromfile(f"ward/posed_{W}_{n}_{k}.bin", t).reshape(-1, 3)
            for k, t in (("v", "<f4"), ("t", "<i4"))
        )
        for n in ("body", "face")
    ]
    Q_ = [
        (z["p"].astype("f4"), z["t"].astype("i4"))
        for z in (np.load(f) for f in glob.glob(f"ward/{W}_01_top.npz") + glob.glob(f"ward/{W}_90_tee.npz"))
    ]
    c_ = np.cumsum([0] + [len(p) for p, _ in Q_])
    if Q_:
        P.append((np.concatenate([p for p, _ in Q_]), np.concatenate([t + a for (_, t), a in zip(Q_, c_)])))
if SHEET_:
    import glob

    P = [
        (
            np.fromfile(f"ward/posed_{W}_{n}_v.bin", "<f4").reshape(-1, 3),
            np.fromfile(f"ward/posed_{W}_{n}_t.bin", "<i4").reshape(-1, 3),
        )
        for n in ("body", "face")
    ]
    Q_ = [
        (z["p"].astype("f4"), z["t"].astype("i4"))
        for z in (np.load(f) for f in glob.glob(f"ward/{W}_{SHEET_:02d}_*.npz"))
    ]
    c_ = np.cumsum([0] + [len(p) for p, _ in Q_])
    if Q_:
        P.append((np.concatenate([p for p, _ in Q_]), np.concatenate([t + a for (_, t), a in zip(Q_, c_)])))
o = np.cumsum([0] + [len(v) for v, _ in P])
BV = np.concatenate([v for v, _ in P])
BT = np.concatenate([t + a for (_, t), a in zip(P, o)])


def camera(yaw, at, dist, fov, size, pitch=0):
    a, p = np.radians(yaw), np.radians(pitch)
    w, h = size
    e = np.array(
        [at[0] + dist * np.sin(a) * np.cos(p), at[1] + dist * np.cos(a) * np.cos(p), at[2] + dist * np.sin(p)]
    )
    f = np.array(at) - e
    f /= np.linalg.norm(f)
    r = np.cross([0, 0, 1.0], f)
    r /= np.linalg.norm(r)
    u = np.cross(f, r)
    foc = w / 2 / np.tan(np.radians(fov / 2))

    def go(q):
        d = q - e
        z = d @ f
        return np.stack([w / 2 + foc * (d @ r) / z, h / 2 - foc * (d @ u) / z], -1), z

    return go, e, r, u, foc / dist


def depth(cam, V, T, size):
    p, z = cam[0](V)
    w, h = size
    o, s = raster.draw(np.c_[p[:, 0], h - p[:, 1]], T, (w, h), z[:, None].astype("f4"), depth=-z)
    return np.where(s, o[..., 0], 1e6)[::-1]


IM = cv2.imread(f"refs/{W}_{SH}.png") if not SHEET_ else cv2.imread(f"ward/{W}_{SHEET_:02d}_front.png")
HM = np.load(f"hd/{W}_{SH}_hair.npy") if not SHEET_ else np.zeros(IM.shape[:2], "u1")


def paper(im):
    bg = np.median(im[:12].reshape(-1, 3), 0)
    if fitnative.LIB is not None:
        L = fitnative.bgr_to_lab(im)
        b = fitnative.bgr_to_lab(np.uint8([[bg]]))[0, 0]
    else:
        L = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype("f4")
        b = cv2.cvtColor(np.uint8([[bg]]), cv2.COLOR_BGR2LAB)[0, 0].astype("f4")
    d = np.abs(G(L, (0, 0), 0.8) - b)
    return d[..., 0] * 0.7 + d[..., 1] * 1.6 + d[..., 2] * 1.6


PM = (paper(IM) > 22).astype("u1")
if fitnative.LIB is not None:
    nc, cc, cs = fitnative.cc2d_with_stats(HM)
else:
    nc, cc, cs, _ = cv2.connectedComponentsWithStats(HM)
HM = np.isin(cc, [i for i in range(1, nc) if cs[i, 4] > (2500 if SH == "face" else 60)]).astype("u1")
VIEWS = []
SC = []
PAD = 160 if SH == "face" else 0  # rows above the portrait: her hair is taller than the picture
if SHEET_:
    import lm

    WAY = -way
    k = None
    for v, yaw in (("front", 0), ("back", 180), ("side", 90 * way)):
        im = cv2.imread(f"ward/{W}_{SHEET_:02d}_{v}.png")
        c = cv2.imread(f"ward/{W}_{SHEET_:02d}_{v}_c.png", 0)
        sk = np.isin(c, (2, 4))
        ya = np.nonzero(sk.sum(1) > 4)[0][-1]
        if k is None:
            y0 = np.nonzero(np.isin(c, (1, 2, 4)).sum(1) > 10)[0][0]
            g = lm.find(im[y0 : y0 + 420, :])
            FL = g[0][:, :2] + [0, y0]
            k = (ya - FL[152, 1]) / (
                json.load(open(f"{W}_tall.json")) + 1.0 + json.load(open("./posture.json"))[W].get("lift", 0)
            )
            size = (900, int(180 * k) // 2 * 2)
            print("px/cm", round(k, 2))
        cam = camera(yaw, (0, 0, 84), 900, np.degrees(2 * np.arctan(450 / (900 * k))), size)
        bz = depth(cam, BV, BT, size)
        m = bz < 9e3
        yb = np.nonzero(m.sum(1) > 4)[0][-1]
        dy = yb - ya
        if v == "front":
            lift = int(
                round(
                    float(
                        cam[0](np.array([[0, 9.0, eye]]))[0][0, 1] - (FL[[33, 133, 263, 362], 1].mean() + dy)
                    )
                )
            )
            print("eyes", round(lift / k, 2), "cm")
        dy += lift  # head over head
        if v == "side":  # face over face: from brow to chin
            r = []
            for z in np.arange(chin + 1, eye - 1, 0.4):
                y = int(cam[0](np.array([[0, 8.0, z]]))[0][0, 1])
                a = np.nonzero(m[y])[0]
                b = np.nonzero(c[y - dy] == 2)[0]
                r.append((a[-1] - b[-1]) if WAY > 0 else (a[0] - b[0])) if len(a) and len(b) else None
            dx = np.median(r)
            print("profile spread", np.std(r).round(1))
        elif v == "front":
            dx = 450 - (FL[234, 0] + FL[454, 0]) / 2
        else:
            dx = 450 - np.median([np.mean(np.nonzero(sk[int(ya - z * k)])[0]) for z in range(112, 136, 3)])
        A = np.float32([[1, 0, dx], [0, 1, dy]])
        wa = lambda q, fl=cv2.INTER_LINEAR, b=cv2.BORDER_REPLICATE: cv2.warpAffine(
            q, A, size, flags=fl, borderMode=b
        )
        hp = (c == 1).astype("u1") * 255
        sh_ = cv2.imread(f"shots/baldb_{W}_{v}.png")
        a = sh_.shape[0] / 1300 * 7.51
        sh_ = cv2.warpAffine(
            sh_,
            np.float32(
                [
                    [k / a, 0, 450 - sh_.shape[1] / 2 * k / a],
                    [0, k / a, size[1] / 2 - sh_.shape[0] / 2 * k / a],
                ]
            ),
            size,
            borderMode=cv2.BORDER_REPLICATE,
        )
        VIEWS.append(
            dict(
                name=v,
                cam=cam,
                D=wa(im),
                hair=wa(hp, b=cv2.BORDER_CONSTANT),
                ink=wa(np.isin(c, (1, 2, 4)).astype("u1") * 255, b=cv2.BORDER_CONSTANT),
                size=size,
                shot=sh_,
                bottom=np.zeros(size[::-1], bool),
            )
        )
elif SH == "face":
    import lm

    E_ = table("edges_hair")[W]
    RL = np.load(f"refs/{W}_lm.npz")
    vj = json.load(open(f"views_{W}.json"))
    size = (1200, 1200)
    BROW = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300]
    OV = [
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
    EY = [
        [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
        [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249],
    ]
    for i, v in enumerate(("front", "three", "side")):
        y, p = vj[v]
        im = cv2.resize(cv2.imread(f"shots/port_{W}_{v}.png"), (1200, 1200), interpolation=cv2.INTER_AREA)
        p = min(p, 4) if v == "front" else p  # her last portraits: the head as it is now
        cam = camera(y, (0, (0 if v == "side" else 1) + FWD, zc - 1.0), 300, 7.5, size, p)
        B = RL[v][:, :2]
        if v != "side":
            A = lm.find(im)[0][:, :2]
            a, b = A[:468], B[:468]
            ca, cb = a.mean(0), b.mean(0)
            s = np.sqrt(((b - cb) ** 2).sum() / ((a - ca) ** 2).sum())
            base = lambda q, ca=ca, cb=cb, s=s: cb + (q - ca) * s
            SC.append(s)  # picture place -> drawing place
        else:  # the profile, from brow to throat

            def edge(m, x0=0):
                m = m[:, :: way * -1]
                e = m.shape[1] - 1 - np.argmax(m[:, ::-1] > 0, 1)
                return np.where(m.any(1), e, np.nan).astype(float)  # looking right

            pm = cv2.morphologyEx(PM[:, E_[i] : E_[i + 1]], cv2.MORPH_OPEN, np.ones((5, 5)))
            rm_ = cv2.morphologyEx((paper(im) > 22).astype("u1"), cv2.MORPH_OPEN, np.ones((5, 5)))
            ed, er = edge(pm), edge(rm_)
            _, zz = 0, 0
            py = cam[0](np.array([[0, 8.0 + FWD, eye - 1.0], [0, 8.0 + FWD, chin - 1.0]]))[0][:, 1]
            ry = np.arange(int(py[0]), int(py[1]))
            if fitnative.LIB is not None:
                s_vals = SC[0] * np.linspace(0.92, 1.08, 17)
                ty_offs = np.arange(-120, 121, 2) * 1.0
                best = fitnative.profile_align(
                    ed, er, ry, s_vals, ty_offs, ty_base=float(B[152, 1]), pivot=float(py[1]), min_frac=0.95, sign_mode=0
                )
            else:
                best = (1e9,)
                for s in SC[0] * np.linspace(0.92, 1.08, 17):
                    for ty in np.arange(-120, 121, 2) * 1.0 + (B[152, 1] - s * py[1]):
                        y2 = ry * s + ty
                        q = np.interp(y2, np.arange(len(ed)), ed) - s * er[ry]
                        k = np.isfinite(q)
                        if k.mean() < 0.95:
                            continue
                        tx = np.median(q[k])
                        c = np.abs(q[k] - tx).mean()
                        if c < best[0]:
                            best = (c, s, tx, ty)
            c, s, tx, ty = best
            wd, wr = pm.shape[1], 1200
            print("side fits", [round(float(x), 3) for x in best], "front scale", SC[0])
            base = (
                (lambda q: np.stack([E_[i] + q[:, 0] * s + tx, q[:, 1] * s + ty], 1))
                if way == -1
                else (
                    lambda q: np.stack([E_[i] + wd - 1 - ((wr - 1 - q[:, 0]) * s + tx), q[:, 1] * s + ty], 1)
                )
            )
        yy, xx = np.mgrid[-PAD:1200:20, :1200:20]
        g = np.c_[xx.ravel(), yy.ravel()].astype(float)
        m_ = base(g)
        if v != "side":
            q = RBFInterpolator(A, B - base(A), smoothing=30.0, kernel="linear", neighbors=60)(g)
            dd, _ = cKDTree(A).query(g)
            m_ = m_ + q * np.exp(-((dd / 70) ** 2))[:, None]
        m_ = cv2.resize(
            (m_).reshape(68, 60, 2).astype("f4"), (1200, 1200 + PAD), interpolation=cv2.INTER_LINEAR
        )
        mx, my = m_[..., 0] + 9.5 * s, m_[..., 1] + 9.5 * s
        hm = HM.copy()
        for e in EY:
            cv2.fillPoly(hm, [cv2.convexHull((B[e] + (B[e] - B[e].mean(0)) * 0.5).astype(np.int32))], 0)
        if v == "side":
            [
                cv2.fillPoly(hm, [cv2.convexHull((B[k] + (B[k] - B[k].mean(0)) * 0.35).astype(np.int32))], 0)
                for k in (
                    [70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 33, 133],
                    [300, 293, 334, 296, 336, 285, 295, 282, 283, 276, 263, 362],
                )
            ]  # her brow is not hair
        if v != "side":
            f = np.zeros_like(hm)
            cv2.fillPoly(f, [cv2.convexHull((B[OV]).astype(np.int32))], 1)
            f[int(B[BROW][:, 1].max()) + (2 if OVER else -60) :] = 0
            L = cv2.cvtColor(IM, cv2.COLOR_BGR2LAB)[..., 0].astype("f4")
            skin = np.median(L[(f > 0) & (hm == 0)])
            br = np.zeros_like(hm)
            [
                cv2.fillPoly(br, [cv2.convexHull(B[k].astype(np.int32))], 1)
                for k in (
                    [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
                    [300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
                )
            ]
            hm[(f > 0) & (br == 0) & (L < skin - (26 if OVER else 60)) & OVER] = 1
        HM2 = np.maximum(HM2, hm) if i else hm.copy()
        inp = (mx > E_[i]) & (mx < E_[i + 1] + (table("hair_spill")[W] * s if v == "side" else 0))
        lo = np.nonzero(PM[:, E_[i] : E_[i + 1]].sum(1) > 30)[0][-1] - 34
        my2 = np.minimum(my, lo)
        rm = lambda im_, fl=cv2.INTER_LINEAR: cv2.remap(
            im_, mx.astype("f4"), my2.astype("f4"), fl, borderMode=cv2.BORDER_REPLICATE
        )
        (hm.__setitem__(slice(lo - 6, None), 0) if table("hair_cropped")[W] else None)
        VIEWS.append(
            dict(
                name=v,
                cam=((lambda p, c=cam[0]: (lambda q: (q[0] + [0, PAD], q[1]))(c(p))),) + tuple(cam[1:]),
                D=rm(IM, cv2.INTER_CUBIC),
                hair=rm(hm * 255) * inp,
                ink=rm(PM * 255) * inp,
                size=(1200, 1200 + PAD),
                shot=cv2.copyMakeBorder(im, PAD, 0, 0, 0, cv2.BORDER_REPLICATE),
                bottom=my > lo,
            )
        )
    np.save(f"hd/{W}_face_hair2.npy", HM2)
else:
    size = (720, 1300)
    ms = limbs.mask(IM)
    g = sorted(
        sorted(
            limbs.segs(
                cv2.morphologyEx(
                    (ms[: int(len(ms) * 0.9)].sum(0) > 14).astype("u1")[None],
                    cv2.MORPH_CLOSE,
                    np.ones((1, 9)),
                )[0]
            ),
            key=lambda s: s[0] - s[1],
        )[:4]
    )
    for (v, yaw), (x0, x1) in zip((("front", 0), ("three", 38 * way), ("side", 90 * way), ("back", 180)), g):
        im = cv2.imread(f"shots/baldb_{W}_{v}.png")
        h, w = im.shape[:2]
        cam = camera(yaw, (0, 0, 84), 900, 6.1, size)
        x0, x1 = max(0, x0 - 14), min(IM.shape[1], x1 + 14)
        m = ms[:, x0:x1]
        mr = limbs.mask(im)
        hp = HM[:, x0:x1]
        ys = np.nonzero(m.sum(1) > 3)[0]
        yr = np.nonzero(mr.sum(1) > 3)[0]
        best = (-1,)
        keep = 1 - cv2.dilate(hp, np.ones((9, 9)))
        s0 = (yr[-1] - yr[0]) / (ys[-1] - ys[0])
        cx = np.nonzero(m[200:].sum(0) > 0)[0].mean()
        cr = np.nonzero(mr[250:].sum(0) > 0)[0].mean()
        small = cv2.resize(mr, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        for s in s0 * np.linspace(0.96, 1.04, 9):
            for dx in np.arange(-24, 25, 4):
                for dy in np.arange(-16, 17, 4):
                    A = np.float32(
                        [[s / 2, 0, (cr + dx - s * cx) / 2], [0, s / 2, (yr[-1] + dy - s * ys[-1]) / 2]]
                    )
                    q = cv2.warpAffine(m, A, (w // 2, h // 2))[:330]
                    k = cv2.warpAffine(keep, A, (w // 2, h // 2), borderValue=1)[:330] > 0
                    sm = small[:330]
                    i = ((q & sm) * k).sum() / max(((q | sm) * k).sum(), 1)  # head, neck and arms, hair aside
                    if i > best[0]:
                        best = (i, A * 2)
        A = best[1]
        wa = lambda q, fl=cv2.INTER_CUBIC, b=cv2.BORDER_REPLICATE: cv2.warpAffine(
            q, A, size, flags=fl, borderMode=b
        )
        print(v, "fits", round(best[0], 3))
        VIEWS.append(
            dict(
                name=v,
                cam=cam,
                D=wa(IM[:, x0:x1]),
                hair=wa(hp * 255, cv2.INTER_LINEAR, cv2.BORDER_CONSTANT),
                ink=wa(PM[:, x0:x1] * 255, cv2.INTER_LINEAR, cv2.BORDER_CONSTANT),
                size=size,
                shot=im,
                bottom=np.zeros((1300, 720), bool),
            )
        )
if (
    SH == "face"
):  # the three drawings do not agree on how high the crown is: halfway between the front one and the middle of the three, and all of them stretched above the brow to that
    hz_ = []
    ye_ = []
    for v in VIEWS:
        m = cv2.morphologyEx((v["hair"] > 110).astype("u1"), cv2.MORPH_OPEN, np.ones((9, 9)))
        m[:, 1000:] = 0
        have = np.nonzero(m.sum(1) > 40)[0][0]
        pr = lambda z, y: v["cam"][0](np.array([[0, y, z]]))[0][0, 1]
        zz = np.arange(eye + 6, eye + 22, 0.05)
        top = v["cam"][0](np.c_[zz * 0, zz * 0 + FWD + 1.5, zz])[0][:, 1]
        hz_.append(float(np.interp(-have, -top, zz)) - eye)
        ye_.append((pr(eye + 2.0, FWD + 9), have, top, zz))
    aim = 0.5 * hz_[0] + 0.5 * float(np.median(hz_))
    print("crown above the eyes: front, three, side", np.round(hz_, 1), "taken", round(aim, 1))
    for v, (ye, have, top, zz) in zip(VIEWS, ye_):
        want = float(np.interp(eye + aim, zz, top))
        k = (ye - have) / (ye - want)
        gy, gx = np.mgrid[: v["size"][1], : v["size"][0]].astype("f4")
        up_ = np.clip((ye - gy) / 90, 0, 1)
        k = 1 + (k - 1) * up_
        gy = np.where(gy < ye, ye - (ye - gy) * k, gy).astype("f4")
        for n in ("D", "hair", "ink"):
            v[n] = cv2.remap(
                v[n],
                gx,
                gy,
                cv2.INTER_CUBIC if n == "D" else cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
for v in VIEWS:
    v["hair"] = v["hair"] > 110
    v["ink"] = cv2.morphologyEx((v["ink"] > 110).astype("u1"), cv2.MORPH_CLOSE, np.ones((9, 9))) > 0
    v["bz"] = depth(v["cam"], BV, BT, v["size"])
    v["ink"] |= (SH != "face") & cv2.erode((v["bz"] < 9e3).astype("u1"), np.ones((5, 5))) > 0
    v["flip"] = False
    v["pxcm"] = v["cam"][4]
    if fitnative.LIB is not None:
        v["dh"] = (
            fitnative.edt_2d((~v["hair"]).astype("u1")) - fitnative.edt_2d(v["hair"].astype("u1"))
        ) / v["pxcm"]
        v["di"] = fitnative.edt_2d((~(v["ink"] | v["hair"])).astype("u1")) / v["pxcm"]
        L = G(cv2.cvtColor(v["D"], cv2.COLOR_BGR2GRAY).astype("f4"), (0, 0), 1.0)
        hz = v["hair"].astype("f4")
        L = L - fitnative.smooth_field_2d(L, hz, 9, eps=0.05)
        er = fitnative.morph_f32(hz, 5, 5, False)
        gx, gy = fitnative.sobel_2d(L)
        gx, gy = gx * er, gy * er
        s_ = 9 if SH == "face" else 5
        v["dir"], v["coh"] = fitnative.structure_tensor_dir(gx, gy, s_)
    else:
        v["dh"] = (
            cv2.distanceTransform((~v["hair"]).astype("u1"), cv2.DIST_L2, 5)
            - cv2.distanceTransform(v["hair"].astype("u1"), cv2.DIST_L2, 5)
        ) / v["pxcm"]  # cm outside of the hair
        v["di"] = cv2.distanceTransform((~(v["ink"] | v["hair"])).astype("u1"), cv2.DIST_L2, 5) / v["pxcm"]
        # which way the strokes run
        L = G(cv2.cvtColor(v["D"], cv2.COLOR_BGR2GRAY).astype("f4"), (0, 0), 1.0)
        hz = v["hair"].astype("f4")
        L = L - G(L * hz, (0, 0), 9) / np.maximum(G(hz, (0, 0), 9), 0.05)
        er = cv2.erode(hz, np.ones((5, 5)))
        gx, gy = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3) * er, cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3) * er
        s_ = 9 if SH == "face" else 5
        a, b, c = (G(q, (0, 0), s_) + 0.05 * G(q, (0, 0), s_ * 4) for q in (gx * gx, gy * gy, gx * gy))
        th = 0.5 * np.arctan2(2 * c, a - b) + np.pi / 2
        v["dir"] = np.stack([np.cos(th), np.sin(th)], -1).astype("f4")
        v["coh"] = np.sqrt((a - b) ** 2 + 4 * c * c) / np.maximum(a + b, 1e-6)
    dbg = v["D"].copy()
    dbg[v["hair"]] = dbg[v["hair"]] * 0.6 + np.array([200, 0, 200]) * 0.4
    ed = cv2.Canny(v["shot"], 40, 90) > 0
    dbg[ed] = (0, 200, 0)
    v["dbg"] = dbg

"""facepaint.py <work> <who..>: the skin of her face painted afresh from the hairless portrait (refs/bald/<who>_face.png), texel by texel: each is looked up in Unreal's portrait of her (shots/port_*, taken with exactly the present tex/<who>_face_r9.png), carried over to the drawing by face landmarks (not the brows': those follow the old paint) and divided by what Unreal's light makes of the paint. Front view in the middle, three-quarter view for the cheeks, mirrored on the far side. Changes tex/<who>_face_r9.png in place, what no view shows is carried on from the skin around it; run again after new portraits to settle the light."""

import sys, os, json, numpy as np, cv2

os.chdir(sys.argv[1])
WHOS = sys.argv[2:]
sys.argv = sys.argv[:1]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [".", HERE, "."]
import lm, raster, fitnative
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import distance_transform_edt as _edt_fallback
from hairstyles import STYLES, LINE, slant
from roster import table, part

edt = lambda mask, return_indices=False, **kw: (
    fitnative.edt_2d(np.asarray(mask, dtype=np.uint8))
    if (fitnative.LIB is not None and not return_indices and not kw)
    else _edt_fallback(mask, return_indices=return_indices, **kw)
)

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
BROW = [
    46,
    53,
    52,
    65,
    55,
    70,
    63,
    105,
    66,
    107,
    276,
    283,
    282,
    295,
    285,
    300,
    293,
    334,
    296,
    336,
    9,
    8,
    168,
    417,
    193,
    156,
    383,
    225,
    224,
    223,
    222,
    221,
    445,
    444,
    443,
    442,
    441,
    113,
    342,
]
LIN = lambda c: (
    fitnative.srgb_to_lin_f32(c)
    if fitnative.LIB is not None
    else np.where(c > 10.3, ((np.maximum(c, 0) / 255 + 0.055) / 1.055) ** 2.4, c / 255 / 12.92).astype("f4")
)
SRGB = lambda c: (
    fitnative.lin_to_srgb_f32(c)
    if fitnative.LIB is not None
    else np.where(c > 0.0031308, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055, c * 12.92) * 255
)
nrm = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
st = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
B = lambda x, s: fitnative.gauss2d_aniso(x, s) if fitnative.LIB is not None else cv2.GaussianBlur(x, (0, 0), s)
E = table("edges_paint")
EH = table("edges_hair")
# her ear in the hairless profile and in Unreal's portrait: top, back, bottom of the lobe, front of the lobe, where the helix runs in, the notch
EAR = table("ear_paint")
COLLAR = table("collar")
HAIR = table("hair_colour")


def fill(c, k, sc, N, S=((0.5, 1.0), (1.5, 0.05), (5.0, 0.001), (16.0, 0.00001))):
    """c where k is 1, smoothly carried on into where it is 0"""
    sm = lambda q_, s_: cv2.resize(
        B(cv2.resize(q_, (1024, 1024), interpolation=cv2.INTER_AREA), s_ * sc / 4),
        (N, N),
        interpolation=cv2.INTER_LINEAR,
    )
    fl = fw = 0
    for s_, k_ in S:
        fl = fl + k_ * sm(c * k[..., None], s_)
        fw = fw + k_ * sm(k, s_)
    return fl / np.maximum(fw, 1e-9)[..., None]


TINT, PARTW, SCALP, JAW = (
    part("paint", q) for q in ("scalp_from", "parting", "scalp", "jaw")
)  # where the scalp takes the hair's colour, cm above the hairline; how dark it is under the jaw
SIDE = 0.16  # how much less light her cheeks and temples get than her brow, at the most
JLM = [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397]


def under(X, T, VN, eary):
    """0 where light from above and in front of each place reaches it, 1 where her jaw keeps it off"""
    S = np.zeros(len(X))
    W_ = np.zeros(len(X))
    az = np.arctan2(X[:, 0], X[:, 1] - eary + 3)
    u_ = np.unique(T)
    c = X[u_].mean(0)
    for el in np.radians((20, 35, 50)):
        for a_ in np.radians((-75, -50, -25, 0, 25, 50, 75)):
            d = np.array([np.sin(a_) * np.cos(el), np.cos(a_) * np.cos(el), np.sin(el)])
            r = np.array([np.cos(a_), -np.sin(a_), 0])
            up = np.cross(r, d)
            p = np.c_[(X - c) @ r, (X - c) @ up] * 28 + 500
            z = (X - c) @ d
            zb, s_ = raster.draw(
                p[T].reshape(-1, 2),
                np.arange(T.size).reshape(-1, 3),
                (1000, 1000),
                z[T].reshape(-1, 1).astype("f4"),
                depth=z[T].reshape(-1).astype("f4"),
            )
            zb = np.where(s_, zb.reshape(1000, 1000), -1e4).astype("f4")
            q = p.astype("f4")
            samp_z = (
                fitnative.remap_2d(zb, q[:, :1], q[:, 1:], nearest=True)
                if fitnative.LIB is not None
                else cv2.remap(zb, q[:, :1], q[:, 1:], cv2.INTER_NEAREST)
            )
            vis = z > samp_z.ravel() - 0.35
            w_ = np.maximum(np.cos(az - a_), 0) ** 4
            S += w_ * (1 - vis * st(-0.02, 0.30, VN @ d))
            W_ += w_
    return S / np.maximum(W_, 1e-6)


def hollow(X, T, VN, r=0.42):
    """how far the skin round each place rises above it (creases, positive) or falls away (ridges, negative), about -1 to 1"""
    if fitnative.LIB is not None:
        return fitnative.face_hollow(X, T, VN, r=r)
    from scipy.spatial import cKDTree

    q = X[T]
    f = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    ar = np.linalg.norm(f, axis=1)
    c = q.mean(1)
    fn = nrm(f)
    u_ = np.unique(T)
    K = cKDTree(c)
    fn *= np.sign((fn * VN[T[:, 0]]).sum(1))[:, None]
    H = np.zeros(len(X))
    for i, l in zip(u_, K.query_ball_point(X[u_], r)):
        l = np.array(l, int)
        l = l[(fn[l] @ VN[i]) > -0.3] if len(l) else l
        if len(l) < 4:
            continue
        d = c[l] - X[i]
        n = np.linalg.norm(d, axis=1)
        w = ar[l] * (n > 0.05)
        H[i] = (w * (d @ VN[i]) / np.maximum(n, 0.05)).sum() / max(w.sum(), 1e-9)
    return H


def edge_fix(b, xy, T, z, R):
    """chin and jaw points of the finder moved up or down on to the edge where her neck really disappears behind her jaw"""
    g = np.c_[xy[:, 0], R - xy[:, 1]]
    zb, s_ = raster.draw(
        g[T].reshape(-1, 2),
        np.arange(T.size).reshape(-1, 3),
        (R, R),
        z[T].reshape(-1, 1).astype("f4"),
        depth=-z[T].reshape(-1).astype("f4"),
    )
    zb = np.where(s_, zb.reshape(R, R), 999.0)[::-1]
    k = R / 39.3
    X_, D_ = [], []
    for j in JLM:
        x, y = b[j]
        c = np.median(zb[:, int(x) - 1 : int(x) + 2], 1)
        y0, y1 = int(y - 0.7 * k), int(y + 1.3 * k)
        st_ = c[y0 + 4 : y1 + 4] - c[y0:y1]
        i = int(np.argmax(st_))
        if st_[i] > 0.45:
            X_.append(x)
            D_.append(y0 + i + 2 - y)
    print("   jaw points moved", np.round(np.array(D_) / k, 2))
    if len(X_) < 4:
        return b
    o = np.argsort(X_)
    X_, D_ = np.array(X_)[o], np.array(D_)[o]
    b = b.copy()
    jy = np.interp(b[:, 0], *(lambda q: (q[np.argsort(q[:, 0])][:, 0], q[np.argsort(q[:, 0])][:, 1]))(b[JLM]))
    y17 = b[17, 1]
    w = np.clip((b[:, 1] - y17) / np.maximum(jy - y17, 1), 0, 1)
    inside = (b[:, 0] > X_[0] - 0.6 * k) & (b[:, 0] < X_[-1] + 0.6 * k)
    b[:, 1] += np.where(inside, np.interp(b[:, 0], X_, D_) * w, 0)
    return b


BROW_, NOSE, EARS = (
    part("paint", q) for q in ("brows", "nose", "ears")
)  # her brows darker by; the crease round the nose wings and the shade beneath the nose, both from the head's own shape
ROSE = part("paint", "lips")  # both lips a little rosier
FOREHEAD, DIMPLE, NOSTRIL = (part("paint", q) for q in ("forehead", "dimple", "nostril"))
RELIEF = part(
    "paint", "relief"
)  # how much of the drawing's broad light and shade (forehead, bridge of the nose, lids) comes back after the evening out, 0 to 1
UPLIP = part(
    "paint", "upper_lip"
)  # upper lip: how much more light its paint needs than the photographs say, red green blue
MAPS = os.environ.get("MAPS", "1")
SHADOW = os.environ.get("SHADOW", "")  # MAPS= leaves her supplied makeup maps out
for w in WHOS:
    X = np.fromfile(f"ward/posed_{w}_face_v.bin", "<f4").reshape(-1, 3).astype(float)
    m = np.fromfile(f"ward/posed_{w}_face_m.bin", "<i4") == 8
    T = np.fromfile(f"ward/posed_{w}_face_t.bin", "<i4").reshape(-1, 3)[m]
    UV = np.fromfile(f"ward/posed_{w}_face_uv.bin", "<f4").reshape(-1, 3, 2)[m]
    q = np.unique(X.round(3), axis=0, return_inverse=True)[1].ravel()
    n_ = np.zeros((q.max() + 1, 3))
    f = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
    [np.add.at(n_, q[T[:, c]], f) for c in range(3)]
    VN = nrm(n_)[q]
    ctr = X[T].mean((0, 1))
    VN *= np.sign(((X - ctr) * VN).sum(1).mean())
    vj = json.load(open(f"views_{w}.json"))
    H_ = json.load(open(f"fit_{w}.json"))["handles"]
    zc = H_["64"][2]
    FWD = json.load(open(HERE + "/posture.json"))[w]["fwd"]
    sheet = cv2.imread(f"refs/bald/{w}_face.png")
    hs = cv2.imread(f"refs/{w}_face.png")
    d0, h0 = sheet[:, : E[w][1]], hs[:, : EH[w][1]]
    a0, h_ = lm.find(d0)[0][:468, :2], lm.find(h0)[0][:468, :2]
    pts = [50, 280, 101, 330, 205, 425, 36, 266, 4, 5, 199, 175]
    med = lambda im, p: np.median([LIN(B(im.astype("f4"), 3))[int(y), int(x)] for x, y in p[pts]], 0)
    gain = np.clip(med(h0, h_) / med(d0, a0), 0.85, 1.18)
    print(w, "haired sheet against hairless", gain.round(2))
    fn = f"tex/{w}_face_r9.png"
    old = LIN(cv2.imread(fn).astype("f4"))
    N = len(old)
    u_ = UV.reshape(-1, 2) % 1.0
    pu = np.c_[u_[:, 0] * N, (1 - u_[:, 1]) * N]
    tri = np.arange(len(u_)).reshape(-1, 3)
    num = np.zeros_like(old)
    den = np.zeros(old.shape[:2], "f4")
    numb, denb = num.copy(), den.copy()
    VW_ = []
    cmu = np.linalg.norm(X[T[:, 0]] - X[T[:, 1]], axis=1)
    px = np.linalg.norm(pu[tri[:, 0]] - pu[tri[:, 1]], axis=1)
    sc = np.median((px / np.maximum(cmu, 1e-3))[(VN[T[:, 0]][:, 1] > 0.7)])
    print("  texels per cm", sc.round())
    ORI = np.array([0, 0, zc])
    eary = X[np.abs(X[:, 0]) > np.percentile(np.abs(X[:, 0]), 99.5)][:, 1].mean()
    z_im, sn0 = raster.draw(
        pu, tri, (N, N), np.c_[X[:, 2] - zc, np.abs(X[:, 0]), X[:, 1] - eary][T].reshape(-1, 3).astype("f4")
    )
    z_im, sn0 = z_im[::-1], sn0[::-1]
    cz = H_["8"][2] - zc
    a_, _, c_ = COLLAR[w]
    nk = X[(np.abs(X[:, 2] - zc - cz + 4) < 1) & (np.abs(X[:, 0]) < 9)][:, 1]
    yc = (nk.min() + nk.max()) / 2 - eary
    free = st(
        0.4, 0.9, z_im[..., 0] - (cz + a_ + (c_ - a_) * np.clip((yc + 7.5 - z_im[..., 2]) / 14, -0.3, 1.1))
    ).astype("f4")  # not under the crew neck she is photographed in
    if w in JAW:
        UJ = (
            raster.draw(
                pu,
                tri,
                (N, N),
                (
                    under(X, T, VN, eary)
                    * st(cz - 6.5, cz - 2.5, X[:, 2] - zc)
                    * (1 - st(cz + 4, cz + 5.5, X[:, 2] - zc))
                    * st(-1.5, 0.8, X[:, 1] - eary)
                )[T]
                .reshape(-1, 1)
                .astype("f4"),
            )[0][::-1]
            .reshape(N, N)
            .astype("f4")
        )
    EARM = np.zeros(old.shape[:2], "f4")
    LN = np.zeros_like(old)
    LD = np.zeros(old.shape[:2], "f4")
    for i, v in enumerate(("front", "three", "side")):
        r = cv2.imread(f"shots/port_{w}_{v}.png")
        R = r.shape[0]
        rb = cv2.imread(f"shots/port_{w}_{v}b.png")[:, ::-1] if v != "front" else None
        d = sheet[:, E[w][i] : (E[w] + (9999,))[i + 1]]
        big_ = f"{table('drawings')[w]}/portrait-bald-{v}.png"
        d = cv2.imread(big_) if v != "side" and os.path.exists(big_) else d
        a = lm.find(d)[0][:468, :2]
        gn = np.clip(med(h0, h_) / med(d, a), 0.85, 1.18) if d.shape[0] > 1000 else gain
        b = lm.find(r)[0][:468, :2] if v != "side" else None
        use = np.setdiff1d(np.arange(468), BROW)
        print("  ", v, "render", R)
        y, p = np.radians(vj[v])
        p = np.radians(4) if v == "front" and 4 < vj[v][1] < 9 else p
        at = np.array([0, (0 if v == "side" else 1) + FWD, zc - 1])
        dr = np.array([np.sin(y) * np.cos(p), np.cos(y) * np.cos(p), np.sin(p)])
        e = at + 300 * dr
        u = nrm(np.cross([0, 0, 1.0], -dr))
        vv = np.cross(-dr, u)
        F = R / 2 / np.tan(np.radians(3.75))
        proj = lambda Y: (
            lambda g_: (lambda z_: np.stack([R / 2 + F * (g_ @ u) / z_, R / 2 - F * (g_ @ vv) / z_], 1))(
                g_ @ -dr
            )
        )(Y - e)
        if w in JAW and v != "side":
            b = edge_fix(b, proj(X), T, (X - e) @ -dr, R)
        if v == "three":
            q_ = proj(X)
            q_[VN @ dr < 0.2] = 1e6
            j_ = np.array([np.argmin(((q_ - t) ** 2).sum(1)) for t in b])
            LMV = j_
        if v == "side":
            SM = np.load(f"tmp/lev_{w}.npz")["A"]
            SM = np.array(SM) * [[R / 1000]]
            inv = lambda p_: (np.asarray(p_, float) - SM[:, 2]) @ np.linalg.inv(SM[:, :2]).T
            ea = np.array(EAR[w][0], float)
            lx = table("edges_bald")[w][2]
            lx0 = lx - E[w][2]
            d = sheet[:, lx:]
            ea = ea - [lx0, 0]
            fwdp = ea @ SM[:, :2].T + SM[:, 2]
            b = proj(X)[LMV]
            ok = (VN[LMV] @ dr > 0.2) & (X[LMV][:, 0] * dr[0] > 1.0)
            use = np.array([t for t in use if ok[t]])
            b = np.r_[b[use], fwdp]
            use = np.arange(len(b))
        if v == "front":
            box = lambda im, p, k_: (
                lambda c, h: np.median(
                    LIN(B(im.astype("f4"), 2))[
                        int(c[1] + 0.16 * h) : int(c[1] + 0.30 * h),
                        int(c[0] - 0.14 * h) : int(c[0] + 0.14 * h),
                    ].reshape(-1, 3),
                    0,
                )
            )(p[152], np.linalg.norm(p[10] - p[152]))
            NG = None
            pc = R / 39.3 * np.linalg.norm(a[10] - a[152]) / np.linalg.norm(b[10] - b[152])
            Dl = LIN(B(d.astype("f4"), 2))
            zs = np.arange(0.8, 6.0, 0.3)
            PF = (
                np.stack(
                    [
                        np.median(
                            Dl[
                                int(a[152, 1] + q_ * pc) - 3 : int(a[152, 1] + q_ * pc) + 4,
                                int(a[152, 0] - 2.6 * pc) : int(a[152, 0] + 2.6 * pc),
                            ].reshape(-1, 3),
                            0,
                        )
                        for q_ in zs
                    ]
                )
                * gn
            )
            PF = (0.45 * PF + 0.55 * np.median(PF[4:], 0)) * 0.95
            print("   drawn neck", SRGB(np.median(PF, 0)).round())
        g = (
            np.stack(np.meshgrid(np.arange(0, R + 8, 8), np.arange(0, R + 8, 8)), -1)
            .reshape(-1, 2)
            .astype(float)
        )
        mp = (
            (
                inv(g)
                if v == "side"
                else RBFInterpolator(b[use], a[use], smoothing=8, neighbors=min(70, len(use)))(g)
            )
            .reshape(-(-(R + 8) // 8), -1, 2)
            .astype("f4")
        )
        k = np.zeros((R, R), "u1")
        eh = (
            cv2.dilate(
                cv2.fillPoly(np.zeros((R, R), "u1"), [cv2.convexHull(b[-6:].astype(np.int32))], 1),
                np.ones((25, 25)),
            )
            if v == "side"
            else k * 0
        )
        b_ = b
        b = b if v != "side" else np.zeros((468, 2))
        c = b[OV].mean(0)
        o = c + (b[OV] - c) * np.where(b[OV][:, 1:] < c[1], 1.16, 1.0)
        k = (
            cv2.fillPoly(k, [o.astype(np.int32)], 1)
            if v != "side"
            else cv2.dilate(cv2.fillPoly(k, [cv2.convexHull(b_.astype(np.int32))], 1), np.ones((41, 41)))
        )
        if v == "side":
            a_m = (np.abs(d.astype(int) - np.median(d[:30].reshape(-1, 3), 0)).sum(2) > 45).astype("u1")
            a_m[:, :] = cv2.morphologyEx(a_m, cv2.MORPH_CLOSE, np.ones((9, 9)))
            k = cv2.warpAffine(a_m, SM, (R, R))
        K = np.clip(edt(k) / (0.9 * R / 39.3), 0, 1).astype("f4")
        for sg in (1, -1):
            if v == "front" and sg < 0:
                continue
            Y = X * [sg, 1, 1]
            nn = VN * [sg, 1, 1]
            gg = Y - e
            z = gg @ -dr
            xy = np.stack([R / 2 + F * (gg @ u) / z, R / 2 - F * (gg @ vv) / z], 1)
            fc = np.clip(nn @ dr, 0, 1)
            own = np.sign(Y[:, 0]) == np.sign(dr[0])
            lat = np.abs(Y[:, 0])
            we = (
                st(0.25, 0.75, fc) * (1 - st(4.6, 6.2, lat))
                if v == "front"
                else (
                    st(0.25, 0.75, fc)
                    if v == "three"
                    else (lambda k_: st(0.04, 0.35, fc) * (1 - k_) + st(0.25, 0.75, fc) * k_)(
                        st(cz + 1.2, cz + 3.2, Y[:, 2] - zc)
                    )
                )
                * own
                * (st(4.6, 6.2, lat) if v == "three" else 1)
                * (
                    (1 - 0.97 * st(6.3, 7.0, lat))
                    if v == "three"
                    else 1.5
                    * np.maximum(
                        st(6.3, 7.0, lat), st(3.0, 4.6, lat) * (1 - st(cz + 0.6, cz + 2.2, Y[:, 2] - zc))
                    )
                )
            )
            broad = st(0.1, 0.9, fc) * own * (2.5 if v == "front" else st(0, 3.0, lat))
            at_ = np.c_[xy, we, fc, z, broad].astype("f4")
            Q = R // 2
            zb, zs_ = raster.draw(
                np.c_[xy[:, 0] / 2, Q - xy[:, 1] / 2][T].reshape(-1, 2),
                tri,
                (Q, Q),
                z[T].reshape(-1, 1).astype("f4"),
                depth=-z[T].reshape(-1).astype("f4"),
            )
            zb = np.where(zs_, zb.reshape(Q, Q), 1e4)[::-1].astype("f4")
            zb = cv2.dilate(zb, np.ones((3, 3))) if 0 else zb
            im, sn = raster.draw(pu, tri, (N, N), at_[T].reshape(-1, 6))
            im, sn = im[::-1], sn[::-1]
            seen = (
                im[..., 4]
                < cv2.remap(cv2.erode(zb, np.ones((5, 5))), im[..., 0] / 2, im[..., 1] / 2, cv2.INTER_LINEAR)
                + 0.45
            ).astype("f4")
            seen = np.clip(B(seen, 0.12 * sc) * 2 - 1, 0, 1) * free
            seen = np.maximum(
                seen,
                (z_im[..., 2] > 5)
                * (np.abs(z_im[..., 0] - 4.4) < 1.7)
                * (z_im[..., 1] > 1.2)
                * (z_im[..., 1] < 6.6)
                * (1.0 if v != "three" or sg == 1 or 1 else 0),
            )
            im[..., 2] *= seen
            im[..., 3] *= seen
            mx, my, W_ = im[..., 0], im[..., 1], im[..., 2] * sn
            dx = cv2.remap(mp, mx / 8, my / 8, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            D = LIN(
                cv2.remap(
                    cv2.resize(d, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC).astype("f4"),
                    dx[..., 0] * 2 + 0.5,
                    dx[..., 1] * 2 + 0.5,
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
            ) * (gn if v != "side" else gain)
            rr = LIN(cv2.remap((r if sg > 0 else rb).astype("f4"), mx, my, cv2.INTER_LINEAR))
            kk = cv2.remap(K, mx, my, cv2.INTER_LINEAR) * W_
            M_ = ((kk > 0.02) | ((im[..., 3] > 0.25) & sn)).astype("f4")
            lo = lambda q_: B(q_ * M_[..., None], 0.18 * sc)
            li = np.clip((lo(rr) + 1e-4) / (lo(old) + 1e-4), 0.2, 5.0)
            kb = cv2.remap(K, mx, my, cv2.INTER_LINEAR) * im[..., 5] * seen * sn
            numb += D * kb[..., None]
            denb += kb
            DF = (D.astype("f4"), kk.astype("f4")) if v == "front" else DF
            VW_.append((np.minimum(D, 60000).astype("f2"), kk.astype("f4"), kb > 0.03))
            wl = np.clip(im[..., 3], 0, 1) ** 2 * sn
            LN += li * wl[..., None]
            LD += wl
            if v == "side":
                EARM = np.maximum(
                    EARM,
                    cv2.remap(cv2.GaussianBlur(eh.astype("f4"), (0, 0), 4), mx, my, cv2.INTER_LINEAR)
                    * (W_ > 0.05),
                )
            if v == "three" and sg > 0:
                print("   light on the cheek", np.median(li[M_ > 0], 0).round(2))
    # each drawing has its own light: before they are joined, each is brought to one broad colour, a slow mix of all of them. Evened out only afterwards, the joins stayed as lines down the temples and cheeks
    br_ = (numb / np.maximum(denb, 1e-3)[..., None]).astype("f4")
    lb_ = br_.mean(2)
    ok_ = (denb > 0.05).astype("f4")
    md_ = B(lb_ * ok_, 1.2 * sc) / np.maximum(B(ok_, 1.2 * sc), 1e-3)
    ok_ *= (lb_ > 0.72 * md_) & (lb_ < 1.35 * md_) & (EARM < 0.02)
    num[:] = 0
    den[:] = 0
    for D, kk, see in VW_:
        D = D.astype("f4")
        m_ = ok_ * see
        w_ = np.maximum(B(m_, 0.9 * sc), 1e-3)[..., None]
        rt = np.clip(
            (B(br_ * m_[..., None], 0.9 * sc) + 1e-5) / (B(D * m_[..., None], 0.9 * sc) + 1e-5), 0.6, 1.6
        )
        rw = (np.clip(w_[..., 0] * 4 - 0.2, 0, 1) * (1 - np.clip(EARM, 0, 1)))[..., None]
        num += D * (1 + (rt - 1) * rw) * kk[..., None]
        den += kk
        q_ = (m_ > 0) & (kk > 0.05)
        print(
            "   brought to one light", (np.percentile(rt[q_], [5, 50, 95]).round(2) if q_.any() else "unseen")
        )
    del VW_, numb, denb, br_, lb_, ok_, md_, rt, rw, m_
    # what each place should look like: the drawing where it is seen squarely, carried on smoothly elsewhere; the neck after the drawn neck; under the hair a little of its colour
    eye = (H_["22"][2] + H_["18"][2]) / 2
    qe = np.fromfile(f"ward/posed_{w}_face_v.bin", "<f4").reshape(-1, 3).astype(float)
    qe = qe[np.abs(qe[:, 2] - eye) < 2]
    h = X - [0, qe[np.abs(qe[:, 0]) > np.percentile(np.abs(qe[:, 0]), 97)][:, 1].mean(), eye]
    print("   hairline from", (X - h)[0].round(2))  # the same place as in groom.py
    ln = np.array(STYLES[w].get("line", LINE), float)
    a_z = np.degrees(np.arctan2(np.abs(h[:, 0]), h[:, 1] - 1.0))
    up = h[:, 2] - np.interp(a_z, ln[:, 0], ln[:, 1])
    up = up / slant(ln, a_z) if STYLES[w].get("slant") else up
    up, sn = raster.draw(pu, tri, (N, N), up[T].reshape(-1, 1).astype("f4"))
    up = up[::-1].reshape(N, N)
    sn = sn[::-1]
    up = up.astype("f4")
    zz, ax_, yy = z_im[..., 0], z_im[..., 1], z_im[..., 2]
    EARM = (
        np.maximum(
            EARM,
            B(
                cv2.morphologyEx(
                    EARM,
                    cv2.MORPH_CLOSE,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(2.6 * sc) | 1,) * 2),
                ),
                0.08 * sc,
            ),
        )
        if w in EARS
        else EARM
    )
    ear = np.clip(EARM * (1 - st(1.0, 1.7, yy)), 0, 1)  # the hidden folds inside her ear belong to it too
    face = (
        (1 - st(0.9, 2.0, up))
        * (1 - st(6.1, 6.8, ax_))
        * st(cz + 0.1, cz + 1.2, zz - 0.12 * np.maximum(ax_ - 3, 0))
    )
    jw = st(3.2, 4.8, ax_) * st(cz - 4.5, cz - 0.5, zz) * (1 - st(0.9, 2.0, up))
    A = np.clip(den * 5 - 0.15, 0, 1) * np.maximum(np.maximum(ear, face), jw) * sn
    tg = num / np.maximum(den, 1e-4)[..., None]
    good = ((A > 0.7) & (up < 0.6) & (ear < 0.02)).astype("f4")
    lum = tg.mean(2)
    med_ = B(lum * good, 1.2 * sc) / np.maximum(B(good, 1.2 * sc), 1e-3)
    rim = good * ((lum > 0.72 * med_) & (lum < 1.35 * med_))  # skin only, no brow or liner, runs on
    fk = (rim * st(2.4, 3.0, zz)).astype("f4")
    lf_ = lambda g_: B(tg.astype("f4") * fk[..., None], g_ * sc) / np.maximum(B(fk, g_ * sc), 1e-3)[..., None]
    tg = tg * (
        1
        + (np.clip(lf_(1.8) / np.maximum(lf_(0.35), 1e-4), 0.8, 1.25) - 1)
        * (np.clip(B(fk, 0.25 * sc) * 1.5 - 0.4, 0, 1) * (1 - st(0.0, 0.6, up)))[..., None]
    )
    del fk  # an open forehead has no patches: pores stay, blots go
    if w in JAW:
        ja, jl, jb = JAW[w] if isinstance(JAW[w], tuple) else (JAW[w], 0, 0.10)
        UJ = np.clip(
            (UJ - jl) / (1 - jl), 0, 1
        )  # strength; shade under this much is left to the drawing; softness of its edge in cm
        # what lies under her jaw, as light from above and in front leaves it: no drawn shadow is copied there, one of our own runs evenly along the edge
        u_ = B(np.clip(st(0.22, 0.5, UJ), 0, 1).astype("f4"), 0.10 * sc)
        wide = B(np.clip(st(0.15, 0.4, UJ), 0, 1).astype("f4"), 0.55 * sc)
        dkj = ((lum < 0.88 * med_) & (wide > 0.06) & (ax_ > 2.4)).astype("f4")
        A = A * (
            1
            - np.maximum(
                u_,
                np.clip(B(cv2.dilate(dkj, np.ones((int(0.12 * sc) | 1,) * 2)), 0.18 * sc) * 1.5 - 0.1, 0, 1)
                * (ax_ > 2.2),
            )
        )
        JS = B((UJ * ja).astype("f4"), jb * sc)
    nbl = 1 - st(cz - 1.8, cz + 0.6, zz - 0.12 * np.maximum(ax_ - 3, 0))
    nbl = np.maximum(nbl, u_) if w in JAW else nbl
    pb = LIN(cv2.imread(f"tex/{w}_face_pure0.png").astype("f4"))
    k_ = sn & (zz < cz - 9.2) & (yy > -6)
    low = np.median(pb[k_], 0) if k_.sum() > 500 else PF[-1]
    bl = cz - zz
    tn = np.stack([np.interp(bl, zs, PF[:, c]) for c in range(3)], -1).astype("f4")
    mx_ = st(2.0, 8.5, bl)[..., None].astype("f4")
    tn = (tn * (1 - mx_) + low * mx_).astype("f4")
    print("   neck from", SRGB(PF[3]).round(), "to", SRGB(low).round())
    f0 = fill(np.where(rim[..., None] > 0, tg, 0), rim, sc, N)
    f1 = f0 * (1 - nbl[..., None]) + tn * nbl[..., None]
    hc = LIN(np.array(HAIR[w][::-1], "f4"))
    sk_ = st(*TINT.get(w, (1.2, 3.2)), up) * (1 - ear) * (w in SCALP)
    f1 = f1 * (1 + (np.array(SCALP.get(w, (1, 1, 1))[::-1], "f4") - 1) * sk_[..., None])
    hc = hc * np.array(SCALP.get(w, (1, 1, 1))[::-1], "f4")
    us = (
        st(*TINT.get(w, (1.2, 3.2)), up)
        * 0.8
        * (1 - ear)
        * (1 - 0.5 * np.exp(-((ax_ / PARTW.get(w, 0.01)) ** 2)))
    )[..., None]
    f1 = f1 * (1 - us) + hc * us
    nz = ((lum < 0.72 * med_) & (ax_ < 1.5) & (zz > -0.75) & (zz < 1.5) & (yy > 5.5)).astype("f4")
    nz = (
        np.clip(B(cv2.dilate(nz, np.ones((int(0.10 * sc) | 1,) * 2)), 0.07 * sc) * 1.6 - 0.2, 0, 1)
        * (1 - st(1.3, 1.65, ax_))
        * (1 - st(0.7, 1.1, zz))
    )
    tg = (
        tg * (1 - nz[..., None]) + f0 * nz[..., None] * 0.93
    )  # her drawn nostrils are not painted beside the real ones
    if (
        w in NOSE
    ):  # the drawn wings lie a little beside hers: their lines would make a second edge on her cheek
        nw = B(
            (
                (1 - st(2.3, 2.8, ax_)) * st(-1.35, -1.0, zz) * (1 - st(1.1, 1.8, zz)) * st(2.5, 3.6, yy)
            ).astype("f4"),
            0.05 * sc,
        )[..., None]
        tg = tg * (1 - nw) + f0 * nw
        nx_ = raster.draw(pu, tri, (N, N), np.abs(VN[:, :1])[T].reshape(-1, 1).astype("f4"))[0][::-1].reshape(
            N, N
        )  # the sides of the nose turn from the light
        hu = (
            raster.draw(
                pu,
                tri,
                (N, N),
                np.c_[hollow(X, T, VN), under(X, T, VN, eary), hollow(X, T, VN, 1.0)][T]
                .reshape(-1, 3)
                .astype("f4"),
            )[0][::-1]
            .reshape(N, N, 3)
            .astype("f4")
        )
        q_ = (
            (
                B((NOSE[w][0] * st(0.05, 0.42, hu[..., 0])).astype("f4"), 0.05 * sc)
                + NOSE[w][2] * st(0.03, 0.34, hu[..., 2])
            )
            * (0.35 + 0.65 * st(0.45, 1.0, ax_))
            + NOSE[w][1] * hu[..., 1]
            + 0.13 * st(0.45, 0.95, nx_) * st(-1.2, -0.4, zz) * (1 - st(0.9, 1.7, zz))
        )
        tg = tg * (1 - B(q_.astype("f4"), 0.05 * sc)[..., None] * nw * np.array([1.08, 1.05, 0.93], "f4"))
        tg = (
            tg * (1 + 0.16 * np.exp(-((ax_ / 0.42) ** 2) - ((zz - 0.75) / 0.32) ** 2) * (yy > 6.5))[..., None]
        )
        ek = np.clip(ear * 1.4, 0, 1)
        g_ = (
            (ek > 0.5) & (den * 5 > 0.6) & (lum > 0.55 * np.median(lum[(ek > 0.5) & (den * 5 > 0.6)]))
        ).astype("f4")
        eb = fill(np.where(g_[..., None] > 0, tg, 0), g_, sc, N, S=((0.7, 1.0), (2.0, 0.05), (5.0, 0.001)))
        q_ = (
            EARS[w][0] * st(0.05, 0.42, hu[..., 0])
            + EARS[w][1] * hu[..., 1]
            - 0.10 * st(0.06, 0.35, -hu[..., 0])
        )
        tg = tg * (1 - ek[..., None]) + ek[..., None] * eb * (
            1 - B(q_.astype("f4"), 0.03 * sc)[..., None] * np.array([1.05, 1.06, 1.0], "f4")
        )  # her ears likewise: the drawn colour, the shade of her own folds
        A = np.maximum(
            A, np.maximum(nw[..., 0], np.clip(ear * 1.4, 0, 1) * sn)
        )  # both also where no picture shows them: left out there, the shade ended in a hard pale patch round the nostrils
    Aw = np.clip(B(A, 0.12 * sc), 0, 1) * np.minimum(1, A * 1.5)
    Tg = (f1 * (1 - Aw[..., None]) + tg * Aw[..., None]).astype("f4")
    del f0, f1, tn, us, D, rr, li, dx, im
    if w in JAW:
        Tg = Tg * (1 - JS[..., None] * np.array([1.25, 1.08, 0.85], "f4"))
    fo = raster.draw(pu, tri, (N, N), np.abs(VN[:, :1])[T].reshape(-1, 1).astype("f4"))[0][::-1].reshape(N, N)
    fo = B(
        (
            SIDE
            * st(0.45, 0.97, fo)
            * st(cz - 1.0, cz + 2.0, zz)
            * (1 - np.clip(ear * 1.4, 0, 1))
            * st(-1.0, 0.5, yy)
        ).astype("f4"),
        0.4 * sc,
    )
    Tg = (Tg * (1 - fo[..., None] * np.array([1.25, 1.05, 0.9], "f4"))).astype(
        "f4"
    )  # her cheeks and temples turn from the light, as in the drawn front view
    dk = (sn & (LD < 0.03) & (ax_ < 2.2) & (np.abs(zz) < 1.6) & (yy > 6)).astype("f4")
    dk = np.clip(B(dk, 0.06 * sc) * 1.3, 0, 1)[..., None]
    Tg = Tg * (1 - dk) + dk * Tg * list(NOSTRIL.get(w, (0.2, 0.18, 0.2)))  # inside her nostrils
    # lids and the inside of the lips from the supplied masks: the drawing's own lashes would lie smeared on her lids, and no view shows the lips' inner band
    if MAPS:
        import re

        MD = table("drawings")[w] + "/face"
        tb = {
            k: (LIN(np.array([int(h[i : i + 2], 16) for i in (4, 2, 0)], "f4")), float(v))
            for k, h, v in re.findall(
                r"mask-(\w+)\.png \| #(\w{6}) \| ([\d.]+)", open(MD + "/README.md").read()
            )
        }
        [tb.setdefault(k, (np.zeros(3, "f4"), 0.0)) for k in ("eyeliner", "eyeshadow")]
        mk = lambda k: (
            cv2.resize(cv2.imread(f"{MD}/mask-{k}.png", 0), (N, N), interpolation=cv2.INTER_LINEAR).astype(
                "f4"
            )[..., None]
            / 255
        )
        lp = mk("lips")
        gd = (
            (lp[..., 0] > 0.6) & (A > 0.8) & (lum > 0.35 * np.median(lum[(lp[..., 0] > 0.6) & (A > 0.8)]))
        ).astype("f4")
        lf = fill(np.where(gd[..., None] > 0, tg, 0), gd, sc, N)
        k_ = lp * np.clip(1 - B(gd, 0.05 * sc) * 1.2, 0, 1)[..., None]
        Tg = Tg * (1 - k_) + lf * k_
        if w in UPLIP:
            ul = np.clip(lp[..., 0], 0, 1) ** 1.5 * st(-2.95, -2.65, zz)
            Tg = Tg * (1 + (np.array(UPLIP[w][::-1], "f4") - 1) * ul[..., None])
            Tg = Tg * (1 + (np.array(ROSE.get(w, (1, 1, 1))[::-1], "f4") - 1) * lp)
        if w in BROW_:
            br = (
                np.clip(mk("brows") * 1.3, 0, 1) * st(0.95, 0.7, lum / np.maximum(med_, 1e-4))[..., None]
                if 0
                else np.clip(mk("brows") * 1.3, 0, 1)
                * (1 - st(0.6, 0.95, lum / np.maximum(med_, 1e-4)))[..., None]
            )
            Tg = Tg * (1 + (np.array(BROW_[w][::-1], "f4") - 1) * br)
        ln_, sh = mk("eyeliner"), mk("eyeshadow")
        zone = np.clip(
            B(np.maximum(sh, cv2.dilate(ln_[..., 0], np.ones((25, 25)))[..., None])[..., 0], 0.10 * sc) * 2.2
            - 0.15,
            0,
            1,
        )[..., None]
        dk_ = ((lum < 0.80 * med_) | (rim <= 0)).astype("f4")
        sk = ((zone[..., 0] < 0.05) & (rim > 0)).astype("f4")
        base = fill(
            np.where(sk[..., None] > 0, tg, 0), sk, sc, N, S=((2.0, 1.0), (6.0, 0.02), (16.0, 0.0001))
        )
        c_, v_ = tb["eyeshadow"]
        e_ = base * (1 - sh * v_) + c_ * sh * v_
        Tg = Tg * (1 - zone) + e_ * zone if SHADOW else Tg
        c_, v_ = tb["eyeliner"]
        v_ = v_ * (1 if SHADOW else 0.55)
        Tg = Tg * (1 - ln_ * v_) + c_ * ln_ * v_
        Tg = Tg.astype("f4")
        del lf, base, e_
    if (
        w in RELIEF
    ):  # the same on both sides (the drawing's lamp stands to one side); hue a quarter as much as brightness; it fades out over the outer cheek, where the front drawing ends: cut off there it left an upright line
        D, k_ = DF
        lt, ld = Tg.mean(2), D.mean(2)
        lo = B(lt, 0.5 * sc)
        g_ = (
            (k_ > 0.25)
            & (ear < 0.02)
            & (up < -0.1)
            & (zz > cz + 0.4)
            & (lt > 0.7 * lo)
            & (ld > 0.6 * B(ld, 0.5 * sc))
        ).astype("f4")
        q_ = np.log(np.maximum(D, 1e-4) / np.maximum(Tg, 1e-4))
        q_ = 0.25 * q_ + 0.75 * q_.mean(2, keepdims=True)
        n_, d_ = B(q_ * g_[..., None], 0.2 * sc), B(g_, 0.2 * sc)
        n_, d_ = n_ + n_[:, ::-1], (d_ + d_[:, ::-1])[..., None]
        q_ = n_ / np.maximum(d_, 0.02)
        q_ -= np.median(q_[g_ > 0], 0)
        q_ = (
            np.clip(q_, -0.4, 0.4)
            * np.clip(d_ * 1.2 - 0.1, 0, 1)
            * ((1 - st(-0.9, -0.1, up)) * (1 - st(3.6, 5.7, ax_)))[..., None]
        )
        print(
            "   light and shade put back",
            np.exp(np.percentile(q_[g_ > 0], [5, 50, 95], axis=0).mean(1)).round(2),
        )
        Tg = (Tg * np.exp(q_ * RELIEF[w])).astype("f4")
    if part(
        "paint", "eye_hue"
    ).get(
        w
    ):  # round the eyes the drawing's warm shade comes out orange: its hue goes to that of the cheek, light and dark stay
        ew = (
            np.exp(-(((ax_ - 3.6) / 2.6) ** 2) - ((zz - 4.2) / 1.7) ** 2)
            * (yy > 1)
            * sn
            * part("paint", "eye_hue")[w]
        )
        ck = sn & (ax_ > 2) & (ax_ < 5) & (np.abs(zz - 0.8) < 1)
        ch = np.median(Tg[ck > 0] / np.maximum(Tg[ck > 0].mean(1, keepdims=True), 1e-4), 0)
        l_ = Tg.mean(2, keepdims=True)
        Tg = (Tg * (1 - ew[..., None]) + l_ * ch * ew[..., None]).astype("f4")
    if w in FOREHEAD:
        Tg = (
            Tg
            * (
                1
                + FOREHEAD[w]
                * np.exp(-(((zz - 8.6) / 2.6) ** 2) - (ax_ / 3.6) ** 2)
                * (yy > 3)
                * (1 - st(-0.6, 0.6, up))
            )[..., None]
        ).astype("f4")
    if w in DIMPLE:
        x0_, z0_, r0_, k0_ = DIMPLE[w]
        w_ = (
            k0_
            * np.exp(-((ax_ - x0_) ** 2 + (zz - z0_) ** 2) / r0_**2)
            * (yy > 1)
            * sn
            * (1 - np.clip(ear * 2, 0, 1))
        )[..., None]
        g_ = (sn & (ear < 0.02)).astype("f4")
        lw_ = B(Tg * g_[..., None], 1.3 * sc) / np.maximum(B(g_, 1.3 * sc), 1e-3)[..., None]
        ls_ = B(Tg * g_[..., None], 0.12 * sc) / np.maximum(B(g_, 0.12 * sc), 1e-3)[..., None]
        Tg = (Tg * (1 - w_ + w_ * np.clip(lw_ / np.maximum(ls_, 1e-4), 1.0, 1.5))).astype(
            "f4"
        )  # a dimple drawn as shade reads as a stain on skin
    # and what the light makes of the paint there
    kl = (LD > 0.05).astype("f4") * sn
    Lt = LN / np.maximum(LD, 1e-3)[..., None]
    ml = np.median(Lt[(kl > 0) & (zz > cz) & (up < 0)], 0)
    Lf = fill(np.where(kl[..., None] > 0, np.clip(Lt, ml * 0.35, ml * 2.2), 0), kl, sc, N)
    w_ = np.clip(B(kl, 0.25 * sc) * 2 - 1, 0, 1)[..., None]
    Lb = B(np.where(kl[..., None] > 0, Lt, Lf), 0.10 * sc)
    Lt = np.clip(Lb * w_ + Lf * (1 - w_), ml * 0.35, ml * 2.2)
    u3 = st(1.0, 3.0, up)[..., None]
    l_ = Lt.mean(-1, keepdims=True) / ml.mean()
    Lt = Lt * (1 - u3) + np.clip(l_, 0.6, 1.5) * ml * u3
    nk_ = (1 - st(cz - 3.5, cz - 1.0, zz))[..., None]
    q_ = (kl > 0) & (zz < cz - 2.5) & (ax_ < 4) & (yy > -4)
    cn = np.median(Lt[q_], 0) if q_.sum() > 500 else ml
    l_ = np.clip(Lt.mean(-1, keepdims=True) / cn.mean(), 0.6, 1.6)
    Lt = (Lt * (1 - nk_) + cn * l_ * nk_).astype(
        "f4"
    )  # on neck and shoulders the light has one hue, that of the open throat: beside the shirt's edge its blue was taken for light, and the skin came out yellow
    if (
        w in NOSE
    ):  # in the creases round the nose and just outside the lips the light is measured on a pixel or two: dividing by it painted a pale ring there. The light of the open skin beside them instead; Unreal makes the crease's own shade
        g2 = ((LD > 0.35) & (np.abs(hu[..., 0]) < 0.10) & (kl > 0)).astype("f4")
        Ls = fill(np.where(g2[..., None] > 0, Lt, 0), g2, sc, N)
        z2 = nw
        if MAPS:
            rl = np.clip(
                B(cv2.dilate(lp[..., 0], np.ones((int(0.45 * sc) | 1,) * 2)), 0.12 * sc) * 1.3 - 0.15, 0, 1
            ) * (1 - np.clip(lp[..., 0] * 1.5, 0, 1))
            z2 = np.maximum(nw, rl[..., None])
        Lt = (Lt * (1 - z2) + Ls * z2).astype("f4")
    if w in ROSE:
        e_ = cv2.dilate(lp[..., 0], np.ones((int(0.12 * sc) | 1,) * 2)) - cv2.erode(
            lp[..., 0], np.ones((int(0.12 * sc) | 1,) * 2)
        )
        e_ = np.clip(B(e_, 0.04 * sc) * 1.3, 0, 1)[..., None]
        q_ = Tg / Lt
        Tg = ((q_ * (1 - e_) + B(q_.astype("f4"), 0.10 * sc) * e_) * Lt).astype(
            "f4"
        )  # no hard edge or pale rim round the lips
    if table(
        "jawline"
    )[
        w
    ]:  # along the jaw only her shape makes the edge: the drawn one and what was left of the light beside it made two or three more
        q_ = table("jawline")[w]
        l_ = np.array(q_["line"], float)
        s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(l_, axis=0), axis=1))]
        t_ = np.linspace(0, s_[-1], 200)
        d_ = (
            __import__("scipy.spatial", fromlist=["x"])
            .cKDTree(np.c_[np.interp(t_, s_, l_[:, 0]), np.interp(t_, s_, l_[:, 1])])
            .query(X[:, 1:])[0]
        )
        jl = (
            (1 - st(q_["near"] + 0.5, q_["far"] + 0.8, d_))
            * st(1.8, 3.6, np.abs(X[:, 0]))
            * (1 - st(q_["top"], q_["top"] + 1.5, X[:, 2]))
        )
        jl = (
            raster.draw(pu, tri, (N, N), jl[T].reshape(-1, 1).astype("f4"))[0][::-1].reshape(N, N)
            * sn
            * (1 - np.clip(ear * 2, 0, 1))
        )
        jl = B(jl.astype("f4"), 0.15 * sc)[..., None]
        g_ = (sn * (1 - np.clip(ear * 2, 0, 1))).astype("f4")
        sm = lambda im, s: (
            B((im * g_[..., None]).astype("f4"), s * sc) / np.maximum(B(g_, s * sc), 1e-3)[..., None]
        )
        Tg = (
            Tg * (1 - jl) + sm(Tg, 1.1) * np.clip(Tg / np.maximum(sm(Tg, 0.07), 1e-4), 0.9, 1.1) * jl
        ).astype("f4")
        Lt = (Lt * (1 - jl) + sm(Lt, 0.8) * jl).astype("f4")
    new = np.clip(
        Tg / Lt, 0, 1
    )  # on the scalp the light keeps its colour: seen edge on it is mostly guesswork (a red spot)
    if part(
        "paint", "neck_even"
    ).get(
        w
    ):  # paint brighter than white is cut off, colour by colour: on her neck that left pink and yellow patches. One hue there, its light and shade broad
        n0 = Tg / Lt
        ng = (sn & (ear < 0.02) & (zz < cz - 0.5)).astype("f4")
        nm_ = (1 - st(cz - 3.0, cz - 0.6, zz)) * (1 - np.clip(ear * 2, 0, 1))
        hq = np.median(n0[(ng > 0) & (ax_ < 5) & (yy > -3) & (zz > cz - 8)], 0)
        l_ = (n0 / hq).mean(-1)
        l_ = B((np.clip(l_, 0.7, 1.3) * ng).astype("f4"), 1.0 * sc) / np.maximum(B(ng, 1.0 * sc), 1e-3)
        l_ = np.minimum(np.clip(l_, 0.85, 1.12), 0.97 / hq.max())
        k_ = B((nm_ * sn).astype("f4"), 0.3 * sc)[..., None] * part("paint", "neck_even")[w]
        new = (new * (1 - k_) + hq * l_[..., None] * k_).astype("f4")
        print("   neck of one hue", hq.round(2))
    own_ = (sn * st(cz - 9.6, cz - 8.2, zz))[..., None]
    out = old * (1 - own_) + new * own_
    if fitnative.LIB is not None:
        out_t, nd = fitnative.distance_transfer_2d(out, sn.astype(np.uint8))
        sel = (nd > 0) & (nd < 0.12 * N)
        out[sel] = out_t[sel]
    else:
        nd, ni = _edt_fallback(~sn, return_indices=True)
        nd = (nd > 0) & (nd < 0.12 * N)
        out[nd] = out[ni[0][nd], ni[1][nd]]  # its colour runs on past the seams
    pr = pb * (1 - own_) + Tg * own_
    cv2.imwrite(fn, np.clip(SRGB(out), 0, 255).astype("u1"))
    cv2.imwrite(f"tex/{w}_face_pure.png", np.clip(SRGB(pr), 0, 255).astype("u1"))
    cv2.imwrite(
        f"tmp/fp_{w}.jpg",
        np.hstack(
            [
                cv2.resize(np.clip(SRGB(q_), 0, 255).astype("u1"), (1024, 1024), interpolation=3)
                for q_ in (pr, out)
            ]
        ),
    )
    print(
        "  chin",
        round(float(cz), 1),
        "light",
        ml.round(2),
        "drawn",
        (A > 0.7).mean().round(3),
        "clipped",
        (new.max(2)[sn] > 0.99).mean().round(3),
    )

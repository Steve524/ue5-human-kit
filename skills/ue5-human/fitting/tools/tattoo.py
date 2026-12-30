"""tattoo.py <work> <who> [look]: a drawn tattoo laid on her skin textures (tex/<who>_{body,face}_{r9,pure}.png). The place is first cleared to plain skin, fitted from the skin round it, so it can be run again; run it after facepaint.py and before the pictures. look: the result seen from behind, tmp/tattoo.jpg."""

import sys, os, numpy as np, cv2
from scipy.ndimage import distance_transform_edt as edt

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(sys.argv[1])
sys.path[:0] = [".", HERE, os.path.dirname(HERE)]
import raster, fitnative
from roster import table

WHO = sys.argv[2]
st = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
# sheet, px per cm, sole row, middle of the back view; half width and heights of the place, cm; how the cloth over it is told from skin (Lab a below this)
T_ = table(
    "tattoo"
)[
    WHO
]  # yaw: seen not from behind but with the camera this many degrees round to her right; at: how far right of her middle the place lies in that view, cm (mid is then its middle in the picture); shade: cloth told by being darker than this instead
im = cv2.imread(T_["sheet"])
S = 4
x0, x1 = int(T_["mid"] - T_["half"] * T_["px"] - 14), int(T_["mid"] + T_["half"] * T_["px"] + 14)
y0, y1 = int(T_["sole"] - T_["z"][1] * T_["px"] - 8), int(T_["sole"] - T_["z"][0] * T_["px"] + 8)
c = cv2.resize(im[y0:y1, x0:x1], None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
lab = (
    fitnative.gauss2d_aniso(fitnative.bgr_to_lab(c), 3.0)
    if fitnative.LIB is not None
    else cv2.cvtColor(cv2.GaussianBlur(c, (0, 0), 3), cv2.COLOR_BGR2LAB)
)
cloth = (
    cv2.dilate(
        (lab[..., 0] < T_["shade"] if "shade" in T_ else lab[..., 1] < T_["cloth"]).astype("u1"),
        np.ones((15, 15)),
    )
    > 0
)
f = c.astype("f4")
m = (~cloth).astype("f4")
lum = f.mean(2)
hi = cv2.morphologyEx(
    np.where(cloth, 0, lum).astype("f4"),
    cv2.MORPH_CLOSE,
    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)),
)
k = ((lum > 0.93 * hi) & ~cloth).astype("f4")
bg = (
    fitnative.smooth_field_2d(f, k, 16, eps=1e-3)
    if fitnative.LIB is not None
    else cv2.GaussianBlur(f * k[..., None], (0, 0), 16)
    / np.maximum(cv2.GaussianBlur(k, (0, 0), 16), 1e-3)[..., None]
)
ink = np.clip(f / np.maximum(bg, 1), 0.2, 1)
d = 1 - ink.mean(2)
on = (
    st(0.07, 0.18, d)
    * (st(2.0, 6.0, np.median(lab[..., 1][k > 0]) - lab[..., 1].astype("f4")) if "yaw" in T_ else 1.0)
    * (1 - (fitnative.gauss2d_aniso(cloth.astype("f4"), 2.0) if fitnative.LIB is not None else cv2.GaussianBlur(cloth.astype("f4"), (0, 0), 2)))
)
if fitnative.LIB is not None:
    n, l, s = fitnative.cc2d_with_stats((on > 0.3).astype("u1"))
else:
    n, l, s, _ = cv2.connectedComponentsWithStats((on > 0.3).astype("u1"))
keep = np.isin(l, [i for i in range(1, n) if s[i, 4] > 110])
on *= (
    fitnative.gauss2d_aniso(fitnative.morph(keep.astype("u1"), 5, 5, True).astype("f4"), 1.0)
    if fitnative.LIB is not None
    else cv2.GaussianBlur(cv2.dilate(keep.astype("u1"), np.ones((5, 5))).astype("f4"), (0, 0), 1)
)
ink = (1 - (1 - ink) * on[..., None]) ** T_["dark"]
for part in ("body", "face"):
    r = lambda q, t: np.fromfile(f"ward/posed_{WHO}_{part}_{q}.bin", t)
    V = r("v", "<f4").reshape(-1, 3).astype(float)
    T = r("t", "<i4").reshape(-1, 3)
    uv = r("uv", "<f4").reshape(-1, 3, 2)
    if part == "face":
        q = r("m", "<i4") == 8
        T, uv = T[q], uv[q]
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    s_ = np.sign(((V[T].mean(1) - V.mean(0)) * n).sum())
    VN = np.zeros_like(V)
    [np.add.at(VN, T[:, i], n * s_) for i in range(3)]
    _, iv = np.unique(np.round(V, 2), axis=0, return_inverse=True)
    iv = iv.ravel()
    a = np.zeros((iv.max() + 1, 3))
    np.add.at(a, iv, VN)
    VN = a[iv]
    VN /= np.maximum(np.linalg.norm(VN, axis=1, keepdims=True), 1e-9)
    if "yaw" in T_:
        a_ = np.radians(T_["yaw"])
        V, VN = V.copy(), VN.copy()
        V[:, 0] = T_["at"] - V @ [np.cos(a_), np.sin(a_), 0]
        VN[:, 1] = -VN @ [
            -np.sin(a_),
            np.cos(a_),
            0,
        ]  # turned so that this view stands where the back view would
    for kind in ("r9", "pure"):
        fn = f"tex/{WHO}_{part}_{kind}.png"
        t = cv2.imread(fn)
        N = len(t)
        u = uv.reshape(-1, 2) % 1.0
        o, sn = raster.draw(
            np.c_[u[:, 0] * N, (1 - u[:, 1]) * N],
            np.arange(len(u)).reshape(-1, 3),
            (N, N),
            np.c_[V[T].reshape(-1, 3), VN[T].reshape(-1, 3)[:, 1]].astype("f4"),
        )
        o, sn = o[::-1], sn[::-1]
        if fitnative.LIB is not None:
            o, _ = fitnative.distance_transfer_2d(o, sn.astype("u1"))
        else:
            i = edt(~sn, return_indices=True)[1]
            o = o[i[0], i[1]]
        x, z, b = (
            o[..., 0],
            o[..., 2],
            (st(0.35, 0.6, -o[..., 3]) if "yaw" in T_ else st(0.15, 0.5, -o[..., 3])),
        )
        xe = lambda e: (
            np.clip((T_["half"] + e - np.abs(x)) / 1.5, 0, 1)
            * np.clip((z - T_["z"][0] - (-e)) / 1.5, 0, 1)
            * np.clip((T_["z"][1] + e - z) / 1.5, 0, 1)
            * (b > 0)
        )
        w = xe(0) * b
        ring = (xe(4.0) > 0.99) & (xe(0.5) <= 0) & (b > 0.6) & sn
        if not (w > 0.5).any() or ring.sum() < 500:
            continue
        L = t.astype("f4")
        e_ = (0.0 if "yaw" in T_ else 1.0) * (
            st(110, 114, z)
            * (1 - st(134, 138, z))
            * (1 - st(12.5, 15, np.abs(x)))
            * st(0.2, 0.5, np.abs(o[..., 3]))
        )[..., None]
        k_ = sn.astype("f4")
        L = L * (1 - e_) + e_ * (
            fitnative.smooth_field_2d(L, k_, N * 0.013, eps=1e-3)
            if fitnative.LIB is not None
            else cv2.GaussianBlur(L * k_[..., None], (0, 0), N * 0.013)
            / np.maximum(cv2.GaussianBlur(k_, (0, 0), N * 0.013), 1e-3)[..., None]
        )  # chest and shoulder blades: the drawings' patches met there in lines
        B = lambda x, z: np.stack(
            [x * 0 + 1, np.abs(x), x * x, z - 127, (z - 127) ** 2, np.abs(x) * (z - 127)], -1
        )
        j = np.nonzero(ring)
        j = tuple(q[:: max(len(q) // 60000, 1)] for q in j)
        co = (
            fitnative.lstsq(B(x[j], z[j]), L[j])
            if fitnative.LIB is not None
            else np.linalg.lstsq(B(x[j], z[j]), L[j], rcond=None)[0]
        )
        p = np.nonzero(w > 0)
        base = B(x[p], z[p]) @ co
        base = np.clip(base, np.percentile(L[j], 3, axis=0), np.percentile(L[j], 97, axis=0)) * (
            1 + np.random.default_rng(2).normal(0, 0.012, (len(p[0]), 1))
        )
        # x to the right in her back view is her own right: the picture's right edge is x<0 or x>0 as the camera behind her sees it
        mx = ((T_["mid"] - x[p] * T_["px"] - x0) * S).astype("f4")
        my = ((T_["sole"] - z[p] * T_["px"] - y0) * S).astype("f4")
        g = np.concatenate(
            [
                cv2.remap(
                    ink.astype("f4"),
                    a_[:, None],
                    b_[:, None],
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(1, 1, 1),
                ).reshape(-1, 3)
                for a_, b_ in zip(
                    np.array_split(mx, len(mx) // 30000 + 1), np.array_split(my, len(my) // 30000 + 1)
                )
            ]
        )
        L[p] = L[p] * (1 - w[p][:, None]) + base * g * w[p][:, None]
        cv2.imwrite(fn, np.clip(L, 0, 255).astype("u1"))
        print("tattoo on", part, kind, len(p[0]))
if "look" in sys.argv:
    cv2.imwrite("tmp/tattoo.jpg", np.hstack([c, np.clip(ink * (150, 190, 225), 0, 255).astype("u1")]))

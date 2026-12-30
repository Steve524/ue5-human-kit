"""outline and ears of her bald head, drawn (refs/bald) against model (shots/port, no hair)"""

import sys, os, json, cv2, numpy as np

sys.path.insert(0, ".")
import lm

sys.path.append(".")
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from roster import table
import fitnative

W = sys.argv[1]
way = 1 if table("faces_left")[W] else -1
IM = cv2.imread(f"refs/bald/{W}_face.png")
B_ = np.load(f"refs/{W}_lm.npz")
E = table("edges_hair")[W]
out = []
s = None


def pap(im):
    if fitnative.LIB is not None:
        L = fitnative.bgr_to_lab(im)
        b = np.median(L[:12].reshape(-1, 3), 0)
        m = fitnative.lab_diff_mask(fitnative.gauss2d_aniso(L, 1.0), b, 0.7, 1.6, 1.6, 20.0)
        return fitnative.morph_open(m, 5, 5)
    L = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype("f4")
    b = np.median(L[:12].reshape(-1, 3), 0)
    d = np.abs(cv2.GaussianBlur(L, (0, 0), 1) - b)
    return cv2.morphologyEx(
        ((d[..., 0] * 0.7 + d[..., 1] * 1.6 + d[..., 2] * 1.6) > 20).astype("u1"),
        cv2.MORPH_OPEN,
        np.ones((5, 5)),
    )


for i, v in enumerate(("front", "three", "side")):
    im = cv2.imread(f"shots/bald_{W}_{v}.png")
    r = lm.find(im) if v != "side" else None
    if v != "side":
        A = r[0][:468, :2]
        A0 = A if v == "front" else A0
        B = B_[v][:468, :2]
        ca, cb = A.mean(0), B.mean(0)
        k = np.sqrt(((A - ca) ** 2).sum() / ((B - cb) ** 2).sum())
        s = s or k
        M = np.float32([[k, 0, ca[0] - k * cb[0]], [0, k, ca[1] - k * cb[1]]])
    else:
        a = pap(IM[:, E[2] :])
        b = pap(im)
        best = (1e9,)
        ed = lambda m: np.where(
            m.any(1),
            (m.shape[1] - 1 - np.argmax(m[:, ::-1] > 0, 1)) if way == -1 else np.argmax(m > 0, 1),
            np.nan,
        ).astype(float)
        eb = ed(b)
        ea = ed(a)
        ry = np.arange(int(A0[168, 1]), int(A0[152, 1]) - 6)
        if fitnative.LIB is not None:
            s_vals = s * np.linspace(0.97, 1.03, 7)
            ty_offs = np.arange(-260, 261, 2, dtype=np.float64)
            best = fitnative.profile_align(ea, eb, ry, s_vals, ty_offs, ty_base=0.0, min_frac=0.9, sign_mode=1)
        else:
            for q in s * np.linspace(0.97, 1.03, 7):
                for ty in range(-260, 261, 2):
                    y = (ry - ty) / q
                    f = np.interp(y, np.arange(len(ea)), ea) * q - eb[ry]
                    g = np.isfinite(f)
                    if g.mean() < 0.9:
                        continue
                    tx = -np.median(f[g])
                    c = np.abs(f[g] + tx).mean()
                    if c < best[0]:
                        best = (c, q, tx, ty)
        c, q, tx, ty = best
        print(W, "side err px", round(c, 1), "scale", round(q / s, 3))
        M = np.float32([[q, 0, tx - q * 0 - q * E[2] + q * E[2] - 0], [0, q, ty]])
        IMs = IM[:, E[2] :]
    D = cv2.warpAffine(
        IM if v != "side" else IMs, M, (1200, 1200), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    (
        cv2.imwrite(
            f"hd/{W}_baldfront.png",
            cv2.warpAffine(
                IM[:, : E[1] - 4], M, (1200, 1200), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
            ),
        )
        if v == "front"
        else None
    )
    D2 = D.copy()
    c_ = cv2.findContours(pap(im), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    D2[
        cv2.dilate((cv2.Canny(cv2.GaussianBlur(im, (0, 0), 1.5), 25, 60) > 0).astype("u1"), np.ones((2, 2)))
        > 0
    ] = (0, 190, 0)
    cv2.drawContours(D2, c_, -1, (255, 0, 0), 2)
    out.append(D2)
cv2.imwrite(f"hd/{W}_baldcmp.jpg", np.hstack(out))
m = im.copy()
d = D.copy()
for q in (d, m):
    for k in range(0, 1200, 50):
        cv2.line(q, (k, 0), (k, 1200), (0, 0, 0) if k % 100 else (0, 0, 255), 1)
        cv2.line(q, (0, k), (1200, k), (0, 0, 0) if k % 100 else (0, 0, 255), 1)
    for k in range(300, 900, 100):
        cv2.putText(q, str(k), (k + 2, 315), 0, 0.55, (0, 0, 255), 2)
        cv2.putText(q, str(k), (302, k - 3), 0, 0.55, (0, 0, 255), 2)
cv2.imwrite(f"hd/{W}_ear.jpg", np.hstack([d[300:800, 300:900], m[300:800, 300:900]]))
np.save(f"hd/{W}_baldM.npy", np.array([M, np.float32([[E[2], 0, s]] * 2)], dtype=object), allow_pickle=True)
cv2.imwrite(f"hd/{W}_baldside.png", D)

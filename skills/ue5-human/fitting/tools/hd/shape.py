"""hd/shape.py <who> <before.bin> [after.bin]: the lower face as grey mesh, before and after a change of shape, beside the bald portraits and under their outlines (red): front, three-quarter, side. Takes 20 seconds; look here before the skin is painted again. Needs shots/port_<who>_*.png without hair and tmp/lev_<who>.npz. Writes shots/jaw_<who>.jpg."""

import numpy as np, cv2, json, sys, os

sys.path[:0] = [".", ".", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import lm, fitnative
from roster import table

w = sys.argv[1]
fs = sys.argv[2:]
fs = fs + [f"ward/posed_{w}_face_v.bin"] * (len(fs) < 2)
T = np.fromfile(f"ward/posed_{w}_face_t.bin", "<i4").reshape(-1, 3)[
    np.fromfile(f"ward/posed_{w}_face_m.bin", "<i4") == 8
]
fw = json.load(open("./posture.json"))[w]["fwd"]
E = table("edges_bald")[w]
VW = json.load(open(f"views_{w}.json"))
zt = json.load(open(f"fit_{w}.json"))["handles"]["64"][2] - 1
S = 1200


def cam(yaw, pitch, at):
    a, p = np.radians([yaw, pitch])
    e = np.array(at) + 300 * np.array([np.sin(a) * np.cos(p), np.cos(a) * np.cos(p), np.sin(p)])
    f = (np.array(at) - e) / 300
    r = np.cross([0, 0, 1.0], f)
    r /= np.linalg.norm(r)
    u = np.cross(f, r)
    k = S / 2 / np.tan(np.radians(3.75))
    return lambda q: (
        np.c_[S / 2 + (q - e) @ r * k / ((q - e) @ f), S / 2 - (q - e) @ u * k / ((q - e) @ f)],
        (q - e) @ f,
        f,
    )


s = cv2.imread(f"refs/bald/{w}_face.png")
rows = []
for v, yaw, pit, x in (
    ("front", VW["front"][0], min(VW["front"][1], 4), E[:2]),
    ("three", *VW["three"], E[1:3]),
    ("side", *VW["side"], None),
):
    if x:
        d = s[:, x[0] : x[1]]
        r = cv2.resize(cv2.imread(f"shots/port_{w}_{v}.png"), (S, S))
        a, b = (lm.find(i)[0][:468, :2] for i in (d, r))
        i = [33, 133, 362, 263, 2, 61, 291, 152]
        A = cv2.estimateAffinePartial2D(a[i], b[i], method=cv2.LMEDS)[0]
    else:
        d = cv2.imread(f"refs/bald/{w}_face.png")[:, E[2] : E[3]]
        A = np.load(f"tmp/lev_{w}.npz")["A"] * 1.2
    d = cv2.warpAffine(d, A, (S, S), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if fitnative.LIB is not None:
        m = (
            np.abs(fitnative.gauss2d_aniso(d.astype("f4"), 2.0) - np.median(d[:30].reshape(-1, 3), 0)).sum(2) > 45
        ).astype("u1")
    else:
        m = (
            np.abs(cv2.GaussianBlur(d, (0, 0), 2).astype(int) - np.median(d[:30].reshape(-1, 3), 0)).sum(2) > 45
        ).astype("u1")
    cs = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    row = [d]
    for f in fs:
        X = np.fromfile(f, "<f4").reshape(-1, 3).astype(float)
        g = cam(yaw, pit, (0, (0 if v == "side" else 1) + fw, zt))
        p, z, fd = g(X)
        n = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
        n /= np.linalg.norm(n, axis=1)[:, None] + 1e-9
        c = X[T].mean(1)
        q = (np.abs(c[:, 0]) > 4) & (c[:, 2] > 148) & (c[:, 1] > 4)
        n *= np.sign(np.median(n[q, 0] * c[q, 0]))
        im = np.full((S, S, 3), 245, "u1")
        ok = np.nonzero(n @ fd < 0.25)[0]
        for i in ok[np.argsort(-z[T[ok]].mean(1))]:
            l = 45 + 200 * max(0, 0.5 + 0.5 * float(n[i] @ (np.array([0.0, 0.35, 0.9]) - 0.25 * fd)) / 1.1)
            cv2.fillConvexPoly(im, (p[T[i]] * 8).astype("i4"), (l, l, l), cv2.LINE_AA, 3)
        cv2.drawContours(im, cs, -1, (30, 30, 230), 2)
        row.append(im)
    y0, x0 = (560, 300) if v == "front" else (540, 350) if v == "three" else (560, 430)
    rows.append(np.hstack([i[y0 : y0 + 360, x0 : x0 + 600] for i in row]))
cv2.imwrite(f"shots/jaw_{w}.jpg", np.vstack(rows))

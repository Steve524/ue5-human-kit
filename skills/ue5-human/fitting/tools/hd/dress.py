"""dress.py <who> <nn> [sheet]: outline of the dressed figure in Unreal against the outfit's own drawing, both by whole height: width of each run (cm) at each height, front, side, back"""

import cv2, sys, numpy as np

W, nn = sys.argv[1:3]
sys.path.append(".")
from roster import person

d = cv2.imread(person(W)["drawings"] + ("/body.png" if nn == "01" else f"/outfits/{nn}.png"))
Q = d.shape[1] // 4
H = float(sys.argv[3]) if len(sys.argv) > 3 else 174.5
LOWZ = float(sys.argv[4]) if len(sys.argv) > 4 else -4.2


def rows(im, thr):
    b = np.median(np.r_[im[:6].reshape(-1, 3), im[:, :3].reshape(-1, 3)], 0)
    m = (np.abs(im.astype(int) - b).max(2) > thr).astype("u1")
    n, l, s, _ = cv2.connectedComponentsWithStats(m)
    k = 1 + int(s[1:, 4].argmax())
    m = l == k
    y = np.nonzero(m.any(1))[0]
    pc = (y[-1] - y[0]) / H
    return m, y[-1], pc


def runs(r):
    e = np.flatnonzero(np.diff(np.r_[0, r.astype(int), 0]))
    return [(a, b) for a, b in zip(e[::2], e[1::2]) if b - a > 4]


big = cv2.resize(d, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
for i, v in ((0, "front"), (2, "side"), (3, "back")):
    A = rows(big[:, i * Q * 3 : (i + 1) * Q * 3], 34)
    o = cv2.imread(f"shots/o{nn}_{W}_{v}.png")
    B = rows(o, 20)
    print(v, "px/cm", round(A[2], 2), round(B[2], 2))
    for z in list(range(60, 152, 4)):
        t = []
        for m, y1, pc in (A, B):
            r = runs(m[int(y1 - (z - LOWZ) * pc)])
            t.append([round((b - a) / pc, 1) for a, b in r])
        print(f"  {z:4d} drawn {t[0]}  ours {t[1]}")

"""fitbody.py <who..> [write]: her standing body (ward/posed_*) without arms against the front and side drawing of outfit 01; what is missing or too much, cm by height -> added to posture.json (leg=[z,outside,inside,fore,aft], and the trunk tables)"""

import sys, os, json, numpy as np, cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(".")
from roster import table
import fitnative

PJ = "./posture.json"
W = [a for a in sys.argv[1:] if a != "write"]
J = json.load(open(PJ))
import runpy

Zs = np.arange(4, 134, 1.0)
OUT = {}
for who in W:
    sys.argv = ["w", ".", who]
    g = runpy.run_path("wardrobe.py")
    P, ARM, LEG, T = g["P"], g["ARM"], g["LEG"], g["T"]
    k = g["scale"](1)
    M = {}
    for v in ("front", "side", "back"):
        c = cv2.imread(f"ward/{who}_00_{v}_c.png", 0)
        m = np.isin(c, (2, 4))
        n, l, s, _ = cv2.connectedComponentsWithStats(m.astype("u1"))
        m = np.isin(l, [i for i in range(1, n) if s[i, 4] > 0.03 * m.sum()])
        ya = np.nonzero(m.sum(1) > 4)[0][-1]
        M[v] = (m, ya, cv2.morphologyEx((c == 1).astype("u1"), cv2.MORPH_OPEN, np.ones((5, 5))) > 0)

    def runs(r):
        d = np.diff(np.r_[0, r.astype(int), 0])
        return [(a / k, b / k) for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]) if b - a > 6]

    body = ARM < 0.3
    R = np.full((len(Zs), 7), np.nan)
    my = np.full((len(Zs), 2), np.nan)
    dy = my.copy()
    for i, z in enumerate(Zs):
        s = body & (np.abs(P[:, 2] - z) < 0.7)
        x = np.abs(P[s][:, 0])
        if s.sum() < 8:
            continue
        mo = x.max()
        mi = x.min() if z < 70 else 0
        for v in ("front", "back"):
            m, ya, _ = M[v]
            r = runs(m[int(ya - z * k)])
            cx = (
                np.median(
                    [
                        np.mean(np.nonzero(m[int(ya - q * k)])[0])
                        for q in range(112, 134, 3)
                        if m[int(ya - q * k)].any()
                    ]
                )
                / k
            )
            r = [(a - cx, b - cx) for a, b in r]
            two = [t for t in r if 4 < abs((t[0] + t[1]) / 2) < 13 and 8 < t[1] - t[0] < 40]
            if z < 76 or len(two) == 2:
                q = (
                    two
                    if len(two) == 2
                    else [t for t in r if abs((t[0] + t[1]) / 2) < 4 and t[1] - t[0] < 46]
                )
                if len(q) == 2:
                    a = (q[1][1] - q[0][0]) / 2
                    b = (q[1][0] - q[0][1]) / 2
                    R[i, 0 if v == "front" else 1] = a - mo
                    R[i, 2 if v == "front" else 3] = b - mi
                elif len(q) == 1:
                    R[i, 0 if v == "front" else 1] = (q[0][1] - q[0][0]) / 2 - mo
            else:
                q = [t for t in r if t[0] < -8 and t[1] > 8]
                if (
                    table("arms_touch")[who] and z > 100 and len(r) < 3
                ):  # her arms touch her trunk: the edge of her top is the edge of her
                    t_ = np.nonzero(cv2.imread(f"ward/{who}_00_{v}_c.png", 0)[int(ya - z * k)] == 4)[0]
                    if len(t_) > 12 * k:
                        R[i, 0 if v == "front" else 1] = (t_[-1] - t_[0]) / 2 / k - mo
                elif q and len(r) >= 3:
                    a = (q[0][1] - q[0][0]) / 2
                    R[i, 0 if v == "front" else 1] = a - mo
        m, ya, h = M["side"]
        r = runs(m[int(ya - z * k)])
        my[i] = P[s][:, 1].min(), P[s][:, 1].max()
        if r:
            a, b = min(t[0] for t in r), max(t[1] for t in r)
            a, b = (a, b) if not table("faces_left")[who] else (-b, -a)
            dy[i] = a, b
            hy = h[int(ya - z * k)]
        if r and hy.sum() > 8:
            dy[i, 0] = np.nan  # hair over her back
    ok = (Zs > 12) & (Zs < 100)
    off = np.nanmedian((dy - my)[ok])
    d = dy - off - my
    R[:, 4] = d[:, 1]
    R[:, 5] = d[:, 0]
    def _smooth(arr):
        if fitnative.LIB is not None:
            return fitnative.gauss1d(fitnative.median1d(arr, 3), 1.0)
        from scipy.ndimage import gaussian_filter1d as g1, median_filter as mf

        return g1(mf(arr, 3), 1.0)

    fl = lambda q: (
        lambda k_: (
            _smooth(np.interp(Zs, Zs[k_], np.clip(q[k_], -4, 4)))
            if k_.sum() > 5
            else np.zeros(len(Zs))
        )
    )(np.isfinite(q) & (np.abs(np.nan_to_num(q)) < table("body_far")[who]))
    loose = table("loose_waist")[who] * ((Zs > 74) & (Zs < 96))
    R[:, :2] -= loose[:, None]
    R[:, 4] -= loose
    R[:, 5] += loose
    o = fl(np.nanmean(R[:, :2], 1))
    inn = fl(np.nanmean(R[:, 2:4], 1))
    fr = fl(R[:, 4])
    bk = fl(R[:, 5])
    OUT[who] = dict(o=o, inn=inn, fr=fr, bk=bk)
    [print("   raw", z, R[int(z - 4), :2].round(1)) for z in range(100, 133, 3)]
    print(
        "==",
        who,
        "px/cm",
        round(k, 2),
        "\n   z    out   in   fore  aft (drawn minus hers: wider +, inside edge further out +, forwards +)",
    )
    for z in range(8, 134, 4):
        i = int(z - 4)
        print(f"{z:4d} " + " ".join(f"{q[i]:6.1f}" for q in (o, inn, fr, bk)))
np.save("tmp/fitbody.npy", OUT, allow_pickle=True)

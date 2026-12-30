"""trim.py <work> <who..> [write]: her dressed photographs (shots/o01_*) against the full-length sheet, both by her whole height: half width of the trunk and hips, front and back of the trunk, thickness of the arms; the difference goes into posture.json (wide, leg, front, back, armz)."""

import sys, os, json, numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from roster import table
import fitnative


def _gm(arr, med_k, sigma):
    if fitnative.LIB is not None:
        return fitnative.gauss1d(fitnative.median1d(arr, med_k), sigma)
    from scipy.ndimage import gaussian_filter1d as g1, median_filter as mf

    return g1(mf(arr, med_k), sigma)
os.chdir(sys.argv[1])
PJ = HERE + "/posture.json"
J = json.load(open(PJ))
wr = "write" in sys.argv
S = 7.51


def figs(im):
    bg = np.median(im[:15].reshape(-1, 3), 0)
    a = (np.abs(im.astype(int) - bg).sum(2) > 70).astype("u1")
    a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((5, 5)))
    k, L, Q, _ = cv2.connectedComponentsWithStats(a)
    c = sorted([i for i in range(1, k) if Q[i, 3] > 0.6 * im.shape[0]], key=lambda i: Q[i, 0])
    return [((L == i)[Q[i, 1] : Q[i, 1] + Q[i, 3], Q[i, 0] : Q[i, 0] + Q[i, 2]], Q[i, 1]) for i in c]


runs = lambda r: (lambda d: list(zip(np.where(d == 1)[0], np.where(d == -1)[0])))(
    np.diff(np.r_[0, r.astype(int), 0])
)


def feet(m):  # the drawn shadow on the floor is not her
    return m


for w in [a for a in sys.argv[2:] if a != "write"]:
    A = figs(cv2.imread(f"refs/{w}_body.png"))
    D = {v: A[i][0] for i, v in ((0, "front"), (2, "side"), (3, "back"))}
    U = {}
    top = {}
    for v in D:
        im = cv2.imread(f"shots/o01_{w}_{v}.png")
        c_ = max((im.shape[0] - im.shape[1] * 65 // 36) // 2, 0)
        im = im[c_ : im.shape[0] - c_]
        q = figs(
            cv2.resize(
                im,
                (im.shape[1] * 1300 // im.shape[0], 1300),
                interpolation=cv2.INTER_AREA,
            )
        )[0]
        U[v], top[v] = q
    H = len(U["front"])
    Z = np.arange(68, 120, 1.0)
    o = []
    arms = []
    sd = []
    for z in Z:
        t = (84 + (650 - top["front"]) / S - z) * S / H
        e = []
        g = []
        for v in ("front", "back"):
            r = []
            for m in (D[v], U[v]):
                h = len(m)
                c = np.median(np.where(m[int(0.03 * h) : int(0.12 * h)])[1]) / h * 100
                q = [(a / h * 100, b / h * 100) for a, b in runs(m[int(t * h)]) if b - a > 0.008 * h]
                tr = [x for x in q if x[0] - c < 4 and x[1] - c > -4 and abs((x[0] + x[1]) / 2 - c) < 8]
                r.append(
                    (
                        max(x[1] for x in tr) - min(x[0] for x in tr) if tr else np.nan,
                        len([x for x in q if abs((x[0] + x[1]) / 2 - c) > 9]),
                        [x[1] - x[0] for x in q if abs((x[0] + x[1]) / 2 - c) > 9],
                    )
                )
            sep = r[0][1] == r[1][1] == 2
            e.append((r[0][0] - r[1][0]) / 2 * H / S / 100 if sep else np.nan)
            if sep and z > 100:
                arms.append(np.mean(r[0][2]) / np.mean(r[1][2]))
        o.append(np.nanmean(e) if np.isfinite(e).any() else np.nan)
        q = []
        for m in (D["side"], U["side"]):
            h = len(m)
            x = np.where(m[int(t * h)])[0]
            q += [x.min() / h * H / S, x.max() / h * H / S]
        sd.append(q)
    o = np.array(o)
    sd = np.array(sd)
    k = np.isfinite(o) & (np.abs(o) < 3.5)
    O = _gm(np.interp(Z, Z[k], o[k]), 5, 2.0)
    O = np.minimum(O, 0.8)
    O *= np.clip((Z - Z[k].min() + 4) / 4, 0, 1) * np.clip((Z[k].max() + 4 - Z) / 4, 0, 1)
    mid = lambda a: (a[:, 0] + a[:, 1]) / 2
    s = (Z > 84) & (Z < 118)
    off = np.median((mid(sd[:, :2]) - mid(sd[:, 2:]))[s])
    lo = sd[:, 0] - off - sd[:, 2]
    hi = sd[:, 1] - off - sd[:, 3]
    sg = -1 if table("faces_left")[w] else 1
    fore, back = (hi, lo) if sg > 0 else (-lo, -hi)
    f_ = lambda q: _gm(np.clip(q, -2, 2), 5, 2.0)
    fore = f_(fore) * np.clip((Z - 86) / 5, 0, 1)
    back = f_(back) * np.clip((Z - 72) / 5, 0, 1)
    ar = float(np.median(arms)) if arms else 1.0
    print("==", w, "arms drawn/ours", round(ar, 2), " z: half width, front, back (cm, + wider / forwards)")
    print(
        "  ".join(f"{int(z)}:{a:.1f},{b:.1f},{c:.1f}" for z, a, b, c in zip(Z, O, fore, back) if z % 4 == 0)
    )
    if wr:
        q = J[w]
        add = lambda key, F, cl=1.6: q.__setitem__(
            key,
            [
                [z, round(v + float(np.interp(z, Z, np.clip(F, -cl, cl), left=0, right=0)), 2)]
                for z, v in q[key]
            ],
        )
        grid = sorted({z for z, _ in q["wide"]} | {float(z) for z in range(68, 122, 2)})
        old = q["wide"]
        q["wide"] = [[z, float(np.interp(z, [a for a, _ in old], [b for _, b in old]))] for z in grid]
        add("wide", O * 0.9)
        if table("sides_clear")[w]:
            add("front", fore * 0.8)
            add(
                "back", back * 0.8 * np.clip((Z - 90) / 8, 0, 1)
            )  # the seat stays as asked for; the other two's sides are hidden by hair and loose cloth
        q["armz"] = round(float(q.get("armz", 1) * np.clip(1 + (ar - 1) * 1.1, 0.8, 1.15)), 3)
        print("   armz", q["armz"])
if wr:
    json.dump(J, open(PJ, "w"), indent=0)

"""edges.py <who> [write]: from hd/<who>_out.json (sil2.py) how far every edge stands off the drawing, cm, height by height: trunk half width and depth, arms, legs. Left and right are averaged, so a drawn figure standing a little askew does not count.
write: carries the trunk's differences into posture.json (one damped step; dump again after it)."""

import json, sys, numpy as np

W = sys.argv[1]
O = json.load(open(f"hd/{W}_out.json"))
M = "posture.json"


def parts(r):  # trunk or legs, arms: runs sorted from left to right
    r = [q for q in r if q[1] - q[0] > 1.2]
    return r


def fb(v):
    R = {}
    for z, a, b in O[v]:
        a, b = parts(a), parts(b)
        if len(a) != len(b) or not a:
            continue
        n = len(a)
        if n == 1:
            R[z] = dict(half=((a[0][1] - a[0][0]) - (b[0][1] - b[0][0])) / 2)
            continue
        mid = lambda r: (r[0][0] + r[-1][1]) / 2 if n in (2, 4) else (r[n // 2][0] + r[n // 2][1]) / 2
        c, d = mid(a), mid(b)
        o_ = lambda r, m, i, j: ((m - r[i][j]) + (r[n - 1 - i][1 - j] - m)) / 2  # distance from the middle, both sides
        e = {}
        if n == 3:
            e["half"] = o_(a, c, 1, 0) - o_(b, d, 1, 0)
            e["arm_out"] = o_(a, c, 0, 0) - o_(b, d, 0, 0)
            e["arm_in"] = o_(a, c, 0, 1) - o_(b, d, 0, 1)
        if n == 2:
            e["leg_out"] = o_(a, c, 0, 0) - o_(b, d, 0, 0)
            e["leg_in"] = o_(a, c, 0, 1) - o_(b, d, 0, 1)
        if n == 4:
            e["arm_out"] = o_(a, c, 0, 0) - o_(b, d, 0, 0)
            e["arm_in"] = o_(a, c, 0, 1) - o_(b, d, 0, 1)
            e["leg_out"] = o_(a, c, 1, 0) - o_(b, d, 1, 0)
            e["leg_in"] = o_(a, c, 1, 1) - o_(b, d, 1, 1)
        R[z] = e
    return R


F, B = fb("front"), fb("back")
S = {}
for z, a, b in O["side"]:
    if a and b:
        S[z] = dict(back=a[0][0] - b[0][0], front=a[-1][1] - b[-1][1])
for k in (
    "back",
    "front",
):  # one or two rows that jump away from their neighbours are a mark on the drawing, not her outline
    z_ = sorted(S)
    v = np.array([S[z][k] for z in z_])
    for i, z in enumerate(z_):
        if abs(v[i] - np.median(v[max(i - 4, 0) : i + 5])) > 0.9 and 70 < z < 130:
            del S[z][k]
T = {}
for z in range(8, 152, 2):
    e = {}
    for k in ("half", "arm_out", "arm_in", "leg_out", "leg_in"):
        q = [R[z][k] for R in (F, B) if z in R and k in R[z]]
        if q:
            e[k] = float(np.mean(q))
    e.update(S.get(z, {}))
    T[z] = e
for k in ("half", "back", "front", "arm_out", "arm_in", "leg_out", "leg_in"):
    q = np.array([(z, T[z][k]) for z in T if k in T[z]])
    lim = {"arm_out": (86, 150), "arm_in": (86, 150)}.get(k, (12, 142))
    q = q[(q[:, 0] >= lim[0]) & (q[:, 0] <= lim[1])]
    if len(q):
        bad = q[np.abs(q[:, 1]) > 0.5]
        print(
            f"{k:8s} mean {np.abs(q[:, 1]).mean():.2f} most {np.abs(q[:, 1]).max():.2f}  over .5 cm:",
            " ".join(f"{int(z)}:{v:+.1f}" for z, v in bad),
        )
if "write" in sys.argv:
    from scipy.ndimage import gaussian_filter1d

    J = json.load(open(M))
    p = J[W]
    for t, ks in (("wide", ("half", "leg_out")), ("back", ("back",)), ("front", ("front",))):
        zs = np.array([r[0] for r in p[t]])
        d = np.array([next((T[int(z)][k] for k in ks if int(z) in T and k in T[int(z)]), np.nan) for z in zs])
        ok = ~np.isnan(d)
        d = np.interp(zs, zs[ok], d[ok])
        if t == "wide":
            for i, z in enumerate(zs):  # beneath the crotch the legs move whole: middle of the leg
                e = T.get(int(z), {})
                d[i] = (e["leg_out"] + e["leg_in"]) / 2 if "leg_out" in e and "leg_in" in e else d[i]
            d[(zs > 116)] = 0  # the arms hide the trunk's side above the armpit
        d *= np.interp(zs, [12, 18, 140, 146], [0, 1, 1, 0])
        d = gaussian_filter1d(np.clip(d, -1.5, 1.5), 0.8)
        p[t] = [[z, round(v + 0.85 * x, 2)] for (z, v), x in zip(p[t], d)]
    json.dump(J, open(M, "w"))
    print("posture.json written")

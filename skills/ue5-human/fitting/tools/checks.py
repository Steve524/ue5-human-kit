"""checks.py <work folder> <who> [body_v.bin | folder of textures]: faults the user had to point out once, looked for before anything is shown or reviewed. One line each, FAIL or ok; exit code 1 if any fails.
A new check must fail on the version they marked and pass on the corrected one. Shapes only: read after a shape dump (ward/posed_<who>_body_v.bin) and hd/sil2.py."""

from roster import table
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fitnative


def g1(arr, s):
    if fitnative.LIB is not None:
        return fitnative.gauss1d(arr, s)
    from scipy.ndimage import gaussian_filter1d

    return gaussian_filter1d(arr, s)


sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from roster import table

H, WHO = sys.argv[1], sys.argv[2]
TEX = f"{H}/tex"
if len(sys.argv) > 3 and os.path.isdir(sys.argv[3]):
    TEX = sys.argv.pop(3)
V = (
    np.fromfile(sys.argv[3] if len(sys.argv) > 3 else f"{H}/ward/posed_{WHO}_body_v.bin", "<f4")
    .reshape(-1, 3)
    .astype(float)
)
bad = []
RAW = f"{H}/ward/raw_{WHO}_body_v.bin"
A = np.fromfile(RAW, "<f4").reshape(-1, 3).astype(float) if os.path.exists(RAW) else V
CR = min(
    z for z in np.arange(50, 95, 0.5) if (abs(A[abs(A[:, 2] - z) < 0.6, 0]) < 0.3).any()
)  # crotch: where her own legs meet
at_ = lambda a, b, n=8: np.linspace(CR * a, CR * b, n)  # heights as shares of it, so they fit any stature


def report(name, worst, limit, where, unit="cm"):
    f = bool(worst > limit)
    bad.extend([name] * int(f))
    print(
        "FAIL" if f else "ok  " if np.isfinite(worst) else "--  ",
        f"{name}: {worst:.2f} {unit} (allowed {limit}) {where}",
    )


def hull_gap(x, d):
    """how far a curve falls below the straight line over its own high points"""
    h = []
    for q in zip(x, d):
        while (
            len(h) > 1
            and (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0]) >= 0
        ):
            h.pop()
        h.append(q)
    h = np.array(h)
    return np.interp(x, h[:, 0], h[:, 1]) - d


# 1 seat: from its fullest point out to the hip one round curve, no hollow
worst, at = 0, ""
for z in at_(1.18, 1.28):
    s = V[(abs(V[:, 2] - z) < 0.9) & (V[:, 1] < 6) & (abs(V[:, 0]) < 23)]
    x = np.arange(3, 17.1, 0.7)
    d = np.array(
        [
            -s[abs(abs(s[:, 0]) - q) < 0.8, 1].min() if (abs(abs(s[:, 0]) - q) < 0.8).any() else np.nan
            for q in x
        ]
    )
    k = np.isfinite(d)
    g = hull_gap(x[k], d[k])
    if g.max() > worst:
        worst = g.max()
        at = f"at height {z:.0f}, {x[k][g.argmax()]:.0f} cm from the middle"
report("hollow at the outside of the seat", worst, 1.2, at)
# below the seat the thighs round in towards the middle: no pad or ledge between them
worst, at = 0, ""
for z in at_(0.955, 1.06):
    s = V[(abs(V[:, 2] - z) < 0.9) & (V[:, 1] < 8)]
    back = lambda q: (
        -s[abs(abs(s[:, 0]) - q) < 0.6, 1].min() if (abs(abs(s[:, 0]) - q) < 0.6).any() else np.nan
    )
    e = 3 - (np.nanmean([back(3.5), back(4.5), back(5.5)]) - np.nanmean([back(0.7), back(1.3)]))
    if e > worst:
        worst = e
        at = f"at height {z:.0f}"
report("flat pad between the thighs", worst, 1.2, at)
# 2 ankle: as deep and as wide as on the untouched Creator body; corrections made against trousers thickened it
if os.path.exists(RAW):
    worst, at = 0, ""

    def size(M, z):
        s = M[(abs(M[:, 2] - z) < 0.7) & (M[:, 0] > 0)]
        return np.ptp(s[:, 1]), np.ptp(s[:, 0])

    for z in at_(0.10, 0.30, 26):
        for n, a, b in zip(("depth", "width"), size(V, z), size(A, z)):
            if abs(a - b) > worst:
                worst = abs(a - b)
                at = f"{n} at height {z:.0f}: {a:.1f}, Creator's own {b:.1f}"
    report("ankle changed from the base", worst, 0.9, at)
# 3 outline against the sculpting sheet, trunk and legs, front and side
f = f"{H}/hd/{WHO}_out.json"
if os.path.exists(f) and len(sys.argv) < 4:
    O = json.load(open(f))
    for v, half in (("front", True), ("back", True), ("side", False)):
        w, at = 0, ""
        for z, a, b in O[v]:
            if not (0.36 * CR < z < 0.98 * CR or (v == "side" and 1.52 * CR < z < min(1.94 * CR, 143))):
                continue  # where neither hands nor arms cover the outline
            mid_ = lambda R: [r for r in R if abs(r[0] + r[1]) / 2 < 24]
            run = lambda R: (min(r[0] for r in mid_(R)), max(r[1] for r in mid_(R))) if mid_(R) else None
            p, q = run(a), run(b)
            if p is None or q is None:
                continue
            e = abs((p[1] - p[0]) - (q[1] - q[0])) / (2 if half else 1)
            if e > w:
                w, at = e, f"at height {z}"
        report(f"outline from the {v}", w, 1.0, at)


# 4 shoulders: her upper outline from the neck out to the arm as high as on the sculpting sheet; the corner sank and she looked round-shouldered
def tops(v):
    """drawn upper outline: distance from the middle -> height, mean of both sides"""
    import cv2

    q = cv2.imread(f"{H}/hd/{WHO}_out_{v}.png").astype(int)
    D = (q == 200).all(2) | (q == (60, 60, 230)).all(2)
    PC = 7.51
    r = []
    for x in np.arange(0, 32, 0.5):
        h = [84 + (650 - np.nonzero(D[:, int(360 + s * x * PC)])[0][:1]) / PC for s in (1, -1)]
        r.append(np.mean([a[0] if len(a) else np.nan for a in h]))
    return np.arange(0, 32, 0.5), np.array(r)


if os.path.exists(f"{H}/hd/{WHO}_out_front.png"):
    F = sys.argv[3].replace("body", "face") if len(sys.argv) > 3 else f"{H}/ward/posed_{WHO}_face_v.bin"
    S = np.vstack([V, np.fromfile(F, "<f4").reshape(-1, 3)]) if os.path.exists(F) else V
    worst, at = 0, ""
    for v in ("front", "back"):
        x, d = tops(v)
        k = np.isfinite(d)
        x, d = x[k], d[k]
        ed = x[d > 1.72 * CR].max()
        k = (x > 0.68 * ed) & (x < 0.97 * ed)  # the outer third, where trunk turns into arm
        sl = np.gradient(d, x)
        hers = np.array(
            [
                np.mean(
                    [
                        (q[:, 2] + m * (a - q[:, 0] * s)).max()
                        for s in (1, -1)
                        for q in [S[abs(S[:, 0] * s - a) < 0.6]]
                    ]
                )
                for a, m in zip(x[k], sl[k])
            ]
        )
        e = (hers - d[k]).mean()
        if abs(e) > worst:
            worst = abs(e)
            at = f"from the {v}, {'too low, rounded off' if e < 0 else 'too high'}"
    report("corner of the shoulder", worst, 0.8, at)
# head from the front against the bald portrait: widths by height above the eyes, ears left out
import cv2

P1, P2 = (
    table("drawings")[WHO] + "/portrait-bald-front.png",
    os.environ.get("BALD", f"{H}/shots/nohair/port_{WHO}_front.png"),
)
if os.path.exists(P1) and os.path.exists(P2) and (len(sys.argv) < 4 or "BALD" in os.environ):
    sys.path.insert(0, H)
    here = os.getcwd()
    P1, P2 = os.path.abspath(P1), os.path.abspath(P2)
    os.chdir(H)
    import lm

    os.chdir(here)
    W2 = []
    EN = []
    for p in (P1, P2):
        im = cv2.imread(p)
        a = lm.find(im)[0][:468, :2]
        ey = a[[33, 133, 159, 145, 263, 362, 386, 374]].mean(0)
        u = (a[152][1] - ey[1]) / 11.3  # eyes to chin is about 11.3 cm
        m = (abs(im.astype(int) - np.median(im[:30].reshape(-1, 3), 0)).sum(2) > 45).astype("u1")
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9)))
        g = lambda h: np.nonzero(m[int(ey[1] - h * u)])[0]
        W2.append(
            [
                np.ptp(g(h + (8.7 * np.sin(np.radians(table("drawn_tilt").get(WHO, 0))) if p == P2 and h > 0 else 0)))
                / 2
                / u
                for h in (9, 8, 7, 6, 5, 4, 3.2, -6)
            ]
        )  # a head tilted up shows its skull lower
        hs = np.arange(5, -8, -0.1)
        wd = np.array([np.ptp(g(h)) / 2 / u for h in hs])
        wd = np.convolve(np.pad(wd, 2, "edge"), np.ones(5) / 5, "valid")
        dw = wd[4:] - wd[:-4]
        hm = hs[2:-2]
        EN.append(
            (
                np.linalg.norm(a[358] - a[129]) / np.linalg.norm(a[454] - a[234]),
                hm[(hm > -1.5)][dw[hm > -1.5].argmax()],
                hm[(hm < -1.5) & (hm > -6.5)][dw[(hm < -1.5) & (hm > -6.5)].argmin()],
            )
        )
    e = np.array(W2[1]) - W2[0]
    e[-2:-1] *= not table("drawn_tilt").get(WHO, 0)
    i = abs(e).argmax()
    report(
        "head width from the front",
        abs(e[i]),
        0.35,
        f"{(9, 8, 7, 6, 5, 4, 3.2, -6)[i]} cm above the eyes, {'too narrow' if e[i] < 0 else 'too wide'} each side",
    )
    (n0, t0, b0), (n1, t1, b1) = EN
    up_ = 8.7 * np.sin(np.radians(table("drawn_tilt").get(WHO, 0)))
    t0, b0 = t0 + up_, b0 + up_  # a head drawn tilted up shows its ears lower
    report(
        "width of the nose across the wings",
        100 * abs(n1 / n0 - 1),
        5,
        f"{'too narrow' if n1 < n0 else 'too wide'}: {100 * n1:.0f} % of the face, drawn {100 * n0:.0f} %",
        "%",
    )
    d_ = (t1 + b1 - t0 - b0) / 2
    report(
        "height of the ears from the front",
        abs(d_),
        0.5,
        f"{'too high' if d_ > 0 else 'too low'}; top {t1:.1f}, lobe {b1:.1f} cm from the eyes, drawn {t0:.1f} and {b0:.1f}",
    )
# 5 paint. Another folder of textures may be given as the last argument: checks.py <work> <who> <folder>
if os.path.exists(f"{TEX}/{WHO}_body_pure.png"):
    import cv2
    from scipy.spatial import cKDTree

    def patches(c, n, col, near, far, pick):
        """how far the paint within `near` cm differs from the paint within `far` cm on the same side of her"""
        k = np.nonzero(pick)[0]
        t = cKDTree(c)
        r = []
        for i in k[:: max(1, len(k) // 2500)]:
            j = np.array(t.query_ball_point(c[i], far))
            j = j[n[j] @ n[i] > 0.2]
            if len(j) >= 30:
                d = np.linalg.norm(c[j] - c[i], axis=1)
                r.append((abs(col[j[d < near]].mean(0) - col[j].mean(0)).max(), *c[i]))
        return np.array(r) if r else np.zeros((0, 4))

    def seen(f, u, up, blur):
        im = cv2.GaussianBlur(cv2.imread(f), (0, 0), blur * len(cv2.imread(f)) / 4096)
        N = len(im)
        u = u.mean(1)
        row = 1 - u[:, 1] if up else u[:, 1]
        return np.log(
            np.maximum(
                im[
                    np.clip((row * N).astype(int), 0, N - 1), np.clip((u[:, 0] * N).astype(int), 0, N - 1)
                ].astype(float),
                6,
            )
        )

    def faces(p, t):
        q = p[t]
        n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        return q.mean(1), n / (np.linalg.norm(n, axis=1)[:, None] + 1e-9)

    rd = lambda n, k, ty: np.fromfile(f"{H}/ward/posed_{WHO}_{n}_{k}.bin", ty)
    BV = rd("body", "v", "<f4").reshape(-1, 3).astype(float)
    c, n = faces(BV, rd("body", "t", "<i4").reshape(-1, 3))
    uv = rd("body", "uv", "<f4").reshape(-1, 3, 2) % 1.0
    col = seen(f"{TEX}/{WHO}_body_pure.png", uv, True, 2)
    z, x = c[:, 2] / CR, abs(c[:, 0]) / CR
    arm = (
        (z > 1.27)
        & (z < 1.95)
        & (x > np.interp(z, [1.16, 1.42, 1.64, 1.87, 2.04], [0.373, 0.351, 0.261, 0.231, 0.231]))
        & (abs(z - 1.5) > 0.08)
    )
    leg = ((z > 0.2) & (z < 0.5)) | ((z > 0.75) & (z < 0.95))  # elbows and knees have shades of their own
    join = (abs(n[:, :2]).max(1) < 0.9) | (
        (z > 0.75) & (abs(n[:, 0]) > 0.8)
    )  # where two drawings meet, and the side of the thigh where a hand hid it; elsewhere shade is muscle

    def paint(name, r, limit):
        if not len(r):
            print("--  ", name, ": nothing found to compare")
            return
        v = np.percentile(r[:, 0], 90)
        w = r[r[:, 0].argmax()]
        f = v > limit
        bad.extend([name] * int(f))
        print(
            "FAIL" if f else "ok  ",
            f"{name}: {100 * v:.0f} % (allowed {100 * limit:.0f}), worst at {w[1:].round()}",
        )

    paint("strips or patches of colour on the arms", patches(c, n, col, 0.8, 5.0, arm & join), 0.06)
    paint("strips or patches of colour on the legs", patches(c, n, col, 0.8, 5.0, leg & join), 0.08)
    f = f"{H}/tex/{WHO}_body_drawn.png"
    if os.path.exists(
        f
    ):  # muscles and knees: as much light and shade where a drawing looks at her squarely as before the joins were evened
        sq = (leg | arm) & (abs(n[:, :2]).max(1) > 0.93)
        d0 = seen(f, uv, True, 2).mean(1, keepdims=True)
        a, b = (
            np.percentile(patches(c, n, q, 0.8, 5.0, sq)[:, 0], 75) for q in (col.mean(1, keepdims=True), d0)
        )
        v = a / b
        f = v < 0.5
        bad.extend(["definition"] * int(f))
        print(
            "FAIL" if f else "ok  ",
            f"muscle definition kept from the drawings: {100 * v:.0f} % (at least 50)",
        )
    m = rd("face", "m", "<i4") == 8
    fc, _ = faces(
        rd("face", "v", "<f4").reshape(-1, 3).astype(float), rd("face", "t", "<i4").reshape(-1, 3)[m]
    )
    fu = rd("face", "uv", "<f4").reshape(-1, 3, 2)[m] % 1.0
    low = fc[:, 2] < 2.12 * CR
    g = seen(f"{TEX}/{WHO}_face_r9.png", fu, True, 4) - seen(f"{TEX}/{WHO}_face_pure.png", fu, True, 4)
    top = c[:, 2] > 1.75 * CR
    b = seen(f"{TEX}/{WHO}_body_r9.png", uv, True, 4) - col
    h = lambda q: q[:, 1] - q[:, 2]
    e = abs(h(g)[low] - np.median(h(b)[top]))
    v = np.percentile(e, 97)
    f = v > 0.2
    bad.extend(["neck"] * int(f))
    print(
        "FAIL" if f else "ok  " if np.isfinite(v) else "--  ",
        f"hue of neck and shoulders against the chest: {100 * v:.0f} % (allowed 20), worst at {fc[low][e.argmax()].round()}",
    )
    for nn in range(
        1, 20
    ):  # smudges on the hips where front, side and back drawings of the cloth meet, or a hand hid it
        g_ = f"{H}/ward/{WHO}_{nn:02d}_legs"
        f = f"{TEX}/{WHO}_{nn:02d}_legs_pure.png"
        f = f if os.path.exists(f) else g_ + "_pure.png"
        if not (os.path.exists(g_ + ".npz") and os.path.exists(f)):
            continue
        Z = np.load(g_ + ".npz")
        lc, ln = faces(Z["p"].astype(float), Z["t"])
        r = patches(
            lc,
            ln,
            seen(f, Z["uv"].reshape(-1, 3, 2), False, 6).mean(1, keepdims=True),
            1.2,
            7.0,
            (lc[:, 2] > CR * 1.13) & (lc[:, 2] < CR * 1.4) & (abs(ln[:, 0]) > 0.55),
        )
        if len(r):
            paint(f"smudges on the hips, outfit {nn} (a printed pattern counts too: look)", r, 0.1)
print("crotch at", CR)
sys.exit(bool(bad))

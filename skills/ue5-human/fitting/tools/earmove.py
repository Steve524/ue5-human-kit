"""earmove.py <work> <who>: her ears higher or lower on the head, as in the hairless portraits (front and side must agree). Roster `ear_move`: rows (cm above the eyes, cm upwards), over the ear and a little beyond. Adds a "push3" lattice to heads/<who>.json; every run adds again. The second list of `ear_paint` moves along (30.5 px a cm)."""

import sys, os, json, time, numpy as np

R = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, R)
from roster import table
import fitnative

W, w = sys.argv[1:3]
T = np.array(sorted(table("ear_move")[w]), float)
h = json.load(open(f"{W}/fit_{w}.json"))["handles"]
e = (h["22"][2] + h["18"][2]) / 2 + 0.12
X = np.fromfile(f"{W}/ward/posed_{w}_face_v.bin", "<f4").reshape(-1, 3)
st = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
q = X[abs(X[:, 2] - e) < 2]
ey = q[abs(q[:, 0]) > np.percentile(abs(q[:, 0]), 97)][:, 1].mean()
g = 0.4
o = np.array([-12.0, ey - 6, e + T[0, 0] - g])
n = np.ceil((np.array([12.0, ey + 6, e + T[-1, 0] + g]) - o) / g).astype(int) + 1
if fitnative.LIB is not None:
    grid_d = fitnative.ear_move_lattice(o, n, g, e, ey, T[:, 0], T[:, 1])
else:
    from scipy.interpolate import PchipInterpolator

    G = np.stack(np.meshgrid(*[np.arange(i) for i in n], indexing="ij"), -1).reshape(-1, 3) * g + o
    u = G[:, 2] - e
    y = G[:, 1] - ey
    D = np.zeros_like(G)
    D[:, 2] = (
        np.where((u > T[0, 0]) & (u < T[-1, 0]), PchipInterpolator(*T.T)(np.clip(u, T[0, 0], T[-1, 0])), 0)
        * st(5.2, 6.8, abs(G[:, 0]))
        * st(-5.5, -3, y)
        * (1 - st(2.2, 5.5, y))
    )
    grid_d = D.reshape(*n, 3)
f = f"{R}/heads/{w}.json"
H = json.load(open(f))
H.setdefault("push3", []).append(
    dict(
        f=json.load(open(R + "/posture.json"))[w]["fwd"],
        o=o.tolist(),
        s=g,
        grid=grid_d.round(3).tolist(),
    )
)
json.dump(H, open(f + ".new", "w"))
for i in range(40):
    try:
        os.replace(f + ".new", f)
        break
    except OSError:
        time.sleep(0.25)
else:
    raise OSError(f + " is held by another program")
print(w, "lattice", n, "ear at", round(ey, 1))

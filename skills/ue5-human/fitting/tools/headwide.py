"""headwide.py <work> <who>: her head as wide as drawn from the front, height by height. Roster `head_wide`: rows (cm above the eyes, cm outwards on each side); full from 6.5 cm off the middle, nothing within 3, so the features stay. Adds a "push3" lattice to heads/<who>.json; every run adds again."""

import sys, os, json, time, numpy as np

R = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, R)
from roster import table
import fitnative

W, w = sys.argv[1:3]
T = np.array(sorted(table("head_wide")[w]), float)
h = json.load(open(f"{W}/fit_{w}.json"))["handles"]
e = (h["22"][2] + h["18"][2]) / 2 + 0.12
X = np.fromfile(f"{W}/ward/posed_{w}_face_v.bin", "<f4").reshape(-1, 3)
st = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
g = 0.5
q = X[abs(X[:, 2] - e) < 10]
o = np.array([-11, q[:, 1].min() - 1, e + T[0, 0] - 1.0])
n = np.ceil((np.array([11, q[:, 1].max() + 1, e + T[-1, 0] + 1]) - o) / g).astype(int) + 1
if fitnative.LIB is not None:
    grid_d = fitnative.head_wide_lattice(o, n, g, e, T[:, 0], T[:, 1])
else:
    from scipy.interpolate import PchipInterpolator

    G = np.stack(np.meshgrid(*[np.arange(i) for i in n], indexing="ij"), -1).reshape(-1, 3) * g + o
    u = G[:, 2] - e
    D = np.zeros_like(G)
    D[:, 0] = (
        np.sign(G[:, 0])
        * np.where((u > T[0, 0]) & (u < T[-1, 0]), PchipInterpolator(*T.T)(np.clip(u, T[0, 0], T[-1, 0])), 0)
        * st(3, 6.5, abs(G[:, 0]))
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
print(w, "lattice", n, "eyes at", round(e, 1))

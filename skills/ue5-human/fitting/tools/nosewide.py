"""nosewide.py <work> <who>: her nose as wide as drawn. Roster `nose_wide`: rows (cm above the eyes, share wider); full up to the wing (`nose_wing`, cm off the middle), gone at twice that, so the cheeks follow a little and the eyes and mouth stay. Compare the wings as a share of the face's width with both front portraits, with hair and bald. Adds a "push3" lattice to heads/<who>.json; every run adds again."""

import sys, os, json, time, numpy as np

R = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, R)
from roster import table
import fitnative

W, w = sys.argv[1:3]
T = np.array(sorted(table("nose_wide")[w]), float)
wing = table("nose_wing")[w]
h = json.load(open(f"{W}/fit_{w}.json"))["handles"]
e = (h["22"][2] + h["18"][2]) / 2 + 0.12
X = np.fromfile(f"{W}/ward/posed_{w}_face_v.bin", "<f4").reshape(-1, 3)
st = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
g = 0.3
q = X[(abs(X[:, 2] - e + 3) < 1.5) & (abs(X[:, 0]) < 1)]
tip = q[:, 1].max()
o = np.array([-2 * wing - g, tip - 6.0, e + T[0, 0] - g])
n = np.ceil((np.array([2 * wing + g, tip + 1.0, e + T[-1, 0] + g]) - o) / g).astype(int) + 1
if fitnative.LIB is not None:
    D = fitnative.nose_wide_lattice(o, n, g, e, tip, wing, T[:, 0], T[:, 1])
else:
    from scipy.interpolate import PchipInterpolator

    G = np.stack(np.meshgrid(*[np.arange(i) for i in n], indexing="ij"), -1).reshape(-1, 3) * g + o
    u = G[:, 2] - e
    a = abs(G[:, 0])
    D = np.zeros_like(G)
    D[:, 0] = (
        np.sign(G[:, 0])
        * np.minimum(a, wing)
        * np.where((u > T[0, 0]) & (u < T[-1, 0]), PchipInterpolator(*T.T)(np.clip(u, T[0, 0], T[-1, 0])), 0)
        * (1 - st(wing * 1.05, wing * 2, a))
        * st(tip - 6, tip - 4, G[:, 1])
    )
    D = D.reshape(*n, 3)
f = f"{R}/heads/{w}.json"
H = json.load(open(f))
H.setdefault("push3", []).append(
    dict(
        f=json.load(open(R + "/posture.json"))[w]["fwd"],
        o=o.tolist(),
        s=g,
        grid=D.round(3).tolist(),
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
print(w, "lattice", n, "most", abs(D).max().round(2), "cm")

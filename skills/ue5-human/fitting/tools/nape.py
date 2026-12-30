"""nape.py <work> <who>: the slope from the back of the neck into the back. Head and trunk were each brought forward on their own and left a shelf between them; the sheets have one even curve there.
Reads shape/<who>_* (posed), adds "nape" to heads/<who>.json: [height, shift forward, where her back is]. final.mould() lays it on. Run again to tighten it."""

import sys, os, json, numpy as np

H, W = sys.argv[1:3]
D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
import fitnative
f = f"{D}/heads/{W}.json"
J = json.load(open(f))
zh = json.load(open(f"{H}/fit_{W}.json"))["handles"]["64"][2]
V = np.concatenate([np.fromfile(f"{H}/shape/{W}_{n}_v.bin", "<f4").reshape(-1, 3) for n in ("body", "face")])
V = V[np.abs(V[:, 0]) < 12]
Z = np.arange(zh - 21, zh + 1, 0.5)
back = np.array([V[np.abs(V[:, 2] - z) < 0.6, 1].min() for z in Z])
zn = zh - 2
L = 18.5
at = lambda z: float(np.interp(z, Z, back))
yn, yb = at(zn), at(zn - L)
if fitnative.LIB is not None:
    S = fitnative.nape_shift(Z, back, zn, L, 1.2)
else:
    from scipy.ndimage import gaussian_filter1d

    u = np.clip((zn - Z) / L, 0, 1)
    want = np.where(Z < zn, yn + (yb - yn) * u * u * (3 - 2 * u), back)
    S = gaussian_filter1d(want - back, 1.2)
    S *= np.clip((Z - Z[0]) / 2, 0, 1)
old = J.get("nape")
tot = S + (np.interp(Z, [a[0] for a in old], [a[1] for a in old]) if old else 0)
b0 = np.interp(Z, [a[0] for a in old], [a[2] for a in old]) if old else back
J["nape"] = [[round(float(z), 2), round(float(s), 3), round(float(b), 2)] for z, s, b in zip(Z, tot, b0)]
json.dump(J, open(f, "w"))
print(W, "nape to back", round(yn - yb, 1), "cm; shift", np.round(S[::3], 1))

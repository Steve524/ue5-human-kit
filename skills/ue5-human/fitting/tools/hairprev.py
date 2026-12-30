"""hairprev.py <work> <who> <out.jpg>: the colours and lie of her last grown hair (hair/<who>_face.npz, _want.npy) as drawn points from the front, three-quarter, side and back: ten seconds instead of an Unreal portrait. Look for one half lighter than the other, zebra bands, blunt ends"""

import numpy as np, cv2, sys, os, json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import fitnative

os.chdir(sys.argv[1])
WHO = sys.argv[2]
z = np.load(f"hair/{WHO}_face.npz")["pts"].astype(float)
W = np.load(f"hair/{WHO}_face_want.npy")
N = len(z)
K = 64
i = np.arange(0, N * K, 7)
s = i // K
kk = i % K
a = np.minimum(kk // 2, 31)
b = np.minimum(a + 1, 31)
p, q = z[s, a], z[s, b]
S = 30
C = W / (W.max(1, keepdims=True).clip(1))
C = (
    fitnative.lin_to_srgb_f32(C)
    if fitnative.LIB is not None
    else np.where(C > 0.0031308, 1.055 * C.clip(1e-9) ** (1 / 2.4) - 0.055, C * 12.92) * 255
)
out = []
X = np.fromfile(f"ward/posed_{WHO}_face_v.bin", "<f4").reshape(-1, 3)
H_ = json.load(open(f"fit_{WHO}.json"))["handles"]
EYE = (H_["22"][2] + H_["18"][2]) / 2
TOP = EYE + 15.7
for d in (0, 45, 90, 180):
    r = np.radians(d)
    c_, s_ = np.cos(r), np.sin(r)
    f = lambda v: (v[:, 0] * c_ - v[:, 1] * s_, v[:, 0] * s_ + v[:, 1] * c_)
    H, Wd = 34 * S, 30 * S
    im = np.zeros((H, Wd, 3), "u1") + 240
    zb = np.full((H, Wd), -1e9)
    x, y = f(X)
    u = ((x + 15) * S).astype(int)
    w = ((TOP - X[:, 2]) * S).astype(int)
    k = (u >= 0) & (u < Wd) & (w >= 0) & (w < H)
    for u_, w_, y_ in zip(u[k], w[k], y[k]):
        zb[max(w_ - 6, 0) : w_ + 7, max(u_ - 6, 0) : u_ + 7] = np.maximum(
            zb[max(w_ - 6, 0) : w_ + 7, max(u_ - 6, 0) : u_ + 7], y_ - 0.3
        )
    im[zb > -1e8] = (150, 180, 220)
    for t in np.linspace(0, 1, 12):
        v = p * (1 - t) + q * t
        x, y = f(v)
        u = ((x + 15) * S).astype(int)
        w = ((TOP - v[:, 2]) * S).astype(int)
        k = np.nonzero((u >= 0) & (u < Wd) & (w >= 0) & (w < H))[0]
        o = k[np.argsort(y[k])]
        o = o[y[o] >= zb[w[o], u[o]]]
        im[w[o], u[o]] = C[o]
        np.maximum.at(zb, (w[o], u[o]), y[o])
    out.append(im)
cv2.imwrite(sys.argv[3], np.hstack(out))

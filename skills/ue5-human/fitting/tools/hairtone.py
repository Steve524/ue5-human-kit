"""hairtone.py <work> <who>: what Unreal's light makes of her hair, evened out. Her last portraits (shots/port_<who>_*.png, taken with the present groom) against the drawings, broad light only, place by place on the head, both sides alike. Writes hair/<who>_tone.npz, which groom.py applies to styles with 'toned'; run again after new portraits to settle it (it multiplies onto the last one; delete the file to start afresh)"""

import sys

sys.argv[3:] = ["face"]
from hairviews import *
import fitnative

lin = lambda c: (
    fitnative.srgb_to_lin_f32(c)
    if fitnative.LIB is not None
    else np.where(c > 10.3, ((np.maximum(c, 0) / 255 + 0.055) / 1.055) ** 2.4, c / 255 / 12.92).astype("f4")
)
lum = lambda c: c @ np.array([0.07, 0.72, 0.21])
Y = np.load(f"hair/{W}_face.npz")["pts"].astype(float)
N, K_ = Y.shape[:2]
p = Y.reshape(-1, 3)
FV = BV[o[1] : o[2]]
q = FV[np.abs(FV[:, 2] - eye) < 2]
eary = q[np.abs(q[:, 0]) > np.percentile(np.abs(q[:, 0]), 97)][:, 1].mean()
O = np.array([0, eary, eye])
C = 0.8
lo = np.array([0, -16, -26.0])
dim = np.array([20, 42, 52])
num = np.zeros((*dim, 3))
den = np.zeros(dim)
for v in VIEWS:
    xy, z = v["cam"][0](p)
    w_, h_ = v["size"]
    f = lambda im: (
        cv2.remap(im, (xy[:, :1]).astype("f4"), (xy[:, 1:]).astype("f4"), cv2.INTER_LINEAR)
        if len(xy) < 32000
        else np.concatenate(
            [
                cv2.remap(im, a[:, :1].astype("f4"), a[:, 1:].astype("f4"), cv2.INTER_LINEAR).reshape(
                    len(a), -1
                )
                for a in np.array_split(xy, len(xy) // 30000 + 1)
            ]
        )
    )
    xi = np.clip(np.rint(xy / 3).astype(int), 0, [w_ // 3 - 1, h_ // 3 - 1])
    zb = np.full((h_ // 3, w_ // 3), 1e9)
    np.minimum.at(zb, (xi[:, 1], xi[:, 0]), z)
    vis = (z < zb[xi[:, 1], xi[:, 0]] + 0.5) & (
        z
        < np.minimum(v["bz"], 1e8)[
            np.clip(xy[:, 1].astype(int), 0, h_ - 1), np.clip(xy[:, 0].astype(int), 0, w_ - 1)
        ]
        + 0.25
    )
    cnt = np.zeros((h_ // 3, w_ // 3), "f4")
    np.add.at(cnt, (xi[vis, 1], xi[vis, 0]), 1)
    hs = cv2.resize((G(cnt, (0, 0), 1.5) > 0.8).astype("f4"), (w_, h_))
    m = ((hs > 0.5) & (v["dh"] < -0.15) & ~v["bottom"]).astype("f4")
    s = 0.9 * v["pxcm"]
    b = lambda im: (
        fitnative.smooth_field_2d(im, m, s, eps=1e-3)
        if fitnative.LIB is not None
        else G(im * m[..., None], (0, 0), s) / np.maximum(G(m, (0, 0), s), 1e-3)[..., None]
    )
    r = np.log((b(lin(v["D"].astype("f4"))) + 2e-3) / (b(lin(v["shot"].astype("f4"))) + 2e-3))
    r = 0.6 * r.mean(-1, keepdims=True) + 0.4 * r
    g = f(r.astype("f4"))
    a = f(m[..., None])[:, 0] * vis * (xy[:, 0] > 0) * (xy[:, 0] < w_) * (xy[:, 1] > 0) * (xy[:, 1] < h_)
    print(
        v["name"],
        "drawn against photographed",
        np.exp(np.percentile(r[m > 0], [5, 50, 95], axis=0).mean(1)).round(2),
    )
    i = np.clip(((np.c_[np.abs(p[:, 0]), p[:, 1:]] - [0, O[1], O[2]] - lo) / C).astype(int), 0, dim - 1)
    np.add.at(num, tuple(i.T), g * a[:, None])
    np.add.at(den, tuple(i.T), a)
if fitnative.LIB is not None:
    F = fitnative.hair_tone_field(num, den)
else:
    pad = lambda q: np.concatenate([q[::-1], q], 0)
    out = 0
    acc = 0
    for s, k in ((1.0, 1.0), (2.5, 0.03), (7.0, 0.0005)):
        n = np.stack([gaussian_filter(pad(num[..., c]), s) for c in range(3)], -1)[dim[0] :]
        d = gaussian_filter(pad(den), s)[dim[0] :]
        out = out + n * k
        acc = acc + d * k  # what no view shows goes with its surroundings
    F = np.clip(out / np.maximum(acc, 1e-9)[..., None], -0.7, 0.7)
fn = f"hair/{W}_tone.npz"
if os.path.exists(fn):
    F = np.clip(F * 0.8 + np.load(fn)["f"], -1.1, 1.1)
np.savez(fn, f=F.astype("f4"), lo=lo, c=C)
print("field", np.exp(np.percentile(F[den > 5].mean(-1), [5, 50, 95])).round(2))

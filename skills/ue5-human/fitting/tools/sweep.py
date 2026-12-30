"""sweep.py: half-up hair as one volume (read by groom.py for styles with 'sweep'). The front and crown run over one smooth shell to the tie at the back, so that no notch can open at the parting; the rest falls as one curtain that parts at the shoulder. Lengths in cm from the middle between the ears at eye height; x is counted from the middle outwards."""

w_ = S["sweep"]
TIE = np.array(w_["tie"], float)
C0 = np.array([0, -0.3, 2.6])
ax_ = np.abs(h[:, 0])
u_ = rng.random((N, 6))
mix = lambda a, b, t: a + (b - a) * t
az = np.degrees(np.arctan2(ax_, h[:, 1] - 1.0))
cutz = np.interp(h[:, 1], *w_["split"]) + rng.normal(0, 0.35, N)
up_ = (h[:, 1] > w_["split"][0][-1]) | (h[:, 2] > cutz)  # above this line it is drawn back, below it hangs
Y = np.zeros((N, K, 3))
m_ = up_ & (ax_ < w_.get("across", 2.4) * rng.random(N)) & (h[:, 1] < w_.get("mixed", 4.0))
side = np.where(m_, -side, side)  # behind the parting the two sides cross
FS = np.unique(
    FT[((nrm * unit(cen - [0, 1.5, 3])).sum(1) > 0.35) & (np.abs(cen[:, 0]) < w_.get("ears", 7.6))]
)
TS = cKDTree(BV[FS])


def off(p):
    if "fitnative" in globals() and fitnative.LIB is not None:
        d, i = fitnative.knn_pt(BV[FS], p, 3)
    else:
        d, i = TS.query(p, k=3, workers=-1)
    return ((p[:, None] - BV[FS][i]) * BN[FS][i]).sum(2).mean(1)  # height over the skull, ears aside


# drawn back: great arcs from the root to the tie, bowed out to the side, at a height over the skull
q = np.nonzero(up_)[0]
a = np.stack([ax_[q], h[q, 1], h[q, 2]], 1)
tie = TIE + rng.normal(0, 1, (len(q), 3)) * [0.45, 0.25, 0.5]
tie[:, 0] = np.abs(tie[:, 0])
e0, e1 = unit(a - C0), unit(tie - C0)
bow = w_["bow"] * np.clip(1 - a[:, 0] / 7.0, 0, 1) * st(0, 7, a[:, 1])
em = unit(
    e0
    + e1
    + bow[:, None] * [1.0, 0, 0]
    + (w_.get("arch", 0.15) * st(2, 7, a[:, 0]))[:, None] * [0, 0, 1.0]
    + (w_.get("over", 0.9) * st(3.5, -1, a[:, 2]) * st(-1, 2, a[:, 1]) * (1 - st(6, 9, a[:, 1])))[:, None]
    * [0, 0, 1.0]
)
nt = int(K * 0.62)
t = np.linspace(0, 1, nt)[None, :, None]
e = unit((1 - t) ** 2 * e0[:, None] + 2 * t * (1 - t) * em[:, None] * 1.1 + t * t * e1[:, None])
g = C0 + e * 8.6
g[..., 2] += (
    np.maximum(w_.get("ear", 1.3) + 0.5 * u_[q, 3][:, None] - g[..., 2], 0)
    * (1 - st(0.6, 2.4, g[..., 1]))
    * st(-6, -3, g[..., 1])
    * (a[:, 1] > -1.0)[:, None]
)
e = unit(g - C0)
e = unit(gaussian_filter(e, (0, 1.5, 0), mode="nearest"))
e[:, 0] = e0
arc = np.linalg.norm(np.diff(e * 9, axis=1), axis=2).sum(1)
lay = 0.18 + 0.82 * u_[q, 0] ** 0.6
puff = np.interp(np.degrees(np.arccos(np.clip(e[..., 2], -1, 1))), *w_["puff"])
s_ = t[..., 0] * arc[:, None]
H_ = (
    0.05
    + lay[:, None]
    * puff
    * st(-0.3, np.interp(a[:, 1], [2, 7], [0.5, w_.get("rise", 3.0)])[:, None], s_)
    * (1 - 0.55 * st(0.75, 1, t[..., 0]))
    + w_.get("fill", 0.7)
    * lay[:, None]
    * np.exp(-((e[..., 0] * 9 / 1.5) ** 2))
    * (1 - st(3, 6.5, e[..., 1] * 9))
    * st(-6, -2, e[..., 1] * 9)
    * st(0, 1.5, s_)
)
r_ = np.full(e.shape[:2], 9.0)
sx_ = side[q][:, None, None] * [1, 0, 0] + [0, 1, 1]
for _ in range(9):
    hh = off(((C0 + e * r_[..., None]) * sx_ + ORI).reshape(-1, 3))
    r_ += np.clip(H_ - hh.reshape(r_.shape), -2, 2) * 0.8
r_ = fitnative.gauss1d_axis(r_, 1.6, axis=1, mode="reflect") if ("fitnative" in globals() and fitnative.LIB is not None) else gaussian_filter(r_, (0, 1.6))
r_[:, 0] = np.linalg.norm(a - C0, axis=1)
A_ = C0 + e * r_[..., None]
x_ = u_[q, 1] * w_["tail"][0]
z1 = (
    w_["ends"]
    + rng.normal(0, 0.5, len(q))
    + w_.get("point", 0)
    * (
        0.65 * (np.abs(x_) / max(w_["tail"][0], 0.1)) ** 1.5
        + 0.35 * rng.random(24)[(u_[q, 1] * 11.99).astype(int) * 2 + (side[q] > 0)]
        + 0.25 * u_[q, 4] ** 3
    )
)
tail = np.stack(
    [
        np.stack(
            [
                x_ * k0,
                np.full(len(q), y0) + w_.get("deep", 1.8) * u_[q, 2] * (1 if y0 < -9 else 0.5) - 0.4,
                np.where(z0 < -90, z1, z0),
            ],
            1,
        )
        for k0, y0, z0 in (
            (0.35, TIE[1] - 0.9, TIE[2] - 3.2),
            (0.8, -9.6, -5.0),
            (1.0, -10.3, -12.0),
            (1.15, -10.8, -99.0),
        )
    ],
    1,
)
from scipy.interpolate import PchipInterpolator


def run(P, n):  # through the waypoints at even speed
    d = np.concatenate([np.zeros((len(P), 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2), 1)], 1)
    d /= d[:, -1:]
    R = np.zeros((len(P), n, 3))
    T = np.linspace(0, 1, n)
    k = np.clip((T[None, :, None] >= d[:, None, :]).sum(2) - 1, 0, P.shape[1] - 2)
    i = np.arange(len(P))[:, None]
    d0, d1 = d[i, k], d[i, k + 1]
    f = ((T[None] - d0) / np.maximum(d1 - d0, 1e-6))[..., None]
    g = np.gradient(P, axis=1) / np.maximum(np.gradient(d, axis=1), 1e-6)[..., None]
    L = (d1 - d0)[..., None]
    return (
        (2 * f**3 - 3 * f**2 + 1) * P[i, k]
        + (f**3 - 2 * f**2 + f) * L * g[i, k]
        + (3 * f**2 - 2 * f**3) * P[i, k + 1]
        + (f**3 - f**2) * L * g[i, k + 1]
    )


Y[q] = np.concatenate([A_[:, :-1], run(np.concatenate([A_[:, -1:], tail], 1), K - nt + 1)], 1)
# hanging: a curtain from behind the ear round the back; its front part lies over the shoulder
q = np.nonzero(~up_)[0]
rk = np.empty(len(q))
rk[np.argsort(-(az[q] + rng.normal(0, 5.0, len(q))))] = (np.arange(len(q)) + 0.5) / len(q)
rk = 1 - rk
fr = w_["front"]
F_ = rk < fr[1]
b = np.where(
    F_, rk / fr[1], 2 / np.pi * np.arcsin(np.clip((rk - fr[1]) / (1 - fr[1]), 0, 1))
)  # behind: evenly from front to back, so that no light shows through in profile
dp = u_[q, 0]
lvl = []
for z0, (f0, f1), (b0, b1) in w_["curtain"]:
    p = np.where(
        F_[:, None],
        mix(np.array(f0), np.array(f1), b[:, None]),
        mix(np.array(b0) * [1, 0], np.array(b1) * [1, 0], b[:, None])
        + [0, 1] * (b0[1] + (b1[1] - b0[1]) * np.sin(b[:, None] * np.pi / 2)),
    )
    c = p - [0, -4.0]
    p = p - c * (0.22 * dp * (1 - 0.4 * F_))[:, None]
    lvl.append(
        np.c_[
            p,
            np.full(len(q), z0)
            if z0 > -90
            else np.where(F_, w_.get("frontends", w_["ends"]), w_["ends"])
            + rng.normal(0, 0.6, len(q))
            + w_.get("fray", 0) * rng.random(len(q)) ** 2
            + w_.get("vee", 0) * np.clip((p[:, 0] - 1) / 8, 0, 1),
        ]
    )
r0 = np.stack([ax_[q], h[q, 1], h[q, 2]], 1)
o1 = r0 + unit(r0 * [1, 1, 0] - [0, -1.0, 0]) * (0.35 + 0.5 * (1 - dp))[:, None] - [0, 0, 1.6]
zp = o1[:, 2]
for p in lvl:
    p[:, 2] = np.minimum(p[:, 2], zp - 1.0)
    zp = p[:, 2]
Y[q] = run(np.stack([r0, o1, *lvl], 1), K)
Y[..., 0] *= side[:, None]
Y[..., 0] += (part(h) * np.clip((h[:, 2] - 3) / 5, 0, 1))[:, None] * (1 - st(0, 0.35, tt))[None]
Y += ORI
Y[:, 0] = R0
WX = lambda n: print(
    "widest at",
    n,
    [
        (int(z), np.percentile(np.abs(Y[..., 0])[np.abs(Y[..., 2] - eye - z) < 0.5], 99).round(1))
        for z in (-1, -3, -5, -7, -10, -14)
    ],
)
WX("start")
grp = np.full(N, names.index("up"))
grp[q[F_]] = np.where(
    rng.permuted(np.c_[b[F_], b[F_]], axis=1)[:, 0] * fr[1] + rng.normal(0, 0.06, F_.sum()) < fr[0],
    names.index("chest"),
    names.index("over"),
)
grp[q[~F_]] = names.index("low")
print("drawn back", up_.mean().round(2), "over the shoulder", (grp == names.index("chest")).mean().round(2))

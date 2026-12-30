"""likeness3.py <work> <who..>: how far each feature of her face lies from the drawings, seen from the front and at three quarters, with and without hair, as a soft push over the face in all three directions (cm). ADDS to "push" in heads/<who>.json, so run it once for each set of portraits.
Needs shots/port_* (with hair) and shots/bald_*, both as she stands now, and ward/posed_<who>_face_*.bin. "dry" as last word only measures."""

import sys, os, json, shutil, numpy as np, cv2
from scipy.interpolate import RBFInterpolator
from roster import table

R = os.path.dirname(os.path.abspath(__file__))
os.chdir(sys.argv[1])
sys.path.insert(0, ".")
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import lm, fitnative

HAIRED = table("edges_hair")
BALD = table("edges_bald")
BROW = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300, 46, 53, 52, 65, 55, 285, 295, 282, 283, 276]
OVAL = [
    389,
    356,
    454,
    323,
    361,
    288,
    397,
    365,
    379,
    378,
    400,
    377,
    152,
    148,
    176,
    149,
    150,
    136,
    172,
    58,
    132,
    93,
    234,
    127,
    162,
]
USE = (
    [
        33,
        246,
        161,
        160,
        159,
        158,
        157,
        173,
        133,
        155,
        154,
        153,
        145,
        144,
        163,
        7,
        263,
        466,
        388,
        387,
        386,
        385,
        384,
        398,
        362,
        382,
        381,
        380,
        374,
        373,
        390,
        249,
        1,
        2,
        4,
        5,
        6,
        98,
        327,
        129,
        358,
        49,
        279,
        48,
        278,
        168,
        197,
        195,
        61,
        185,
        40,
        39,
        37,
        0,
        267,
        269,
        270,
        409,
        291,
        375,
        321,
        405,
        314,
        17,
        84,
        181,
        91,
        146,
        13,
        14,
        205,
        425,
        50,
        280,
    ]
    + BROW
    + OVAL
)
CORE = [1, 4, 33, 133, 263, 362, 61, 291, 17, 0, 168, 6, 197, 49, 279, 98, 327, 205, 425, 152, 172, 397]
dry = sys.argv[-1] == "dry"
cm = lambda n: np.linalg.norm(n, axis=-1)


def cam(y, p, at, fov, n):
    y, p = np.radians([y, p])
    d = np.array([np.sin(y) * np.cos(p), np.cos(y) * np.cos(p), np.sin(p)])
    e = at + 300 * d
    f = -d
    u = np.cross([0, 0, 1.0], f)
    u /= np.linalg.norm(u)
    v = np.cross(f, u)
    F = n / 2 / np.tan(np.radians(fov / 2))

    def go(X):
        g = X - e
        z = g @ f
        return np.stack([n / 2 + F * (g @ u) / z, n / 2 - F * (g @ v) / z], -1), z

    return go


for w in [a for a in sys.argv[2:] if a != "dry"]:
    V = json.load(open(f"views_{w}.json"))
    zc = json.load(open(f"fit_{w}.json"))["handles"]["64"][2]
    FWD = json.load(open(R + "/posture.json"))[w]["fwd"]
    X = np.fromfile(f"ward/posed_{w}_face_v.bin", "<f4").reshape(-1, 3).astype(float)
    T = np.fromfile(f"ward/posed_{w}_face_t.bin", "<i4").reshape(-1, 3)[
        np.fromfile(f"ward/posed_{w}_face_m.bin", "<i4") == 8
    ]
    X = X[np.unique(T)]
    obs = []
    P0 = None
    for kind, sheet, cut, wt in (
        ("port", f"refs/{w}_face.png", HAIRED[w], 1.0),
        ("bald", f"refs/bald/{w}_face.png", BALD[w], 0.6),
    ):
        im = cv2.imread(sheet)
        for i, v in enumerate(("front", "three")):
            y, p = V[v]
            wide = kind == "port"
            p = 4 if wide and v == "front" and 4 < p < 9 else p
            r_ = cv2.imread(f"shots/{kind}_{w}_{v}.png")
            n = r_.shape[0]
            at = np.array([0, 1 + FWD, zc - (1 if wide else 1.5)])
            fov = 7.5 if wide else 7.0
            go = cam(y, p, at, fov, n)
            f1 = lm.find(im[:, cut[i] : cut[i + 1]])
            f2 = lm.find(r_)
            if not len(f1) or not len(f2):
                print(w, kind, v, "no face found")
                continue
            D, Q = f1[0][:468, :2], f2[0][:468, :2]
            xy, z = go(X)
            if P0 is None:
                P0 = np.zeros((468, 3))
                for k in range(468):
                    j = np.argsort(((xy - Q[k]) ** 2).sum(1))[:14]
                    j = j[z[j] < z[j].min() + 1.5][:4]
                    P0[k] = X[j].mean(0)
            q0 = go(P0)[0]
            h = 0.01
            J = np.stack([(go(P0 + h * np.eye(3)[c])[0] - q0) / h for c in range(3)], -1)  # px per cm
            pc = J[4]
            k = np.linalg.norm(J[:, :, 2], axis=1).mean()
            jy = cam(y + 1, p, at, fov, n)(P0)[0] - q0
            jp = cam(y, p + 1, at, fov, n)(P0)[0] - q0
            # a*D+rot+shift - yaw - pitch = Q ; small turns only
            C = [c for c in CORE]
            m0 = D[C].mean(0)
            s0 = np.sqrt(((Q[C] - Q[C].mean(0)) ** 2).sum() / ((D[C] - m0) ** 2).sum())
            d = (D - m0) * s0
            ww = np.ones(len(C))
            for _ in range(6):
                A = []
                b = []
                for t, c in enumerate(C):
                    A += [
                        [d[c, 0] * ww[t], -d[c, 1] * ww[t], ww[t], 0, jy[c, 0] * ww[t], jp[c, 0] * ww[t]],
                        [d[c, 1] * ww[t], d[c, 0] * ww[t], 0, ww[t], jy[c, 1] * ww[t], jp[c, 1] * ww[t]],
                    ]
                    b += [Q[c, 0] * ww[t], Q[c, 1] * ww[t]]
                A += [[0, 0, 0, 0, 0.05 * k, 0], [0, 0, 0, 0, 0, 0.05 * k]]
                b += [0, 0]
                g = (
                    fitnative.lstsq(np.array(A), np.array(b))
                    if fitnative.LIB is not None
                    else np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]
                )
                E = (
                    np.stack(
                        [
                            d[:, 0] * g[0] - d[:, 1] * g[1] + g[2] + jy[:, 0] * g[4] + jp[:, 0] * g[5],
                            d[:, 1] * g[0] + d[:, 0] * g[1] + g[3] + jy[:, 1] * g[4] + jp[:, 1] * g[5],
                        ],
                        1,
                    )
                    - Q
                )
                e = cm(E[C]) / k
                ww = 1 / np.sqrt(1 + (e / 0.15) ** 2)
            obs.append((kind, v, E / k, J / k, wt))
            print(
                f"{w:8}{kind:5}{v:6} mean miss {cm(E[USE]).mean() / k:.2f} cm, view off by {g[4]:+.1f} {g[5]:+.1f} deg"
            )
    out = np.zeros((468, 3))
    for i in USE:
        A = []
        b = []
        for kind, v, E, J, wt in obs:
            if kind == "bald" and i in BROW:
                continue  # she has none there
            if kind == "port" and i in OVAL and i not in (152, 148, 377, 176, 400):
                wt = 0.0 if v == "front" else 0.0
            if v == "three" and i in OVAL and i not in (152, 148, 377, 176, 400):
                wt *= 0.3  # the outline slides over the cheek
            A += list(J[i] * wt)
            b += list(E[i] * wt)
        mid = np.exp(-((P0[i, 0] / 1.6) ** 2))
        A += list(np.diag([0.35, 0.55 + 1.2 * mid, 0.35]))
        b += [0] * 3
        out[i] = (
            fitnative.lstsq(np.array(A), np.array(b))
            if fitnative.LIB is not None
            else np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]
        )
    pos = P0[USE]
    d = out[USE]
    f = RBFInterpolator(
        np.r_[pos[:, [0, 2]], pos[:, [0, 2]] * [-1, 1]],
        np.r_[d * 0.5, d * 0.5 * [-1, 1, 1]] * 2,
        kernel="thin_plate_spline",
        smoothing=5.0,
        neighbors=60,
    )  # the same on both sides, mostly
    d = 0.35 * d + 0.65 * f(pos[:, [0, 2]])
    n = cm(d)[:, None]
    d *= np.minimum(1, 0.6 / np.maximum(n, 1e-6))
    a = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    ring = np.stack([9.6 * np.cos(a), zc - 0.5 + 14 * np.sin(a)], 1)
    j = f"{R}/heads/{w}.json"
    h = json.load(open(j))
    PU = h.setdefault(
        "push", dict(z0=float(np.floor(zc) - 14), y0=float(4 + FWD), grid=np.zeros((54, 37, 3)).tolist())
    )
    old = np.array(PU["grid"])
    nz, nx = old.shape[:2]
    gx = np.arange(nx) * 0.5 - 9
    gz = PU["z0"] + np.arange(nz) * 0.5
    G = np.stack(np.meshgrid(gx, gz), -1).reshape(-1, 2)
    q = RBFInterpolator(
        np.r_[pos[:, [0, 2]], ring],
        np.r_[d, ring[:, [0, 0, 0]] * 0],
        kernel="thin_plate_spline",
        smoothing=0.8,
    )(G).reshape(nz, nx, 3)
    # what the pictures would then say
    if fitnative.LIB is not None:
        cyx = np.stack([(P0[:, 2] - PU["z0"]) * 2, (P0[:, 0] + 9) * 2], -1)
        u = fitnative.map_coords_2d(q, cyx, order=1, mode="nearest")
    else:
        from scipy.ndimage import map_coordinates as mc

        u = np.stack(
            [
                mc(q[:, :, c], [(P0[:, 2] - PU["z0"]) * 2, (P0[:, 0] + 9) * 2], order=1, mode="nearest")
                for c in range(3)
            ],
            1,
        )
    print(
        f"{w:8}largest push {np.abs(q).max((0, 1)).round(2)}; miss then:",
        {
            f"{k} {v}": (
                round(cm(E[USE]).mean(), 3),
                round(cm(E[USE] - np.einsum("nij,nj->ni", J, u)[USE]).mean(), 3),
            )
            for k, v, E, J, _ in obs
        },
    )
    for nm, ix in dict(
        brows=BROW,
        nose=[129, 358, 49, 279, 48, 278],
        tip=[4, 1],
        mouth=[61, 291],
        lipU=[0, 37, 267],
        lipD=[17, 84, 314],
        eyeO=[33, 263],
        eyeI=[133, 362],
        chin=[152],
        jaw=[172, 397],
        cheek=[205, 425],
    ).items():
        s = np.sign(P0[ix, 0])
        print(
            "   ",
            nm,
            "out",
            (u[ix, 0] * s).mean().round(2),
            "forward",
            u[ix, 1].mean().round(2),
            "up",
            u[ix, 2].mean().round(2),
            end=";",
        )
    print()
    if dry:
        continue
    os.makedirs("backup", exist_ok=True)
    shutil.copy(
        j,
        f"backup/heads_{w}_l3_{len([x for x in os.listdir('backup') if x.startswith(f'heads_{w}_l3_')])}.json",
    )
    o3 = np.concatenate([old, np.zeros((nz, nx, 3 - old.shape[2]))], 2)
    PU["grid"] = (o3 + q).round(3).tolist()
    json.dump(h, open(j, "w"))

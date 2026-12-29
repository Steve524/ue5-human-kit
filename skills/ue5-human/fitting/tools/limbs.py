"""limbs.py <who..>: widths in the front and side view, drawing against render, both as parts of the height from sole to chin (x100)"""

import sys, json, numpy as np, cv2


def mask(im):
    bg = np.median(np.concatenate([im[:40].reshape(-1, 3), im[:, :6].reshape(-1, 3)]), 0)
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(int)
    b = cv2.cvtColor(np.uint8([[bg]]), cv2.COLOR_BGR2LAB)[0, 0].astype(int)
    d = np.abs(lab - b)
    m = ((d[..., 0] * 0.7 + d[..., 1] * 1.6 + d[..., 2] * 1.6) > 24).astype("u1")
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3)))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5)))


def segs(r):
    d = np.diff(np.r_[0, r.astype(int), 0])
    a, b = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    return [(x, y) for x, y in zip(a, b) if y - x > 4]


if __name__ == "__main__":
    for w in sys.argv[1:]:
        J = json.load(open(f"fit_{w}.json"))["handles"]
        H = json.load(open(f"{w}_tall.json"))
        top = max(v[2] for v in J.values())
        ref = cv2.imread(f"refs/{w}_body.png")
        m = mask(ref)
        cols = m[: int(len(m) * 0.9)].sum(0) > 14
        q = []
        g = segs(cv2.morphologyEx(cols.astype("u1")[None], cv2.MORPH_CLOSE, np.ones((1, 9)))[0])
        g = sorted(g, key=lambda s: s[0] - s[1])[:4]
        g = sorted(g)
        print(w, "figures", g)
        for name, (x0, x1), v in (("front", g[0], "front"), ("side", g[2], "side")):
            a = m[:, x0 - 3 : x1 + 3]
            r = mask(cv2.imread(f"shots/body_{w}_{v}.png"))
            ya, yr = [np.nonzero(k.sum(1) > 3)[0] for k in (a, r)]
            ta, tr = ya[-1] - ya[0], yr[-1] - yr[0]
            print(name, "tall px", ta, tr)
            for h in (
                0.97,
                0.93,
                0.9,
                0.87,
                0.84,
                0.8,
                0.76,
                0.72,
                0.68,
                0.64,
                0.6,
                0.56,
                0.52,
                0.48,
                0.44,
                0.4,
                0.35,
                0.3,
                0.25,
                0.2,
                0.12,
                0.05,
            ):
                o = []
                for k, y0, t in ((a, ya[-1], ta), (r, yr[-1], tr)):
                    s = segs(k[int(y0 - h * 0.86 * t)])
                    c = np.nonzero(k[int(y0 - 0.95 * t)])[0].mean() if name == "front" else 0
                    o.append(
                        " ".join(
                            f"{(p - c) / t * 100 / 0.86:.1f}:{(e - c) / t * 100 / 0.86:.1f}"
                            if name == "front"
                            else f"{(e - p) / t * 100 / 0.86:.1f}"
                            for p, e in s
                        )
                    )
                print(f"{h:.2f}  {o[0]:<44}| {o[1]}")

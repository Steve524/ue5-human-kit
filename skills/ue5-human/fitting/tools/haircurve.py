"""haircurve.py <who..>: what Unreal makes of the hair colours handed to it, measured on the last portraits with hair (review/hair/<who>_face.png: front, three, side), and the inverse of that as hair/<who>_curve.json for groom.py. x: log colour wanted, y: log colour to hand in, blue green red. Portraits must show the groom of the last groom.py run and the present curve."""

import sys, os, json, numpy as np, cv2

lin = lambda c: np.where(c > 10.3, ((c / 255 + 0.055) / 1.055) ** 2.4, c / 255 / 12.92)
for w in [a for a in sys.argv[1:] if a != "dry"]:
    T = cv2.imread(f"hd/{w}_face_try.jpg")
    h = T.shape[0] // 2
    M_ = cv2.imread(f"hd/{w}_face_try_m.png", 0)
    st = cv2.imread(f"review/hair/{w}_face.png")
    A, B = [], []
    f = f"hair/{w}_curve.json"
    old = json.load(open(f))
    for i in range(3):
        sl = slice(i * 1200, (i + 1) * 1200)
        t = T[h + 160 :, sl].astype("f4")
        mt = (
            cv2.erode(
                cv2.morphologyEx(
                    cv2.morphologyEx((M_[h + 160 :, sl] > 0).astype("u1"), cv2.MORPH_CLOSE, np.ones((5, 5))),
                    cv2.MORPH_OPEN,
                    np.ones((9, 9)),
                ),
                np.ones((45, 45)),
            )
            > 0
        )
        mt[950:] = 0
        p = cv2.resize(st[:, i * 700 : (i + 1) * 700], (1200, 1200)).astype("f4")
        b = lambda q: cv2.GaussianBlur(lin(q).astype("f4"), (0, 0), 9)
        A.append(b(t)[mt][::25])
        B.append(b(p)[mt][::25])
    a, b = np.concatenate(A), np.concatenate(B)
    g = np.stack([np.interp(np.log(a[:, c] + 1e-5), old["x"], old["y"][c]) for c in range(3)], 1)
    b = np.log(b + 1e-5)
    x = np.linspace(-9, 0, 46)
    ys = []
    rep = []
    for c in range(3):
        G, Bc = g[:, c], b[:, c]
        q = np.arange(5, 96, 5)
        gq, bq = np.percentile(G, q), np.percentile(Bc, q)
        k = float(np.clip(np.std(Bc) / max(np.std(G), 1e-3), 0.6, 1.2))
        r = np.corrcoef(G, Bc)[0, 1]
        off = np.median(Bc - k * G)
        ys.append(((x - off) / k).clip(-9, 0.7).tolist())
        rep.append(
            (
                round(k, 2),
                round(float(off), 2),
                round(float(r), 2),
                round(float(np.median(Bc - np.log(a[:, c] + 1e-5))), 2),
            )
        )
    print(w, "slope, offset, likeness, render against wanted (log), blue green red:", rep)
    if "dry" not in sys.argv:
        json.dump(dict(x=x.tolist(), y=ys), open(f, "w"))

"""ward_seg.py [who..]: every outfit sheet cut into its four figures at twice the size, each pixel paper 0, hair 1, skin 2, cloth 4 (segmenter, then paper test). ward/<who>_<nn>_<view>.png and _c.png"""

import cv2, numpy as np, sys, os

sys.path[:0] = ["hd", ".", os.path.dirname(os.path.abspath(__file__))]
from masks import conf, paper
import limbs, fitnative
from roster import table
from roster import everybody
from pathlib import Path

N = {w: 1 + len(list((Path(table("drawings")[w]) / "outfits").glob("[0-9][0-9].png"))) for w in everybody()}
bald = "bald" in sys.argv
for w in [a for a in sys.argv[1:] if a != "bald" and not a.isdigit()] or N:
    for k in [0] if bald else [int(a) for a in sys.argv if a.isdigit()] or range(1, N.get(w, 1) + 1):
        D = table("drawings")[w]
        OB = f"{D}/outfits/{k:02d}-bald.png"
        im = cv2.imread(
            f"{D}/body-bald.png"
            if k == 0
            else f"{D}/body.png"
            if k == 1
            else OB
            if os.path.exists(OB)
            else f"{D}/outfits/{k:02d}.png"
        )
        ms = limbs.mask(im)
        row = (ms[: int(len(ms) * 0.9)].sum(0) > 14).astype("u1")[None]
        closed = (
            fitnative.morph_close(row, 9, 1)[0]
            if fitnative.LIB is not None
            else cv2.morphologyEx(row, cv2.MORPH_CLOSE, np.ones((1, 9)))[0]
        )
        g = sorted(
            sorted(
                limbs.segs(closed),
                key=lambda s: s[0] - s[1],
            )[:4]
        )
        R = []
        for v, (a, b) in zip(("front", "three", "side", "back"), g):
            q = im[:, max(a - 14, 0) : b + 14]
            q = cv2.resize(q, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            P = paper(q)
            h, W = q.shape[:2]
            Q = cv2.copyMakeBorder(q, 700, 700, 700, 700, cv2.BORDER_REPLICATE)
            p = np.zeros((6, h, W), "f4")
            n = np.zeros((h, W), "f4")
            for s, ys in ((1000, range(-60, h - 300, 350)), (700, range(-40, h - 200, 250))):
                for y in ys:
                    for x in {0 - 60, W // 2 - s // 2, W - s + 60}:
                        o = conf(Q, (x + 700, y + 700, s))[:, 700 : 700 + h, 700 : 700 + W]
                        on = np.zeros((h, W), "f4")
                        on[max(y + 30, 0) : y + s - 30, max(x + 30, 0) : x + s - 30] = 1
                        p += o * on
                        n += on
            c = p.argmax(0).astype("u1")
            c[c == 3] = 2
            c[(c == 5)] = 4
            c[(P < 13)] = 0
            c[(c == 0) & (P > 26)] = 9
            cv2.imwrite(f"ward/{w}_{k:02d}_{v}.png", q)
            cv2.imwrite(f"ward/{w}_{k:02d}_{v}_c.png", c)
            z = q.copy()
            for i, col in ((1, (255, 0, 255)), (4, (0, 200, 0)), (9, (0, 0, 255))):
                z[c == i] = z[c == i] * 0.55 + np.array(col) * 0.45
            R.append(z)
        cv2.imwrite(
            f"ward/{w}_{k:02d}_look.jpg",
            cv2.resize(np.hstack([R[0], R[3]]), None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA),
        )
        print(w, k, [r.shape for r in R])

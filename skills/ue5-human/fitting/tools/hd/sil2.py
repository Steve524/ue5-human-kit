"""sil2.py <who..> [tag]: her outline on the sculpting sheet (outline only) against the model's, cm; writes hd/<who>_out.json: per view, rows [z, drawn runs, model runs]. Model and drawing share sole height, scale is set by the chin-to-sole ratio of the front view."""

import cv2, numpy as np, json, sys, os

sys.path[:0] = [".", ".", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import limbs, fitnative
from roster import table

tag = "baldb"
PC = 7.51
for W in sys.argv[1:]:
    im = cv2.imread(table("drawings")[W] + "/body-bald-sculpt.png")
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
    O = {}
    SC = None
    for v, (x0, x1) in zip(("front", "three", "side", "back"), g):
        f = f"shots/{tag}_{W}_{v}.png"
        r = cv2.imread(f)
        if r is None:
            continue
        mr = limbs.mask(r)
        m = ms[:, max(x0 - 8, 0) : x1 + 8]
        ya, yr = [np.nonzero(k.sum(1) > 3)[0] for k in (m, mr)]
        if SC is None:
            SC = (yr[-1] - yr[0]) / (ya[-1] - ya[0])  # both bald: sole to crown
        s = SC
        A = np.float32([[s, 0, 0], [0, s, yr[-1] - s * ya[-1]]])
        q = (
            (fitnative.warp_affine(m, A, (int(m.shape[1] * s), 1300), nearest=True) > 0.5).astype("u1")
            if fitnative.LIB is not None
            else cv2.warpAffine(m, A, (int(m.shape[1] * s), 1300))
        )
        rows = range(yr[0] + 20, yr[-1] - 30)
        ext = lambda M: np.array(
            [np.nonzero(M[y])[0][[0, -1]] if M[y].any() else (np.nan,) * 2 for y in rows]
        )
        a, b = ext(q), ext(mr)
        n = len(a)
        d = (
            np.nanmedian((a.mean(1) - b.mean(1))[int(n * 0.55) :])
            if v == "side"
            else np.nanmedian((a.mean(1) - b.mean(1))[: int(n * 0.15)])
        )
        q = (
            (fitnative.warp_affine(q, np.float32([[1, 0, -d], [0, 1, 0]]), (720, 1300), nearest=True) > 0.5).astype("u1")
            if fitnative.LIB is not None
            else cv2.warpAffine(q, np.float32([[1, 0, -d], [0, 1, 0]]), (720, 1300))
        )
        T = []
        for z in range(4, 170, 2):
            y = int(650 - (z - 84) * PC)
            run = lambda M: [
                (round((p - 360) / PC, 1), round((e - 360) / PC, 1)) for p, e in limbs.segs(M[y])
            ]
            T.append([z, run(q), run(mr)])
        O[v] = T
        o = np.zeros((1300, 720, 3), "u1") + 255
        o[(q > 0) & (mr > 0)] = 200
        o[(q > 0) & (mr == 0)] = (60, 60, 230)
        o[(q == 0) & (mr > 0)] = (230, 120, 60)
        cv2.imwrite(f"hd/{W}_out_{v}.png", o)
        iou = ((q > 0) & (mr > 0)).sum() / ((q > 0) | (mr > 0)).sum()
        print(W, v, "scale", round(SC, 3), "overlap", iou.round(3))
    json.dump(O, open(f"hd/{W}_out.json", "w"))
    G = []
    for v in O:  # the outlines on a grid of 10 cm: red drawn only, blue hers only
        q = cv2.imread(f"hd/{W}_out_{v}.png")
        for z in range(0, 180, 10):
            y = int(650 - (z - 84) * PC)
            cv2.line(q, (0, y), (720, y), (30, 30, 200) if z % 50 == 0 else (150, 150, 150), 1)
            cv2.putText(q, str(z), (3, y - 4), 0, 0.5, (0, 0, 255), 1)
        for x in range(-40, 41, 10):
            cv2.line(q, (int(360 + x * PC), 0), (int(360 + x * PC), 1300), (150, 150, 150), 1)
        G.append(q)
    cv2.imwrite(f"shots/gridshape_{W}.jpg", np.hstack(G), [1, 90])

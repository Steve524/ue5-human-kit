"""which pixels of each drawing are hair (0..1), skin, cloth: segmenter coarse, colour fine"""

import cv2, numpy as np, mediapipe as mp, sys
import os
from mediapipe.tasks import python as T
from mediapipe.tasks.python import vision as V

sys.path.append(".")
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from roster import table
import fitnative

S = V.ImageSegmenter.create_from_options(
    V.ImageSegmenterOptions(
        base_options=T.BaseOptions(
            model_asset_buffer=open(os.environ["FIT_SEGMENTER"], "rb").read()
        ),
        output_confidence_masks=True,
        output_category_mask=False,
    )
)


def conf(im, box):
    """box x0,y0,size: probabilities 6 x h x w pasted back"""
    x, y, s = box
    h, w = im.shape[:2]
    q = cv2.copyMakeBorder(im, 400, 400, 400, 400, cv2.BORDER_REPLICATE)[
        y + 400 : y + 400 + s, x + 400 : x + 400 + s
    ]
    r = S.segment(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(q, cv2.COLOR_BGR2RGB).copy())
    ).confidence_masks
    o = np.zeros((6, h + 800, w + 800), "f4")
    for i in range(6):
        o[i, y + 400 : y + 400 + s, x + 400 : x + 400 + s] = cv2.resize(
            np.squeeze(r[i].numpy_view()), (s, s), interpolation=cv2.INTER_LINEAR
        )
    return o[:, 400 : 400 + h, 400 : 400 + w]


def paper(im):
    bg = np.median(np.concatenate([im[:12].reshape(-1, 3)]), 0)
    if fitnative.LIB is not None:
        lab = fitnative.bgr_to_lab(im)
        b = fitnative.bgr_to_lab(np.uint8([[bg]]))[0, 0]
        d = np.abs(fitnative.gauss2d_aniso(lab, 0.8) - b)
        return d[..., 0] * 0.7 + d[..., 1] * 1.6 + d[..., 2] * 1.6
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype("f4")
    b = cv2.cvtColor(np.uint8([[bg]]), cv2.COLOR_BGR2LAB)[0, 0].astype("f4")
    d = np.abs(cv2.GaussianBlur(lab, (0, 0), 0.8) - b)
    return d[..., 0] * 0.7 + d[..., 1] * 1.6 + d[..., 2] * 1.6


E_ = table("edges_hair")


def cut(im, box, p):
    """grabcut in a box from the coarse probabilities, hair against the rest"""
    H = p[1]
    P = paper(im)
    x0, y0, x1, y1 = box
    m = np.full(H.shape, cv2.GC_PR_BGD, "u1")
    m[H > 0.5] = cv2.GC_PR_FGD
    m[H > 0.93] = cv2.GC_FGD
    m[(H < 0.03)] = cv2.GC_BGD
    m[P < 14] = cv2.GC_BGD
    q = im[y0:y1, x0:x1].copy()
    k = m[y0:y1, x0:x1].copy()
    b, f = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(q, k, None, b, f, 4, cv2.GC_INIT_WITH_MASK)
    o = np.zeros(H.shape, "u1")
    o[y0:y1, x0:x1] = (k == 1) | (k == 3)
    return o


if __name__ == "__main__":
    for w in sys.argv[1:]:
        im = cv2.imread(f"refs/{w}_face.png")
        e = E_[w]
        tot = np.zeros(im.shape[:2], "u1")
        lab = np.zeros(im.shape[:2], "u1")
        for i in range(3):
            q = im[:, e[i] : e[i + 1]]
            hh, ww = q.shape[:2]
            p = conf(q, ((ww - hh) // 2, 0, hh))
            tot[:, e[i] : e[i + 1]] = cut(q, (0, 0, ww, hh), p)
            lab[:, e[i] : e[i + 1]] = p.argmax(0)
        np.save(f"hd/{w}_face_hair.npy", tot)
        np.save(f"hd/{w}_face_lab.npy", lab)
        v = im.copy()
        v[tot > 0] = (v[tot > 0] * 0.4 + np.array([255, 0, 255]) * 0.6).astype("u1")
        cv2.imwrite(f"hd/{w}_face_m.jpg", cv2.resize(v, None, fx=0.6, fy=0.6))
        im = cv2.imread(f"refs/{w}_body.png")
        P = paper(im)
        cols = (P[:520] > 24).sum(0) > 10
        hd = np.zeros(im.shape[:2], "u1")
        lb = np.zeros(im.shape[:2], "u1")
        sys.path.insert(0, ".")
        import limbs

        row = (limbs.mask(im)[: int(len(im) * 0.9)].sum(0) > 14).astype("u1")[None]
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
        for a, b in g:
            tp = np.nonzero((P[:, a:b] > 24).sum(1) > 3)[0][0]
            c = int(np.nonzero((P[tp : tp + 90, a:b] > 24).sum(0) > 3)[0].mean()) + a
            s = table("hair_box")[w]
            pr = np.maximum(
                conf(im, (c - s // 2, max(tp - 15, -300), s)),
                conf(im, (c - 90, tp - 15, 180)) * np.array([1, 1, 1, 1, 1, 1])[:, None, None],
            )
            t = pr.argmax(0).astype("u1")
            bx = (max(c - s // 2, 0), max(tp - 15, 0), c + s // 2, tp - 15 + s)
            o = cut(im, bx, pr)
            hd |= o
            lb = np.where(
                np.arange(im.shape[1])[None] * 0 + 1
                & ((np.arange(im.shape[1]) >= a) & (np.arange(im.shape[1]) < b))[None]
                > 0,
                t,
                lb,
            )
        np.save(f"hd/{w}_body_hair.npy", hd)
        np.save(f"hd/{w}_body_lab.npy", lb)
        v = im.copy()
        v[hd > 0] = (v[hd > 0] * 0.4 + np.array([255, 0, 255]) * 0.6).astype("u1")
        cv2.imwrite(f"hd/{w}_body_m.jpg", v[:520])
    cv2.imwrite("z1.jpg", np.vstack([cv2.imread(f"hd/{w}_face_m.jpg") for w in sys.argv[1:]]))
    cv2.imwrite("z2.jpg", np.vstack([cv2.imread(f"hd/{w}_body_m.jpg") for w in sys.argv[1:]]))

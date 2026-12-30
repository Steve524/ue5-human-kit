"""iris.py <work>: the baked eye pictures (tex/<who>_T_EyeIrisL_BC.png and so on) painted as the portraits' irises are drawn: colour from pupil to rim read off refs/<who>_face.png (front view), the baked fibres kept as grain. Writes tex/<who>_iris<L|R>.png and _sclera<L|R>.png."""

import sys, os, numpy as np, cv2, mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from roster import table
import fitnative

os.chdir(sys.argv[1])
lin = lambda c: (c / 255.0) ** 2.2
sr = lambda c: np.clip(c, 0, 1) ** (1 / 2.2) * 255
END = table("edges_hair")  # where the front view ends in each sheet
WHITE = table("eye_white")  # white of the eye, blue green red
GAIN = 3.4  # the eye shader brightens the iris this much (measured: render over texture, linear)
D = vision.FaceLandmarker.create_from_options(
    vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=os.environ["FIT_LANDMARKER"])
    )
)
N = 24


def rim(g, x, y, R):
    """the finder's circle is a little wide: the one with the strongest step from iris to white at both sides"""
    a = np.radians(np.r_[np.arange(-20, 41, 5), np.arange(140, 201, 5)])
    at = lambda r, u, v: (
        fitnative.remap_2d(
            g.astype("f4"),
            (u + r * np.cos(a)).astype("f4")[None],
            (v + r * np.sin(a)).astype("f4")[None],
        )[0]
        if fitnative.LIB is not None
        else cv2.remap(
            g.astype("f4"),
            (u + r * np.cos(a)).astype("f4")[None],
            (v + r * np.sin(a)).astype("f4")[None],
            cv2.INTER_LINEAR,
        )[0]
    )
    return max(
        (
            (np.minimum(at(r * 1.1, u, v) - at(r * 0.88, u, v), 70).mean(), r, u, v)
            for r in R * np.arange(0.72, 1.08, 0.03)
            for u in x + np.arange(-4, 5)
            for v in y + np.arange(-4, 5)
        )
    )[1:]


for w in sys.argv[2:] or END:
    im = cv2.imread(f"refs/{w}_face.png")[:, : END[w][1]]
    p = D.detect(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(im, cv2.COLOR_BGR2RGB).copy())
    ).face_landmarks[0]
    L = np.array([[q.x * im.shape[1], q.y * im.shape[0]] for q in p])
    yy, xx = np.mgrid[: im.shape[0], : im.shape[1]]
    S = []
    for c, ri in ((468, [469, 470, 471, 472]), (473, [474, 475, 476, 477])):
        R, cx, cy = rim(
            cv2.GaussianBlur(im, (0, 0), 1).mean(2), *L[c], np.linalg.norm(L[ri] - L[c], axis=1).mean()
        )
        dx, dy = xx - cx, yy - cy
        r = np.hypot(dx, dy) / R
        low = dy > -0.15 * R
        S.append(np.array([np.median(im[(abs(r - (k + 0.5) / N) < 0.05) & low], 0) for k in range(N)]))
    prof = np.mean(S, 0)
    prof = prof * np.array(table("iris_tone")[w])
    m_ = prof.mean(1, keepdims=True)
    prof = np.clip(m_ + (prof - m_) * 1.0, 3, 250)
    prof[N - 3 :] = prof[N - 4] * np.array([0.75, 0.55, 0.4])[:, None]
    lum = prof.mean(1)
    pup = next((k for k in range(2, N) if lum[k] > 0.5 * (lum[:3].mean() + lum[N // 2 : N - 4].max())), 8) / N
    pup = float(np.clip(pup * 0.85, 0.24, 0.33))
    print(w, "pupil", round(pup, 2), "mid", prof[int(N * 0.65)][::-1].round(), "edge", prof[-2][::-1].round())
    for e in "LR":
        t = lin(cv2.imread(f"tex/{w}_T_EyeIris{e}_BC.png")[:, :, :3].astype("f4"))
        h, x = t.shape[:2]
        Y, X = np.mgrid[:h, :x]
        r = np.hypot(X / x - 0.5, Y / h - 0.5) / 0.465
        g = t.mean(2)
        f = np.clip(g / np.maximum(cv2.GaussianBlur(g, (0, 0), 40), 1e-5), 0.4, 2.2) ** 1.7
        f[r < 0.32] = 1
        c = (
            np.stack([np.interp(r, (np.arange(N) + 0.5) / N, lin(prof[:, k])) for k in range(3)], 2)
            / GAIN
            * f[..., None]
        )
        c *= np.clip((r - pup) / 0.05, 0, 1)[..., None]
        c *= (1 - 0.45 * np.clip((r - 0.78) / 0.2, 0, 1))[..., None] * (
            1 - 0.55 * np.clip((0.42 - Y / h) / 0.22, 0, 1)
        )[..., None]
        cv2.imwrite(f"tex/{w}_iris{e}.png", sr(c * (r < 1.01)[..., None]))
        t = lin(cv2.imread(f"tex/{w}_T_EyeSclera{e}_BC.png")[:, :, :3].astype("f4"))
        cv2.imwrite(f"tex/{w}_sclera{e}.png", sr(t * np.array(WHITE[w])))

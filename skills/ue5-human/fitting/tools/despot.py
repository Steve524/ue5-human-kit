"""despot.py <work> <who..>: brown spots that hair or shade left in the face paint, on her cheeks, forehead and beside her mouth, filled from the skin around them. Eyes, brows, nose, lips, moles stay. Changes tex/<who>_face_r9.png in place."""

import sys, os, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from roster import table
import fitnative

os.chdir(sys.argv[1])
st = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
S = 1024
LIN = lambda c: np.where(c > 10.3, ((np.maximum(c, 0) / 255 + 0.055) / 1.055) ** 2.4, c / 255 / 12.92)
SRGB = lambda c: np.where(c > 0.0031308, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055, c * 12.92) * 255
X = np.abs(np.linspace(0, 1, S) - 0.5)[None] * np.ones((S, 1))
Y = np.linspace(0, 1, S)[:, None] * np.ones((1, S))
for w in sys.argv[2:]:
    f = f"tex/{w}_face_r9.png"
    im = cv2.imread(f)
    N = len(im)
    if fitnative.LIB is not None:
        L = fitnative.srgb_to_lin_log(im, 2e-3)
    else:
        L = np.log(LIN(im.astype("f4")) + 2e-3).astype("f4")
    q = cv2.resize(L, (S, S), interpolation=cv2.INTER_AREA)
    top = table("despot_top")[w]
    side = table("despot_side")[w]
    if fitnative.LIB is not None:
        k = fitnative.despot_mask(S, top, side)
    else:
        eyes = (1 - st(0.235, 0.265, X)) * st(0.262, 0.285, Y) * (1 - st(0.395, 0.425, Y))
        mid = (1 - st(0.105, 0.135, X)) * st(0.34, 0.37, Y) * (1 - st(0.64, 0.66, Y))
        k = (
            st(top, top + 0.03, Y)
            * (1 - st(0.655, 0.675, Y))
            * (1 - st(side, side + 0.03, X))
            * (1 - eyes)
            * (1 - mid)
        )
    # what lies outside is left out of the count, so that hair and brows do not spread inwards
    lo = cv2.GaussianBlur(q, (0, 0), 6)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81))
    a = np.where((k > 0.4)[..., None], lo, -9.0)
    mx = cv2.dilate(a.astype("f4"), ker)
    b = np.where((k > 0.4)[..., None], mx, 9.0)
    cl = cv2.erode(b.astype("f4"), ker)
    d = np.where((k > 0.4)[..., None], np.clip(cl - lo - 0.03, 0, 0.7), 0).astype("f4")
    d = cv2.GaussianBlur(d, (0, 0), 7) * k[..., None].astype("f4")
    o = L + cv2.resize(d, (N, N), interpolation=cv2.INTER_CUBIC)
    if fitnative.LIB is not None:
        cv2.imwrite(f, fitnative.lin_log_to_srgb(o, 2e-3))
    else:
        cv2.imwrite(f, np.clip(SRGB(np.exp(o) - 2e-3), 0, 255).astype("u1"))
    print("spots filled", w, "most", d.max().round(2))

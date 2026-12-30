"""makeup.py <work> <who..>: the sharp liner of the character's own makeup map (Wardrobe/<Name>/face) over the skin painted from the portrait, whose liner is soft. Always starts from tex/<who>_face_plain.png; writes tex/<who>_face_base.png and the same place of _face_r9.png."""

import sys, os, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from roster import table
import fitnative

os.chdir(sys.argv[1])
LIN = lambda c: (np.maximum(c, 0) / 255) ** 2.2
SRGB = lambda c: np.clip(c, 0, 1) ** (1 / 2.2) * 255
LINER = table("liner")
for w in sys.argv[2:]:
    p = f"tex/{w}_face_plain.png"
    b = f"tex/{w}_face_base.png"
    if not os.path.exists(p):
        cv2.imwrite(p, cv2.imread(b))
    base_u8 = cv2.resize(cv2.imread(p), (4096, 4096), interpolation=cv2.INTER_CUBIC)
    s, h = LINER[w]
    tint = np.array([int(h[i : i + 2], 16) for i in (4, 2, 0)], np.float32)
    m = np.zeros((4096, 4096), "f4")
    if s:
        m = (
            cv2.resize(cv2.imread(f"{table('drawings')[w]}/face/mask-eyeliner.png", 0), (4096, 4096)).astype(
                "f4"
            )
            / 255
        )
        m = cv2.GaussianBlur(m, (0, 0), 2.2) * s
    if fitnative.LIB is not None:
        o = fitnative.gamma_blend(base_u8, m, tint) if s else base_u8
    else:
        im = LIN(base_u8.astype("f4"))
        if s:
            im = im * (1 - m[..., None]) + LIN(tint.astype(float)) * m[..., None]
        o = SRGB(im).astype("u1")
    cv2.imwrite(b, o)
    f = f"tex/{w}_face_r9.png"
    k = cv2.resize(np.load(f"ward/{w}_neck.npy"), (4096, 4096))[..., None]
    q = cv2.resize(cv2.imread(f), (4096, 4096))
    cv2.imwrite(f, (q * k + o * (1 - k)).astype("u1"))
    print("liner", w, (m > 0.1).mean())

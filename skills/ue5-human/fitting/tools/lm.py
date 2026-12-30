"""lm.py: face landmarks (MediaPipe, 478 points) of the three views of a sheet. lm.py <who..>: refs/<who>_face.png -> refs/<who>_lm.npz"""

import sys, numpy as np, cv2, mediapipe as mp
import os
from mediapipe.tasks import python as T
from mediapipe.tasks.python import vision as V

D = V.FaceLandmarker.create_from_options(
    V.FaceLandmarkerOptions(
        base_options=T.BaseOptions(model_asset_path=os.environ["FIT_LANDMARKER"]),
        num_faces=1,
        min_face_detection_confidence=0.1,
        min_face_presence_confidence=0.1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
)


def find(img):
    """478 x (x,y,z) in pixels of img, or None; tries paddings for tight or side views"""
    h, w = img.shape[:2]
    for s in (0, 0.25, 0.5):
        p = int(s * w)
        im = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_REPLICATE)
        r = D.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(im, cv2.COLOR_BGR2RGB).copy())
        )
        if r.face_landmarks:
            H, W = im.shape[:2]
            return (
                np.array([[q.x * W - p, q.y * H - p, q.z * W] for q in r.face_landmarks[0]]),
                r.facial_transformation_matrixes[0],
                {b.category_name: b.score for b in r.face_blendshapes[0]},
            )
    return None


if __name__ == "__main__":
    sys.path.append(".")
    from roster import table

    for who in sys.argv[1:]:
        im = cv2.imread(f"refs/{who}_face.png")
        e = table("edges_hair")[who]
        out = {}
        for k, n in enumerate(("front", "three", "side")):
            q = im[:, e[k] : e[k + 1]]
            r = find(q)
            if r is None:
                print(who, n, "none")
                continue
            P, M, b = r
            P[:, 0] += e[k]
            out[n] = P
            out[n + "_m"] = M
            iod = np.linalg.norm(P[468, :2] - P[473, :2])
            yaw = np.degrees(np.arctan2(M[0, 2], M[2, 2]))
            pit = np.degrees(np.arcsin(-M[1, 2]))
            print(
                who,
                n,
                "iris distance %.0f yaw %.0f pitch %.0f" % (iod, yaw, pit),
                {a: round(v, 2) for a, v in b.items() if v > 0.25},
            )
            for x, y in P[:, :2]:
                cv2.circle(im, (int(x), int(y)), 1, (0, 0, 255), -1)
        np.savez(f"refs/{who}_lm.npz", **out)
        cv2.imwrite(f"shots/lm_{who}.jpg", im)

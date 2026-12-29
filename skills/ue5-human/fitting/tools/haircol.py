"""median colour of the hair in render and drawing, by band, on the profile and front portraits"""

import sys, cv2, numpy as np

sys.path.append(".")
from roster import table

med = lambda im, b: np.median(im[b[1] : b[3], b[0] : b[2]].reshape(-1, 3), 0)[::-1].astype(int).tolist()
D = table("hair_spots_drawn")
R = table("hair_spots_render")
for w in sys.argv[1:]:
    f = cv2.imread(f"refs/{w}_face.png")
    a = cv2.imread(f"shots/port_{w}_front.png")
    s = cv2.imread(f"shots/port_{w}_side.png")
    print(w, "drawn", [med(f, b) for b in D[w]], "render", med(a, R[w][0]), med(s, R[w][1]), med(s, R[w][2]))

"""hd/grid.py <who>: the bald portrait beside hers, front and whole profile, on one grid (1 square = 50 px of a 1200 px portrait), with both outlines laid over each other: red drawn, blue hers. Needs shots/port_<who>_*.png without hair and refs/bald/<who>_face.png. Writes shots/grid_<who>.jpg."""

import sys, json, cv2, numpy as np

sys.path[:0] = [".", "."]
import lm
from roster import table

w = sys.argv[1]
S = 1200
sheet = cv2.imread(f"refs/bald/{w}_face.png")
E = table("edges_paint")[w]
EB = table("edges_bald")[w]
out = []


def mask(q):
    a = (np.abs(cv2.GaussianBlur(q, (0, 0), 1.5).astype(int) - np.median(q[:30].reshape(-1, 3), 0)).sum(2) > 45).astype(
        "u1"
    )
    a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((15, 15)))
    n, L, s, _ = cv2.connectedComponentsWithStats(a)
    return (L == 1 + np.argmax(s[1:, 4])).astype("u1")


K = 30.5
ID = dict(
    brow=[70, 63, 105, 66, 107],
    brow2=[300, 293, 334, 296, 336],
    eye=[33, 160, 158, 133, 153, 144, 33],
    eye2=[263, 387, 385, 362, 380, 373, 263],
    nose=[129, 98, 2, 327, 358],
    mouth=[61, 40, 0, 270, 291, 405, 17, 181, 61],
    jaw=[132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361],
)


def lines(q, P, c):
    for i in P.values():
        i = np.array(i, float).round().astype("i4")
        cv2.polylines(q, [i], False, c, 3, cv2.LINE_AA)
        [cv2.circle(q, tuple(map(int, t)), 5, c, -1, cv2.LINE_AA) for t in i]


def cam(yaw, pitch, at):  # as in project.py; 3 m off, 7.5 degrees wide
    a, p = np.radians([yaw, pitch])
    e = np.array(at) + 300 * np.array([np.sin(a) * np.cos(p), np.cos(a) * np.cos(p), np.sin(p)])
    f = (np.array(at) - e) / 300
    r = np.cross([0, 0, 1.0], f)
    r /= np.linalg.norm(r)
    u = np.cross(f, r)
    return lambda q: np.c_[
        S / 2 + (q - e) @ r * S / 2 / np.tan(np.radians(3.75)) / ((q - e) @ f),
        S / 2 - (q - e) @ u * S / 2 / np.tan(np.radians(3.75)) / ((q - e) @ f),
    ]


def ours(
    f=None,
):  # her own marks in profile: those of the front picture carried on to the mesh; and the crease of her jaw: the lowest place at each depth still facing outward
    X = np.fromfile(f or f"ward/posed_{w}_face_v.bin", "<f4").reshape(-1, 3).astype(float)
    T = np.fromfile(f"ward/posed_{w}_face_t.bin", "<i4").reshape(-1, 3)[
        np.fromfile(f"ward/posed_{w}_face_m.bin", "<i4") == 8
    ]
    V = json.load(open(f"views_{w}.json"))
    fw = json.load(open("posture.json"))[w]["fwd"]
    zt = json.load(open(f"fit_{w}.json"))["handles"]["64"][2] - 1.5
    F = cam(*V["front"], (0, 1 + fw, zt))
    B = cam(*V["side"], (0, fw, zt))
    p = lm.find(cv2.resize(cv2.imread(f"shots/port_{w}_front.png"), (S, S)))[0][:, :2]
    c = X[T].mean(1)
    c = c[c[:, 1] > fw + 3]
    pf = F(c)
    far = table("faces_left")[w]
    out = {}
    sd = B(np.zeros((1, 3)) + [[-9, fw, zt]])
    I = (
        dict(eye=[33], brow=[70, 63, 105], nose=[49, 129, 98], mouth=[61])
        if (np.median(F(c[c[:, 0] * np.sign(V["side"][0]) > 3])[:, 0]) < S / 2)
        else dict(eye=[263], brow=[300, 293, 334], nose=[279, 358, 327], mouth=[291])
    )
    for k, i in I.items():
        r = []
        for n in i:
            d = np.hypot(*(pf - p[n]).T)
            q = c[np.argsort(d)[:6]]
            r.append(q[q[:, 1] > q[:, 1].max() - 1.0].mean(0))
        out[k] = B(np.array(r))
    return out


for v in ("front", "side"):
    r = cv2.resize(cv2.imread(f"shots/port_{w}_{v}.png"), (S, S))
    if v == "front":
        d = sheet[:, : E[1]]
        a, b = (lm.find(i)[0][:468, :2] for i in (d, r))
        A = cv2.estimateAffinePartial2D(
            a[[33, 133, 362, 263, 2, 61, 291, 152, 17, 234, 454]],
            b[[33, 133, 362, 263, 2, 61, 291, 152, 17, 234, 454]],
            method=cv2.LMEDS,
        )[0]
    else:
        d = sheet[:, EB[2] :]
        A = np.array(np.load(f"tmp/lev_{w}.npz")["A"]) * S / 1000
    d = cv2.warpAffine(d, A, (S, S), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    o = cv2.addWeighted(d, 0.5, r, 0.5, 0)
    md, mr = mask(d), mask(r)
    for m, c in ((md, (40, 40, 220)), (mr, (220, 90, 30))):
        cv2.drawContours(o, cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, c, 3)
    if v == "front":
        pd, pr = ({k: p[i][:, :2] for k, i in ID.items()} for p in (lm.find(q)[0] for q in (d, r)))
    elif w in table("marks"):
        pd, pr = table("marks")[w], ours()
        print(
            "profile, hers minus drawn, cm (forward, down):",
            {k: tuple(((np.mean(pr[k], 0) - np.mean(pd[k], 0)) / K).round(2)) for k in pd if k != "jaw"},
        )
    else:
        pd = pr = {}
    if v == "front":
        print(
            "front, hers minus drawn, cm (right, down):",
            {k: tuple(((pr[k].mean(0) - pd[k].mean(0)) / K).round(2)) for k in pd},
        )
    d, r = d.copy(), r.copy()
    lines(o, pd, (40, 40, 220))
    lines(o, pr, (220, 90, 30))
    lines(d, pd, (40, 40, 220))
    lines(r, pr, (220, 90, 30))
    row = []
    for q in (d, r, o):
        q = q.copy()
        for k in range(0, S, 100):
            c = (30, 30, 200) if k % 100 == 0 else (120, 120, 120)
            cv2.line(q, (k, 0), (k, S), c, 1)
            cv2.line(q, (0, k), (S, k), c, 1)
        for k in range(100, S, 100):
            cv2.putText(q, str(k), (3, k - 4), 0, 0.6, (0, 0, 255), 2)
            cv2.putText(q, str(k), (k + 3, 18), 0, 0.6, (0, 0, 255), 2)
        row.append(q[:1100, 150:1150])
    out.append(np.hstack(row))
cv2.imwrite(
    f"shots/grid_{w}.jpg", cv2.resize(np.vstack(out), None, fx=0.7, fy=0.7, interpolation=cv2.INTER_AREA), [1, 88]
)

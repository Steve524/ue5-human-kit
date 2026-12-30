"""jawline.py <work> <who> [dry]: one soft edge from ear to chin. Creator's jaw turns under in two steps, which from the side reads as two or three lines; the band along the line given in roster `jawline` (y, z from the side, where she stands) is rounded, and the move added to heads/<who>.json as a "push3" lattice. Once per shape: every run rounds further."""

import sys, os, json, numpy as np
from scipy.sparse import coo_matrix, diags

R = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, R)
from roster import table
import fitnative


def put(f):  # another program may just be reading it
    import time

    for i in range(40):
        try:
            return os.replace(f + ".new", f)
        except OSError:
            time.sleep(0.25)
    raise OSError(f + " is held by another program")


W, w = sys.argv[1:3]
q = table("jawline")[w]
fn = f"{W}/ward/posed_{w}_face_v.bin"
r = lambda k, t: np.fromfile(f"{W}/ward/posed_{w}_face_{k}.bin", t)
st = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
V = r("v", "<f4").reshape(-1, 3).astype(float)
T = r("t", "<i4").reshape(-1, 3)[r("m", "<i4") == 8]
X, ix = np.unique(V.round(3), axis=0, return_inverse=True)
ix = ix.ravel()
t = ix[T]
E = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0)
l = 1 / np.maximum(np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1), 0.03)
A = coo_matrix((np.r_[l, l], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (len(X),) * 2).tocsr()
A = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1e-9)) @ A
L = np.array(q["line"], float)
s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
u = np.linspace(0, s[-1], 200)
L = np.c_[np.interp(u, s, L[:, 0]), np.interp(u, s, L[:, 1])]
if fitnative.LIB is not None:
    d = fitnative.nearest_2d(L, X[:, 1:])
else:
    from scipy.spatial import cKDTree

    d = cKDTree(L).query(X[:, 1:])[0]
k = (
    (1 - st(q["near"], q["far"], d))
    * st(q["side"], q["side"] + 1.5, abs(X[:, 0]))
    * (1 - st(q["top"] - 0.8, q["top"] + 0.3, X[:, 2]))
    * (abs(X[:, 0]) < 11)
    * (np.bincount(E.ravel(), minlength=len(X)) > 0)
)
Y = X.copy()
h = np.median(1 / l[(k[E] > 0.5).all(1)])
iters = int(2 * (q["round"] / h) ** 2)
if fitnative.LIB is not None:
    Y = fitnative.laplacian_smooth(A.indptr, A.indices, A.data, k, iters, X)
else:
    for _ in range(iters):
        Y += 0.5 * k[:, None] * (A @ Y - Y)  # as far as `round` cm
D = Y - X
print(
    w,
    "points",
    (k > 0.1).sum(),
    "spacing",
    h.round(2),
    "moved at most",
    np.linalg.norm(D, axis=1).max().round(2),
    "outwards",
    (D[:, 0] * np.sign(X[:, 0]))[k > 0.5].min().round(2),
    (D[:, 0] * np.sign(X[:, 0]))[k > 0.5].max().round(2),
)
on = np.nonzero(np.bincount(E.ravel(), minlength=len(X)))[0]
o = np.floor(X[k > 0.02].min(0) - 1)
g_ = 0.4
n = np.ceil((X[k > 0.02].max(0) + 1 - o) / g_).astype(int) + 1
G = np.stack(np.meshgrid(*[np.arange(i) for i in n], indexing="ij"), -1).reshape(-1, 3) * g_ + o
if fitnative.LIB is not None:
    F = fitnative.idw_lattice(X[on], D[on], G, 8, 0.08)
else:
    from scipy.spatial import cKDTree

    dd, j = cKDTree(X[on]).query(G, k=8)
    wt = 1 / (dd + 0.08) ** 2
    F = (D[on][j] * wt[..., None]).sum(1) / wt.sum(1)[:, None]
(V + D[ix]).astype("<f4").tofile(f"{W}/tmp/jaw_v.bin")
if "dry" not in sys.argv:
    f = f"{R}/heads/{w}.json"
    H = json.load(open(f))
    H.setdefault("push3", []).append(
        dict(
            f=json.load(open(R + "/posture.json"))[w]["fwd"],
            o=o.tolist(),
            s=g_,
            grid=F.reshape(*n, 3).round(3).tolist(),
        )
    )
    json.dump(H, open(f + ".new", "w"))
    put(f)
    print("lattice", n, "added")

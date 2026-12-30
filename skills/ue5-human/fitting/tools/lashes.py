def lashes():
    """Lashes along the lash cards of the face mesh (they sit on her reshaped lids, one card for each lash): root at the low end of the card's picture, tip at the high end"""
    f = f"ward/posed_{W}_face"
    V = np.fromfile(f + "_v.bin", "<f4").reshape(-1, 3).astype(float)
    T = np.fromfile(f + "_t.bin", "<i4").reshape(-1, 3)
    k = np.fromfile(f + "_m.bin", "<i4") == 5
    uv = np.fromfile(f + "_uv.bin", "<f4").reshape(-1, 3, 2)[k]
    T = T[k]
    e = np.concatenate([T[:, :2], T[:, 1:]])
    try:
        import fitnative
    except ImportError:
        fitnative = None
    if fitnative is not None and fitnative.LIB is not None:
        c = fitnative.connected_components(len(V), e[:, 0], e[:, 1])[1][T[:, 0]]
    else:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        c = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(V), len(V))), False)[1][
            T[:, 0]
        ]
    long, n_ = table("lashes")[W]
    t = np.linspace(0, 1, K)[:, None]
    out = []
    r = np.random.default_rng(9)
    mid = np.median(V[T].reshape(-1, 3)[:, 2])
    for i in np.unique(c):
        q = V[T[c == i]].reshape(-1, 3)
        v = uv[c == i].reshape(-1, 2)[:, 1]
        v = (v - v.min()) / max(np.ptp(v), 1e-6)
        u = uv[c == i].reshape(-1, 2)[:, 0]
        u = (u - u.min()) / max(np.ptp(u), 1e-6) - 0.5
        A = np.c_[np.ones(len(v)), v, v * v if len(np.unique(v.round(2))) > 2 else v * 0, u]
        co = np.linalg.lstsq(A, q, rcond=1e-4)[0]
        up = np.ptp(uv[c == i][..., 1]) > 0.105 and q[:, 2].max() > mid
        l0 = (long if up else 0.85) * r.uniform(0.78, 1.1)
        m_ = n_ if up else 1
        for s_ in range(m_):  # one lash of several hairs that meet at its tip
            l = l0 * (1 - 0.05 * s_ / m_)
            j = ((s_ + 0.5) / m_ - 0.5) * 1.3
            x = co[0] + co[1] * t * l + co[2] * (t * l) ** 2 + co[3] * j * (1 - t)
            d = np.linalg.norm(x[-1] - x[0])
            x = x + np.array([0, 0, 1.0]) * (0.22 * d * t**2 if up else 0)
            a_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
            to = min(a_[-1], (0.88 if up else 0.42) * r.uniform(0.75, 1.1))
            x = np.stack([np.interp(np.linspace(0, to, K), a_, x[:, k_]) for k_ in range(3)], 1)
            out.append(x)  # never longer than real ones: the curve run on past the card reached her brows
    return np.array(out)

"""Parity tests for compiled Blood fitnative kernels against numpy/scipy/OpenCV fallbacks."""

import importlib.util
from pathlib import Path
import runpy

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("scipy")
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d, map_coordinates, median_filter
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

TOOLS = Path(__file__).resolve().parents[1] / "skills/ue5-human/fitting/tools"


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, TOOLS / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fitnative = _load("_test_fitnative", "fitnative.py")
fit_raster = _load("_test_fit_raster", "raster.py")
limbs = _load("_test_fit_limbs", "limbs.py")
outline = _load("_test_fit_outline", "outline.py")

topo = runpy.run_path(str(TOOLS / "topology.py"))
needs_lib = pytest.mark.skipif(fitnative.LIB is None, reason="fitnative shared library not built")


def _st(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


@needs_lib
def test_modules_load_fitnative():
    assert fit_raster._NATIVE is not None
    assert topo["_NATIVE"] is not None
    assert limbs._NATIVE is not None
    assert outline._NATIVE is not None


@needs_lib
def test_tree_nearest_tri_pt_knn_2d_ball():
    rng = np.random.default_rng(11)
    # nearest_tri
    p = rng.random((60, 3), np.float32)
    corners = rng.integers(0, 60, (180, 3)).astype(np.int32)
    spots = rng.uniform(-0.3, 1.3, (200, 3)).astype(np.float32)
    out = fitnative.nearest_tri(p, corners, spots)
    at = (
        p[corners[out[:, 0].astype(int)]]
        * np.stack([1 - out[:, 1] - out[:, 2], out[:, 1], out[:, 2]], 1)[..., None]
    ).sum(1)
    assert np.allclose(np.linalg.norm(at - spots, axis=1), out[:, 3], atol=1e-5)

    # nearest_pt
    cloud = rng.uniform(-10, 10, (500, 3)).astype(np.float32)
    queries = rng.uniform(-12, 12, (250, 3)).astype(np.float32)
    d_b, i_b = fitnative.nearest_pt(cloud, queries)
    d_s, i_s = cKDTree(cloud).query(queries)
    assert np.allclose(d_b, d_s, atol=1e-4)
    assert np.array_equal(i_b, i_s)

    # knn_pt
    dk_b, ik_b = fitnative.knn_pt(cloud, queries[:80], 8)
    dk_s, ik_s = cKDTree(cloud).query(queries[:80], k=8)
    assert np.allclose(dk_b, dk_s, atol=1e-4)
    assert np.array_equal(ik_b, ik_s)

    # nearest_2d
    curve = rng.uniform(-10, 10, (200, 2)).astype(np.float32)
    q2 = rng.uniform(-12, 12, (150, 2)).astype(np.float32)
    assert np.allclose(fitnative.nearest_2d(curve, q2), cKDTree(curve).query(q2)[0], atol=1e-4)

    # ball_nearest_2d (solve.py:under)
    pts2 = rng.uniform(0, 100, (400, 2)).astype(np.float32)
    deps = rng.uniform(10, 30, 400).astype(np.float32)
    qp = rng.uniform(-5, 105, (40, 2)).astype(np.float32)
    rb, rf, band = 5.0, 12.0, 0.8
    got = fitnative.ball_nearest_2d(pts2, deps, qp, rb, rf, band)
    kt = cKDTree(pts2)
    exp = np.full(len(qp), -1, np.int32)
    for i, pq in enumerate(qp):
        c = kt.query_ball_point(pq, rb)
        if not c:
            dd, c0 = kt.query(pq)
            c = [c0] if dd < rf else []
        if c:
            c = np.array(c)
            near = c[deps[c] < deps[c].min() + band]
            exp[i] = near[np.linalg.norm(pts2[near] - pq, axis=1).argmin()]
    assert np.array_equal(got, exp)

    # Trap error propagation check
    with pytest.raises(RuntimeError, match="fit_nearest_tri"):
        fitnative.nearest_tri(p, corners + 100, spots)


@needs_lib
def test_raster_bit_exact_parity():
    rng = np.random.default_rng(23)
    w, h, deep = 64, 48, 3
    image = rng.random((h, w, deep), np.float32)
    xy = rng.uniform(-6, 70, (90, 2)).astype(np.float32)
    corners = np.arange(90).reshape(-1, 3)
    values = rng.random((90, deep), np.float32)
    high = np.repeat(rng.random(30, np.float32), 3)
    uv = rng.uniform(-0.1, 1.1, (80, 2))
    seen = image[..., 0] > 0.75

    fast = [
        fit_raster.draw(xy, corners, (w, h), values),
        fit_raster.draw(xy, corners, (w, h), values, high),
        (fit_raster.spread(image, seen, 5),),
        (fit_raster.blur(image, 2.2),),
        (fit_raster.sample(image, uv), fit_raster.sample(image, uv.astype(np.float32))),
    ]
    saved = fit_raster._NATIVE
    try:
        fit_raster._NATIVE = None
        slow = [
            fit_raster.draw(xy, corners, (w, h), values),
            fit_raster.draw(xy, corners, (w, h), values, high),
            (fit_raster.spread(image, seen, 5),),
            (fit_raster.blur(image, 2.2),),
            (fit_raster.sample(image, uv), fit_raster.sample(image, uv.astype(np.float32))),
        ]
    finally:
        fit_raster._NATIVE = saved

    for fp, sp in zip(fast, slow):
        for a, b in zip(fp, sp):
            assert np.array_equal(a, b)


@needs_lib
def test_interp_and_lattices_parity():
    tx = np.array([-4.0, -2.0, 0.0, 1.5, 4.0])
    ty = np.array([0.0, 0.4, 0.9, 0.2, -0.3])
    qx = np.linspace(-5.0, 5.0, 200)
    exp_p = PchipInterpolator(tx, ty)(np.clip(qx, tx[0], tx[-1]))
    assert np.allclose(fitnative.pchip(tx, ty, qx), exp_p, atol=1e-12)

    o = np.array([-10.0, -4.0, 150.0])
    n = np.array([12, 8, 10], dtype=np.int32)
    step, e, ey, tip, wing = 1.8, 154.0, 2.0, 9.0, 2.1
    G = np.stack(np.meshgrid(*[np.arange(i) for i in n], indexing="ij"), -1).reshape(-1, 3) * step + o
    u = G[:, 2] - e
    pc = np.where((u > tx[0]) & (u < tx[-1]), PchipInterpolator(tx, ty)(np.clip(u, tx[0], tx[-1])), 0)

    # ear_move
    exp_ear = np.zeros_like(G)
    y = G[:, 1] - ey
    exp_ear[:, 2] = pc * _st(5.2, 6.8, np.abs(G[:, 0])) * _st(-5.5, -3.0, y) * (1 - _st(2.2, 5.5, y))
    assert np.allclose(fitnative.ear_move_lattice(o, n, step, e, ey, tx, ty), exp_ear.reshape(*n, 3), atol=1e-12)

    # head_wide
    exp_hw = np.zeros_like(G)
    exp_hw[:, 0] = np.sign(G[:, 0]) * pc * _st(3.0, 6.5, np.abs(G[:, 0]))
    assert np.allclose(fitnative.head_wide_lattice(o, n, step, e, tx, ty), exp_hw.reshape(*n, 3), atol=1e-12)

    # nose_wide
    exp_nw = np.zeros_like(G)
    a = np.abs(G[:, 0])
    exp_nw[:, 0] = (
        np.sign(G[:, 0]) * np.minimum(a, wing) * pc * (1 - _st(wing * 1.05, wing * 2.0, a)) * _st(tip - 6.0, tip - 4.0, G[:, 1])
    )
    assert np.allclose(fitnative.nose_wide_lattice(o, n, step, e, tip, wing, tx, ty), exp_nw.reshape(*n, 3), atol=1e-12)

    # gauss1d & nape_shift
    rng = np.random.default_rng(5)
    sig_in = rng.normal(0, 3, 60)
    assert np.allclose(fitnative.gauss1d(sig_in, 1.2), gaussian_filter1d(sig_in, 1.2), atol=1e-12)

    Z = np.arange(140.0, 162.0, 0.5)
    back = -8.0 - 0.1 * (Z - 140.0) + np.sin(Z * 0.4) * 0.5
    zn, span, sigma = 158.0, 18.5, 1.2
    yn, yb = float(np.interp(zn, Z, back)), float(np.interp(zn - span, Z, back))
    uu = np.clip((zn - Z) / span, 0, 1)
    want = np.where(Z < zn, yn + (yb - yn) * uu * uu * (3 - 2 * uu), back)
    exp_nape = gaussian_filter1d(want - back, sigma) * np.clip((Z - Z[0]) / 2, 0, 1)
    assert np.allclose(fitnative.nape_shift(Z, back, zn, span, sigma), exp_nape, atol=1e-12)


@needs_lib
def test_mesh_ops_parity():
    rng = np.random.default_rng(41)
    # Laplacian smooth on a small grid graph
    nv = 100
    eu = np.arange(nv - 1)
    ev = np.arange(1, nv)
    w = rng.uniform(0.5, 2.0, nv - 1)
    A = coo_matrix((np.r_[w, w], (np.r_[eu, ev], np.r_[ev, eu])), (nv, nv)).tocsr()
    A = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1e-9)) @ A
    X = rng.normal(0, 5, (nv, 3))
    k = rng.uniform(0, 1, nv)
    Y_exp = X.copy()
    for _ in range(15):
        Y_exp += 0.5 * k[:, None] * (A @ Y_exp - Y_exp)
    Y_got = fitnative.laplacian_smooth(A.indptr, A.indices, A.data, k, 15, X)
    assert np.allclose(Y_got, Y_exp, atol=1e-12)

    # IDW lattice
    pts = rng.uniform(-5, 5, (120, 3)).astype(np.float32)
    disp = rng.normal(0, 0.5, (120, 3))
    gpts = rng.uniform(-6, 6, (50, 3)).astype(np.float32)
    dd, jj = cKDTree(pts).query(gpts, k=8)
    wt = 1 / (dd + 0.08) ** 2
    exp_idw = (disp[jj] * wt[..., None]).sum(1) / wt.sum(1)[:, None]
    assert np.allclose(fitnative.idw_lattice(pts, disp, gpts, 8, 0.08), exp_idw, atol=1e-6)

    # Vertex normals
    verts = rng.normal(0, 1, (30, 3))
    tris = rng.integers(0, 30, (60, 3)).astype(np.int32)
    exp_n = np.zeros_like(verts)
    fn = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    [np.add.at(exp_n, tris[:, i], fn) for i in range(3)]
    exp_n /= np.linalg.norm(exp_n, axis=1, keepdims=True) + 1e-9
    if ((verts - verts.mean(0)) * exp_n).sum() < 0:
        exp_n = -exp_n
    assert np.allclose(fitnative.vertex_normals(verts, tris), exp_n, atol=1e-12)

    # Perspective projection
    r = np.array([1.0, 0.0, 0.0])
    u = np.array([0.0, 0.0, 1.0])
    f = np.array([0.0, -1.0, 0.0])
    t = np.array([0.0, 2.0, 150.0])
    dist, k_, m_ = 300.0, 0.05, 600.0
    d = verts - t
    s = dist / (dist + d @ f)
    exp_xy = np.stack([m_ + (d @ r) * s / k_, m_ - (d @ u) * s / k_], -1)
    exp_dep = d @ f
    got_xy, got_dep = fitnative.project_perspective(verts, r, u, f, t, dist, k_, m_)
    assert np.allclose(got_xy, exp_xy, atol=1e-12)
    assert np.allclose(got_dep, exp_dep, atol=1e-12)

    # Similar 2D
    a2 = rng.normal(0, 20, (50, 2))
    b2 = a2 @ np.array([[0.8, -0.6], [0.6, 0.8]]) * 1.3 + [5.0, -9.0] + rng.normal(0, 0.3, (50, 2))
    wt2 = rng.uniform(0.1, 2.0, 50)
    wn = wt2 / wt2.sum()
    ma, mb = (wn[:, None] * a2).sum(0), (wn[:, None] * b2).sum(0)
    x_, y_ = a2 - ma, b2 - mb
    cc = (wn * (x_ * y_).sum(1)).sum()
    ss = (wn * (x_[:, 0] * y_[:, 1] - x_[:, 1] * y_[:, 0])).sum()
    nn = (wn * (x_ * x_).sum(1)).sum()
    M = np.array([[cc, -ss], [ss, cc]]) / nn
    exp_sim = (a2 - ma) @ M.T + mb
    assert np.allclose(fitnative.similar_2d(a2, b2, wt2), exp_sim, atol=1e-12)


@needs_lib
def test_color_and_inpaint_parity():
    rng = np.random.default_rng(77)
    im = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    LIN = lambda c: np.where(c > 10.3, ((np.maximum(c, 0) / 255 + 0.055) / 1.055) ** 2.4, c / 255 / 12.92)
    SRGB = lambda c: np.where(c > 0.0031308, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055, c * 12.92) * 255

    log_exp = np.log(LIN(im.astype("f4")) + 2e-3).astype("f4")
    log_got = fitnative.srgb_to_lin_log(im, 2e-3)
    assert np.allclose(log_got, log_exp, atol=1e-5)

    back_exp = np.clip(SRGB(np.exp(log_exp) - 2e-3), 0, 255).astype("u1")
    back_got = fitnative.lin_log_to_srgb(log_got, 2e-3)
    assert np.max(np.abs(back_got.astype(int) - back_exp.astype(int))) <= 1

    # gamma_blend
    mask = rng.random((64, 64), np.float32)
    tint = np.array([20.0, 40.0, 60.0], np.float32)
    gm_exp = (np.clip((np.maximum(im.astype("f4"), 0) / 255) ** 2.2 * (1 - mask[..., None]) + (tint / 255) ** 2.2 * mask[..., None], 0, 1) ** (1 / 2.2) * 255).astype("u1")
    gm_got = fitnative.gamma_blend(im, mask, tint)
    assert np.max(np.abs(gm_got.astype(int) - gm_exp.astype(int))) <= 1

    # laplace_inpaint
    h_mask = np.zeros((32, 32), bool)
    h_mask[10:20, 10:22] = True
    valid = np.ones((32, 32), bool)
    valid[:, :3] = False
    img_f = rng.random((32, 32, 3), np.float32)
    b = img_f.copy()
    for _ in range(25):
        p_ = np.pad(b, ((1, 1), (1, 1), (0, 0)), mode="edge")
        w_ = np.pad(valid.astype("f4"), 1, mode="edge")[..., None]
        s_ = p_[:-2, 1:-1] * w_[:-2, 1:-1] + p_[2:, 1:-1] * w_[2:, 1:-1] + p_[1:-1, :-2] * w_[1:-1, :-2] + p_[1:-1, 2:] * w_[1:-1, 2:]
        c_ = w_[:-2, 1:-1] + w_[2:, 1:-1] + w_[1:-1, :-2] + w_[1:-1, 2:]
        b[h_mask] = (s_ / np.maximum(c_, 1e-3))[h_mask]
    got_inp = fitnative.laplace_inpaint(h_mask.astype(np.uint8), valid.astype(np.uint8), img_f, 25)
    assert np.allclose(got_inp, b, atol=1e-5)

    # neckflat_asym
    l2 = rng.uniform(-2.0, 0.0, (48, 48, 3)).astype(np.float32)
    d = np.clip(l2[:, ::-1] - l2, 0, 0.6)
    d = np.minimum(d, d.min(2, keepdims=True) + 0.12)
    X_ = np.abs(np.linspace(0, 1, 48) - 0.5)[None] * np.ones((48, 1))
    Y_ = np.linspace(0, 1, 48)[:, None] * np.ones((1, 48))
    k_ = _st(0.06, 0.12, Y_) * (1 - _st(0.62, 0.66, Y_)) * (1 - _st(0.28, 0.33, X_))
    k_ = k_ * (1 - (1 - _st(0.25, 0.28, X_)) * _st(0.25, 0.28, Y_) * (1 - _st(0.40, 0.43, Y_))) * (1 - (1 - _st(0.13, 0.16, X_)) * _st(0.33, 0.36, Y_))
    assert np.allclose(fitnative.neckflat_asym(l2), d * k_[..., None].astype("f4"), atol=1e-5)

    # despot_mask
    S = 64
    X_ = np.abs(np.linspace(0, 1, S) - 0.5)[None] * np.ones((S, 1))
    Y_ = np.linspace(0, 1, S)[:, None] * np.ones((1, S))
    eyes = (1 - _st(0.235, 0.265, X_)) * _st(0.262, 0.285, Y_) * (1 - _st(0.395, 0.425, Y_))
    mid = (1 - _st(0.105, 0.135, X_)) * _st(0.34, 0.37, Y_) * (1 - _st(0.64, 0.66, Y_))
    exp_dm = (_st(0.12, 0.15, Y_) * (1 - _st(0.655, 0.675, Y_)) * (1 - _st(0.38, 0.41, X_)) * (1 - eyes) * (1 - mid)).astype("f4")
    assert np.allclose(fitnative.despot_mask(S, 0.12, 0.38), exp_dm, atol=1e-6)


@needs_lib
def test_extra_ops_and_topology_parity():
    rng = np.random.default_rng(91)
    # median1d
    arr = rng.normal(0, 10, 50)
    assert np.allclose(fitnative.median1d(arr, 5), median_filter(arr, 5), atol=1e-12)

    # connected_components
    eu = np.array([0, 1, 3, 4, 6], np.int32)
    ev = np.array([1, 2, 4, 5, 7], np.int32)
    nc_got, lab_got = fitnative.connected_components(9, eu, ev)
    nc_exp, lab_exp = connected_components(coo_matrix((np.ones(len(eu)), (eu, ev)), (9, 9)), directed=False)
    assert nc_got == nc_exp
    assert np.array_equal(lab_got, lab_exp)

    # edt_2d
    m = (rng.random((45, 55)) > 0.2).astype(np.uint8)
    m[12, 18] = 0
    assert np.allclose(fitnative.edt_2d(m), distance_transform_edt(m), atol=1e-10)

    # map_coords_3d
    vol = rng.normal(0, 1, (8, 9, 10))
    coords = np.stack([rng.uniform(-1, 9, 40), rng.uniform(-1, 10, 40), rng.uniform(-1, 11, 40)], 1)
    assert np.allclose(fitnative.map_coords_3d(vol, coords), map_coordinates(vol, coords.T, order=1, mode="nearest"), atol=1e-12)

    # gauss2d
    img2 = rng.normal(0, 1, (40, 50)).astype(np.float32)
    assert np.allclose(fitnative.gauss2d(img2, 1.8), gaussian_filter(img2, 1.8), atol=1e-5)

    # topology.py remap parity
    comb = rng.normal(0, 10, (50, 3)).astype(np.float32)
    perm = rng.permutation(50)
    body = comb[perm] + rng.uniform(-1e-4, 1e-4, comb.shape).astype(np.float32)
    tris = rng.integers(0, 50, (30, 3)).astype(np.int32)
    tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])]
    got_t = topo["remap"](comb, body, tris)
    saved = topo["remap"].__globals__["_NATIVE"]
    try:
        topo["remap"].__globals__["_NATIVE"] = None
        exp_t = topo["remap"](comb, body, tris)
    finally:
        topo["remap"].__globals__["_NATIVE"] = saved
    assert np.array_equal(got_t, exp_t)


@needs_lib
def test_limbs_and_outline_fallback_parity():
    rng = np.random.default_rng(13)
    img = np.full((160, 320, 3), 240, dtype=np.uint8)
    for i in range(4):
        img[20:145, i * 80 + 20 : i * 80 + 60] = [30 + i * 25, 50, 110 + i * 15]
    img += rng.integers(0, 3, img.shape, dtype=np.uint8)

    lm_fast = limbs.mask(img)
    ol_fast = outline.cut(img, tol=20, white=True)
    saved_l, saved_o = limbs._NATIVE, outline._NATIVE
    try:
        limbs._NATIVE = None
        outline._NATIVE = None
        lm_slow = limbs.mask(img)
        ol_slow = outline.cut(img, tol=20, white=True)
    finally:
        limbs._NATIVE = saved_l
        outline._NATIVE = saved_o

    assert np.array_equal(lm_fast, lm_slow)
    assert np.array_equal(ol_fast, ol_slow)
    assert limbs.segs(lm_fast[80]) == [(i * 80 + 20, i * 80 + 60) for i in range(4)]
    assert outline.runs(ol_fast[80]) == [(i * 80 + 20, i * 80 + 60) for i in range(4)]

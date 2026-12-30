"""Parity & synthetic integration tests for extended Blood fitnative kernels
(geom.blood, solver.blood, pipeline.blood) and newly wired fitting scripts."""

import ast
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("scipy")
from scipy.ndimage import (
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter,
    gaussian_filter1d,
    map_coordinates,
    median_filter,
)
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg
from scipy.spatial import ConvexHull, cKDTree

TOOLS = Path(__file__).resolve().parents[1] / "skills/ue5-human/fitting/tools"


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, TOOLS / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fitnative = _load("_pipe_fitnative", "fitnative.py")
needs_lib = pytest.mark.skipif(fitnative.LIB is None, reason="fitnative shared library not built")


def _st(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def test_wired_modules_parse_and_reference_fitnative():
    expected = [
        "wardrobe.py",
        "groom.py",
        "facepaint.py",
        "props.py",
        "hairviews.py",
        "profile3.py",
        "heads3.py",
        "likeness3.py",
        "heads.py",
        "sheets.py",
        "tattoo.py",
        "sweep.py",
        "hairtone.py",
        "hairprev.py",
        "iris.py",
        "ward_seg.py",
        "hd/bald.py",
        "hd/masks.py",
        "hd/shape.py",
        "hd/sil2.py",
        "review/make.py",
    ]
    for rel in expected:
        p = TOOLS / rel
        src = p.read_text(encoding="utf-8")
        ast.parse(src, filename=str(p))
        assert "fitnative" in src, f"{rel} missing fitnative integration"


@needs_lib
def test_cc2d_and_stats():
    rng = np.random.default_rng(7)
    mask = (rng.random((48, 64)) > 0.65).astype(np.uint8)
    for conn in (4, 8):
        n_b, lab_b, stats_b = fitnative.cc2d_with_stats(mask, conn=conn)
        n_cv, lab_cv, stats_cv, _ = cv2.connectedComponentsWithStats(mask, connectivity=conn)
        assert n_b == n_cv
        # Component IDs may permute; verify exact partition & stats correspondence.
        assert np.array_equal(lab_b == 0, lab_cv == 0)
        for cid in range(1, n_b):
            pts = lab_b == cid
            cv_ids = np.unique(lab_cv[pts])
            assert len(cv_ids) == 1 and cv_ids[0] > 0
            assert np.array_equal(stats_b[cid], stats_cv[cv_ids[0]])


@needs_lib
def test_binary_fill_holes():
    rng = np.random.default_rng(13)
    m = np.zeros((40, 50), np.uint8)
    m[5:35, 5:45] = 1
    m[10:20, 10:22] = 0  # interior hole
    m[25:30, 30:38] = 0  # interior hole
    m[0:8, 20:25] = 0  # connected to border
    m[15:18, 14:16] = 1  # island inside hole
    m |= (rng.random((40, 50)) > 0.92).astype(np.uint8)
    assert np.array_equal(fitnative.binary_fill_holes(m), binary_fill_holes(m))


@needs_lib
def test_convex_hull_2d():
    rng = np.random.default_rng(21)
    pts = rng.normal(size=(120, 2))
    idx_b = fitnative.convex_hull_2d(pts)
    hull_sp = ConvexHull(pts)
    assert set(idx_b.tolist()) == set(hull_sp.vertices.tolist())
    # Verify CCW ordering via signed polygon area > 0
    hp = pts[idx_b]
    area2 = (hp[:, 0] * np.roll(hp[:, 1], -1) - np.roll(hp[:, 0], -1) * hp[:, 1]).sum()
    assert area2 > 0


@needs_lib
def test_sobel_and_morph_f32():
    rng = np.random.default_rng(31)
    img = rng.normal(size=(40, 52)).astype(np.float32)
    gx_b, gy_b = fitnative.sobel_2d(img)
    gx_cv = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy_cv = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    assert np.allclose(gx_b, gx_cv, atol=1e-4)
    assert np.allclose(gy_b, gy_cv, atol=1e-4)

    for dil in (False, True):
        got = fitnative.morph_f32(img, 5, 3, dil)
        ker = np.ones((3, 5), np.uint8)
        exp = cv2.dilate(img, ker) if dil else cv2.erode(img, ker)
        assert np.allclose(got, exp, atol=1e-6)


@needs_lib
def test_warp_affine_and_remap_2d():
    rng = np.random.default_rng(41)
    img = rng.uniform(0, 255, (40, 50, 3)).astype(np.float32)
    M = np.array([[0.9, -0.1, 4.0], [0.1, 0.95, 2.5]], dtype=np.float32)
    got_rep = fitnative.warp_affine(img, M, (48, 36), nearest=False, replicate=True)
    exp_rep = cv2.warpAffine(img, M, (48, 36), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # Interior pixels match closely (border rounding differs by <0.5 px at exact outer edge).
    assert np.allclose(got_rep[2:-2, 2:-2], exp_rep[2:-2, 2:-2], atol=1e-2)

    got_n = fitnative.warp_affine(img[..., 0], M, (48, 36), nearest=True, replicate=False, border_value=-1.0)
    exp_n = cv2.warpAffine(
        img[..., 0], M, (48, 36), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=-1.0
    )
    assert np.allclose(got_n[2:-2, 2:-2], exp_n[2:-2, 2:-2], atol=1e-5)

    mx = rng.uniform(1.0, 48.0, (20, 25)).astype(np.float32)
    my = rng.uniform(1.0, 38.0, (20, 25)).astype(np.float32)
    rm_b = fitnative.remap_2d(img, mx, my, nearest=False, replicate=True)
    rm_cv = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    assert np.allclose(rm_b, rm_cv, atol=1e-3)


@needs_lib
def test_bgr_to_lab_and_diff_mask():
    rng = np.random.default_rng(51)
    bgr = rng.integers(0, 256, (32, 48, 3), dtype=np.uint8)
    lab_b = fitnative.bgr_to_lab(bgr)
    lab_cv = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    # OpenCV quantizes LAB to uint8; float32 Blood LAB matches within ~1.2 units.
    assert np.abs(lab_b - lab_cv).max() < 2.0
    bg = lab_b[0, 0]
    m_b = fitnative.lab_diff_mask(lab_b, bg, 0.7, 1.6, 1.6, 20.0)
    d = np.abs(lab_b - bg)
    m_exp = ((d[..., 0] * 0.7 + d[..., 1] * 1.6 + d[..., 2] * 1.6) > 20.0).astype(np.uint8)
    assert np.array_equal(m_b, m_exp)


@needs_lib
def test_csr_cg_matches_wardrobe_spread():
    # Build a synthetic mesh grid graph SPD system matching wardrobe.py:spread()
    nx, ny = 12, 10
    n = nx * ny
    rng = np.random.default_rng(61)
    edges = []
    for y in range(ny):
        for x in range(nx):
            i = y * nx + x
            if x + 1 < nx:
                edges.append((i, i + 1))
            if y + 1 < ny:
                edges.append((i, i + nx))
    E = np.array(edges, np.int32)
    ln = rng.uniform(0.5, 2.0, len(E))
    A_ = coo_matrix((np.r_[ln, ln], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr()
    w = (rng.random(n) > 0.5).astype(np.float64)
    K = (diags(np.asarray(A_.sum(1)).ravel() + w * 2 + 1e-6) - A_).tocsr()
    c = rng.uniform(0, 255, (n, 3))
    for j in range(3):
        rhs = (w * 2 + 1e-6) * np.where(w > 0, c[:, j], np.median(c[w > 0.5][:, j]))
        x_b, iters = fitnative.csr_cg(K.indptr, K.indices, K.data, rhs, x0=c[:, j], tol=1e-6, maxiter=1500)
        x_s, info = cg(K, rhs, x0=c[:, j], rtol=1e-6, maxiter=1500)
        assert info == 0
        assert iters > 0
        assert np.allclose(x_b, x_s, atol=1e-3)


@needs_lib
def test_lstsq_overdetermined_and_multi_rhs():
    rng = np.random.default_rng(71)
    A = rng.normal(size=(60, 12))
    b1 = rng.normal(size=60)
    b3 = rng.normal(size=(60, 3))
    assert np.allclose(fitnative.lstsq(A, b1), np.linalg.lstsq(A, b1, rcond=None)[0], atol=1e-10)
    assert np.allclose(fitnative.lstsq(A, b3), np.linalg.lstsq(A, b3, rcond=None)[0], atol=1e-10)


@needs_lib
def test_gauss_and_median_and_map_coords():
    rng = np.random.default_rng(81)
    img = rng.normal(size=(28, 36, 3)).astype(np.float32)
    for mode in ("reflect", "nearest"):
        got = fitnative.gauss2d_aniso(img, (1.2, 2.1), mode=mode)
        exp = np.stack([gaussian_filter(img[..., c], (1.2, 2.1), mode=mode) for c in range(3)], -1)
        assert np.allclose(got, exp, atol=1e-4)

    vol = rng.normal(size=(14, 16, 12)).astype(np.float32)
    got3 = fitnative.gauss3d(vol, (0.7, 1.1, 0.9), mode="reflect")
    exp3 = gaussian_filter(vol, (0.7, 1.1, 0.9), mode="reflect")
    assert np.allclose(got3, exp3, atol=1e-4)

    a2 = rng.normal(size=(20, 30))
    for ax in (0, 1):
        for mode in ("reflect", "nearest"):
            assert np.allclose(
                fitnative.gauss1d_axis(a2, 1.5, axis=ax, mode=mode),
                gaussian_filter1d(a2, 1.5, axis=ax, mode=mode),
                atol=1e-10,
            )
            assert np.allclose(
                fitnative.median_axis(a2, 5, axis=ax, mode=mode),
                median_filter(a2, size=(5, 1) if ax == 0 else (1, 5), mode=mode),
                atol=1e-12,
            )

    vol64 = vol.astype(np.float64)
    coords = rng.uniform(-1.0, 15.0, (80, 3))
    assert np.allclose(
        fitnative.map_coords_3d_mode(vol64, coords, mode="constant", cval=-3.5),
        map_coordinates(vol64, coords.T, order=1, mode="constant", cval=-3.5),
        atol=1e-10,
    )
    cyx = rng.uniform(-1.0, 32.0, (60, 2))
    got2d = fitnative.map_coords_2d(img, cyx, order=1, mode="constant", cval=0.25)
    exp2d = np.stack([map_coordinates(img[..., c], cyx.T, order=1, mode="constant", cval=0.25) for c in range(3)], -1)
    assert np.allclose(got2d, exp2d, atol=1e-5)


@needs_lib
def test_pipeline_color_interp_blend_ao_tone_smooth():
    rng = np.random.default_rng(91)
    srgb = rng.uniform(0, 255, (1000,)).astype(np.float32)
    lin_exp = np.where(srgb > 10.3, ((np.maximum(srgb, 0) / 255 + 0.055) / 1.055) ** 2.4, srgb / 255 / 12.92).astype("f4")
    lin_b = fitnative.srgb_to_lin_f32(srgb)
    assert np.allclose(lin_b, lin_exp, atol=1e-6)
    sr_exp = np.where(lin_b > 0.0031308, 1.055 * np.maximum(lin_b, 1e-9) ** (1 / 2.4) - 0.055, lin_b * 12.92) * 255
    assert np.allclose(fitnative.lin_to_srgb_f32(lin_b), sr_exp, atol=1e-4)

    xs = np.sort(rng.uniform(0, 10, 25))
    ys = rng.normal(size=25)
    qx = rng.uniform(-2, 12, 100)
    assert np.allclose(fitnative.interp1d(qx, xs, ys), np.interp(qx, xs, ys), atol=1e-12)
    assert np.allclose(fitnative.interp1d(qx, xs, ys, left=-9.0, right=7.0), np.interp(qx, xs, ys, left=-9.0, right=7.0), atol=1e-12)
    ap = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    yp = np.sin(ap)
    qp = rng.uniform(-4, 10, 80)
    assert np.allclose(fitnative.interp1d(qp, ap, yp, period=2 * np.pi), np.interp(qp, ap, yp, period=2 * np.pi), atol=1e-12)

    w = rng.random((40, 8))
    w /= w.sum(1, keepdims=True)
    idx = rng.integers(0, 60, (40, 8)).astype(np.int32)
    src = rng.normal(size=(60, 5))
    assert np.allclose(fitnative.weighted_gather(w, idx, src), np.einsum("nk,nkc->nc", w, src[idx]), atol=1e-12)

    wg = rng.random((50, 12))
    guides = rng.normal(size=(12, 16, 3))
    assert np.allclose(fitnative.strand_blend(wg, guides), np.einsum("ng,gkc->nkc", wg, guides), atol=1e-12)

    # hair_ao parity
    pts = rng.uniform(-2.0, 2.0, (200, 3))
    nrm = rng.normal(size=(200, 3))
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    od_b = fitnative.hair_ao(pts, nrm, 0.25, vox_step=0.5, pad_vox=2, s_min=0.35, s_max=2.1, s_step=0.35, sigma=0.7)
    pmin = pts.min(0)
    g_ = (pts - pmin) / 0.5
    dim = np.ceil(g_.max(0)).astype(int) + 2
    H3 = np.zeros(dim, "f4")
    np.add.at(H3, tuple(g_.astype(int).T), 0.25)
    H3 = gaussian_filter(H3, 0.7)
    od_exp = np.zeros(len(pts))
    for s in np.arange(0.35, 2.1, 0.35):
        od_exp += map_coordinates(H3, ((pts + nrm * s - pmin) / 0.5).T, order=1)
    assert np.allclose(od_b, od_exp, atol=1e-3)

    # every strand has a length of its own: 10 strands of 20 points
    seg = rng.uniform(0.05, 0.6, 10)
    H3 = np.zeros(dim, "f4")
    np.add.at(H3, tuple(g_.astype(int).T), np.repeat(seg, 20))
    H3 = gaussian_filter(H3, 0.7)
    od_exp = sum(map_coordinates(H3, ((pts + nrm * s - pmin) / 0.5).T, order=1) for s in np.arange(0.35, 2.1, 0.35))
    od_b = fitnative.hair_ao(pts, nrm, seg, vox_step=0.5, pad_vox=2, s_min=0.35, s_max=2.1, s_step=0.35, sigma=0.7)
    assert np.allclose(od_b, od_exp, atol=1e-3)

    # hair_tone_field parity
    num = rng.normal(size=(6, 8, 10, 3)).astype(np.float32)
    den = rng.uniform(0, 1, (6, 8, 10)).astype(np.float32)
    F_b = fitnative.hair_tone_field(num, den)
    pad = lambda q: np.concatenate([q[::-1], q], 0)
    out_ = 0
    acc_ = 0
    for s, k in ((1.0, 1.0), (2.5, 0.03), (7.0, 0.0005)):
        n_ = np.stack([gaussian_filter(pad(num[..., c]), s) for c in range(3)], -1)[6:]
        d_ = gaussian_filter(pad(den), s)[6:]
        out_ = out_ + n_ * k
        acc_ = acc_ + d_ * k
    F_exp = np.clip(out_ / np.maximum(acc_, 1e-9)[..., None], -0.7, 0.7)
    assert np.allclose(F_b, F_exp, atol=1e-3)

    # smooth_field_2d parity
    im2 = rng.uniform(0, 100, (30, 40, 3)).astype(np.float32)
    dm2 = (rng.random((30, 40)) > 0.3).astype(np.float32)
    sm_b = fitnative.smooth_field_2d(im2, dm2, 2.5, eps=1e-3)
    sm_exp = np.stack([gaussian_filter(im2[..., c] * dm2, 2.5) for c in range(3)], -1) / np.maximum(gaussian_filter(dm2, 2.5), 1e-3)[..., None]
    assert np.allclose(sm_b, sm_exp, atol=1e-3)


@needs_lib
def test_profile_align_structure_tensor_idw_dist_transfer():
    rng = np.random.default_rng(101)
    # profile_align sign_mode 0 & 1
    ed = 50.0 + 10.0 * np.sin(np.linspace(0, 6, 120))
    ed[:4] = np.nan  # rows without an outline
    er = 40.0 + 8.0 * np.sin(np.linspace(0.2, 5.5, 120))
    ry = np.arange(20, 90, dtype=np.int32)
    s_vals = np.linspace(0.95, 1.05, 5)
    ty_offs = np.arange(-10, 11, 2, dtype=np.float64)
    for mode in (0, 1):
        got = fitnative.profile_align(ed, er, ry, s_vals, ty_offs, ty_base=90.0 if mode == 0 else 0.0, pivot=89.6, min_frac=0.8, sign_mode=mode)
        best = (1e30,)
        for s in s_vals:
            for t in ty_offs:
                ty = t + (90.0 - s * 89.6) if mode == 0 else t  # hairviews.py: py[1] is no whole row
                y = (ry * s + ty) if mode == 0 else ((ry - ty) / s)
                ev = np.interp(y, np.arange(len(ed)), ed)
                q = (ev - s * er[ry]) if mode == 0 else (ev * s - er[ry])
                k = np.isfinite(q)
                if k.mean() < 0.8:
                    continue
                med = np.median(q[k])
                err = np.abs(q[k] - med).mean()
                if err < best[0]:
                    best = (err, s, med if mode == 0 else -med, ty)
        assert np.allclose(got, best, atol=1e-6)

    # structure_tensor_dir
    gx = rng.normal(size=(36, 44)).astype(np.float32)
    gy = rng.normal(size=(36, 44)).astype(np.float32)
    dir_b, coh_b = fitnative.structure_tensor_dir(gx, gy, 2.0)
    a = gaussian_filter(gx * gx, 2.0) + 0.05 * gaussian_filter(gx * gx, 8.0)
    b = gaussian_filter(gy * gy, 2.0) + 0.05 * gaussian_filter(gy * gy, 8.0)
    c = gaussian_filter(gx * gy, 2.0) + 0.05 * gaussian_filter(gx * gy, 8.0)
    th = 0.5 * np.arctan2(2 * c, a - b) + np.pi / 2
    assert np.allclose(dir_b, np.stack([np.cos(th), np.sin(th)], -1), atol=1e-4)
    assert np.allclose(coh_b, np.sqrt((a - b) ** 2 + 4 * c * c) / np.maximum(a + b, 1e-6), atol=1e-4)

    # idw_points mode 1 (profile3.py:smooth)
    pts = rng.uniform(-5, 5, (80, 3)).astype(np.float32)
    disp = rng.normal(size=(80, 3))
    qs = rng.uniform(-5, 5, (40, 3)).astype(np.float32)
    dd, ii = cKDTree(pts).query(qs, k=8)
    wt = np.exp(-((dd / 0.35) ** 2)) + 1e-9
    exp_idw = (disp[ii] * wt[..., None]).sum(1) / wt.sum(1)[:, None]
    assert np.allclose(fitnative.idw_points(pts, disp, qs, k=8, sigma=0.35, eps=1e-9, mode=1), exp_idw, atol=1e-5)

    # distance_transfer_2d
    src = rng.uniform(0, 1, (32, 40, 3)).astype(np.float32)
    valid = (rng.random((32, 40)) > 0.7).astype(np.uint8)
    out_t, dist_t = fitnative.distance_transfer_2d(src, valid)
    d_exp, idx_exp = distance_transform_edt(~(valid > 0), return_indices=True)
    assert np.allclose(dist_t, d_exp, atol=1e-10)
    assert np.allclose(out_t, src[idx_exp[0], idx_exp[1]], atol=1e-6)


@needs_lib
def test_fitting_sheets_silhouette_native_and_fallback(monkeypatch):
    import types

    monkeypatch.setitem(sys.modules, "lm", types.SimpleNamespace(find=lambda im: None))
    sh = _load("_pipe_fitting_sheets", "sheets.py")
    # Build synthetic standing silhouette with arms clear of torso
    h, w = 400, 300
    im = np.full((h, w, 3), 240, np.uint8)
    cv2.ellipse(im, (150, 55), (22, 28), 0, 0, 360, (80, 90, 120), -1)  # head
    cv2.rectangle(im, (125, 88), (175, 220), (60, 70, 140), -1)  # torso/hips
    cv2.line(im, (122, 95), (75, 210), (90, 100, 130), 14)  # left arm separated
    cv2.line(im, (178, 95), (225, 210), (90, 100, 130), 14)  # right arm separated
    cv2.rectangle(im, (128, 220), (146, 365), (50, 50, 90), -1)  # left leg
    cv2.rectangle(im, (154, 220), (172, 365), (50, 50, 90), -1)  # right leg

    P = np.zeros((300, 2), dtype=np.float32)
    P[10] = [150, 35]
    P[50] = [140, 55]
    P[280] = [160, 55]
    P[152] = [150, 80]

    saved = sh.fitnative.LIB
    try:
        sh.fitnative.LIB = saved
        w_nat = sh.widths(im)
        df_nat = sh.depth(im, side=False)
        ds_nat = sh.depth(im, side=True)
        g_nat = sh.groups(np.hstack([im, im, im]), 3)
        sh.LOG.clear()
        sh.even("synth", im, P)
        ev_nat = list(sh.LOG)

        sh.fitnative.LIB = None
        w_fb = sh.widths(im)
        df_fb = sh.depth(im, side=False)
        ds_fb = sh.depth(im, side=True)
        g_fb = sh.groups(np.hstack([im, im, im]), 3)
        sh.LOG.clear()
        sh.even("synth", im, P)
        ev_fb = list(sh.LOG)
    finally:
        sh.fitnative.LIB = saved

    assert g_nat == g_fb
    assert ev_nat == ev_fb
    assert np.allclose(w_nat, w_fb, atol=1e-10, equal_nan=True)
    assert np.allclose(df_nat, df_fb, atol=1e-10, equal_nan=True)
    assert np.allclose(ds_nat, ds_fb, atol=1e-10, equal_nan=True)
    assert sh.fitnative.LIB.blood_last_trap_code() == 0


def edge_of(a):
    """groom.py edge_()"""
    h, e = np.histogram(a, np.arange(0, max(a.max(), 7) + 6, 6.0))
    k = np.nonzero(h >= max(10, 0.12 * np.median(h[h > 0])))[0]
    return e[k[-1] + 1] if len(k) else 0


@needs_lib
@pytest.mark.parametrize("seed", range(6))
def test_windows_of_the_outline(seed):
    rng = np.random.default_rng(seed)
    pos, val, use = rng.uniform(-4, 4, 9000), rng.gamma(4, 20, 9000), rng.random(9000) < 0.8
    val[::50] = np.round(val[::50] / 6) * 6  # on the very border of a step
    val[7], use[7] = np.ceil(val.max() / 6) * 6, True
    for at, half, least in ((np.linspace(0, np.pi, 61), 0.035, 40), (np.arange(-3, 3, 0.5), 0.29, 60), (np.arange(3.0, 9), 0.5, 9)):
        into = [use & (np.abs(pos - t) < half) for t in at]
        for got, want in (
            (fitnative.window_edge(pos, val, use, at, half, least), edge_of),
            (fitnative.window_percentile(pos, val, use, at, half, least, 99.7), lambda v: np.percentile(v, 99.7)),
        ):
            assert np.allclose(got, [want(val[m]) if m.sum() > least else np.nan for m in into], rtol=1e-12, equal_nan=True)


@needs_lib
@pytest.mark.parametrize("mode", ("reflect", "nearest"))
@pytest.mark.parametrize("sigma", (0.6, 9.0, (0.0, 2.0), (3.0, 0.0)))
def test_blur_of_small_and_wide_pictures(mode, sigma):
    from scipy.ndimage import gaussian_filter

    for shape in ((5, 70, 3), (70, 5, 3), (33, 41, 1), (1, 1, 2)):
        a = np.random.default_rng(1).random(shape).astype("f4")
        s = sigma if isinstance(sigma, tuple) else (sigma, sigma)
        want = np.stack([gaussian_filter(a[..., c].astype(float), s, mode=mode) for c in range(shape[2])], -1)
        assert np.allclose(fitnative.gauss2d_aniso(a, sigma, mode=mode), want, atol=2e-6)


@needs_lib
def test_bones_read_off_the_skin():
    rng = np.random.default_rng(3)
    rest = rng.uniform(-40, 40, (900, 3)) + [0, 0, 100]
    w = np.where(rng.random((900, 5)) < 0.5, rng.random((900, 5)), 0) + np.eye(5)[rng.integers(0, 4, 900)]
    w[:, 4] = 0
    w[:8, 4] = 0.3  # too few points to say anything about
    w /= w.sum(1, keepdims=True)
    start = np.concatenate([np.tile(np.eye(3), (5, 1, 1)), rng.uniform(-1, 1, (5, 1, 3))], 1)
    turn = np.linalg.qr(rng.normal(size=(5, 3, 3)) * 0.05 + np.eye(3))[0]
    turn *= np.sign(np.einsum("bii->bi", turn))[:, None]
    X = np.c_[rest, np.ones(900)]
    posed = np.einsum("nb,nk,bkc->nc", w, X, np.concatenate([turn, rng.uniform(-3, 3, (5, 1, 3))], 1))
    posed += rng.normal(0, 0.05, posed.shape)

    def rigid(a, b, w):
        w = w / w.sum()
        ca, cb = w @ a, w @ b
        U, _, Vt = np.linalg.svd((a - ca).T @ ((b - cb) * w[:, None]))
        Q = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        return np.vstack([Q, cb - ca @ Q])

    A = start.copy()
    for _ in range(7):
        r = posed - np.einsum("nb,nk,bkc->nc", w, X, A)
        rob = 1 / (1 + (np.linalg.norm(r, axis=1) / 0.4) ** 2)
        for b in range(5):
            q = w[:, b] ** 1.5 * rob
            m = q > 1e-4
            if m.sum() > 12:
                A[b] = rigid(rest[m], X[m] @ A[b] + r[m], q[m])
    got, left = fitnative.bone_moves(rest, posed, w, start, 7)
    assert np.allclose(got, A, atol=1e-8) and np.array_equal(got[4], start[4])
    assert np.allclose(left, posed - np.einsum("nb,nk,bkc->nc", w, X, A), atol=1e-8)

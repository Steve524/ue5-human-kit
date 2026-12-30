"""Parity tests for compiled Blood portraitnative kernels against numpy/OpenCV fallbacks."""

from pathlib import Path
import runpy

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

SCRIPTS = Path(__file__).resolve().parents[1] / "skills/ue5-portrait/scripts"
pt = runpy.run_path(str(SCRIPTS / "portraitnative.py"))
sheets_mod = runpy.run_path(str(SCRIPTS / "sheets.py"))

needs_lib = pytest.mark.skipif(pt["LIB"] is None, reason="portraitnative shared library not built")


@needs_lib
def test_portraitnative_loaded_in_sheets():
    assert sheets_mod["_NATIVE"] is not None
    assert sheets_mod["_NATIVE"].LIB is not None


@needs_lib
@pytest.mark.parametrize("shape", [(1, 1), (13, 17), (120, 160), (255, 199)])
def test_mask_and_cut_threshold_parity(shape):
    rng = np.random.default_rng(42 + shape[0] * 7 + shape[1])
    h, w = shape
    lab = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    bg_i = rng.integers(0, 256, 3, dtype=np.uint8)
    bg_f = bg_i.astype(np.float32)

    # mask_threshold parity
    got_m = pt["mask_threshold"](lab, bg_f)
    d = np.abs(lab.astype(int) - bg_i.astype(int))
    exp_m = ((d[..., 0] * 0.7 + d[..., 1] * 1.6 + d[..., 2] * 1.6) > 24).astype(np.uint8)
    assert np.array_equal(got_m, exp_m)

    # cut_threshold parity (with fractional even median too)
    bg_half = np.array([120.5, 128.0, 130.5], dtype=np.float32)
    got_c = pt["cut_threshold"](lab, bg_half, 20.0)
    dc = lab.astype(np.float64) - bg_half.astype(np.float64)
    exp_c = (
        (np.abs(dc[..., 1:]).sum(2) > 9)
        | (dc[..., 0] < -45)
        | (np.abs(dc[..., 0]) * 0.35 + np.abs(dc[..., 1:]).sum(2) > 20.0)
    ).astype(np.uint8)
    assert np.array_equal(got_c, exp_c)


@needs_lib
@pytest.mark.parametrize("kw,kh", [(3, 3), (5, 5), (9, 1)])
def test_morph_open_close_parity(kw, kh):
    rng = np.random.default_rng(100 + kw * 3 + kh)
    src = (rng.random((64, 96)) > 0.55).astype(np.uint8)
    kernel = np.ones((kh, kw), dtype=np.uint8)

    assert np.array_equal(pt["morph"](src, kw, kh, False), cv2.erode(src, kernel))
    assert np.array_equal(pt["morph"](src, kw, kh, True), cv2.dilate(src, kernel))
    assert np.array_equal(
        pt["morph_open"](src, kw, kh), cv2.morphologyEx(src, cv2.MORPH_OPEN, kernel)
    )
    assert np.array_equal(
        pt["morph_close"](src, kw, kh), cv2.morphologyEx(src, cv2.MORPH_CLOSE, kernel)
    )


@needs_lib
def test_segs_and_col_active_parity():
    rng = np.random.default_rng(7)
    row = (rng.random(120) > 0.4).astype(np.uint8)
    row[:8] = 1
    row[-6:] = 1
    d = np.diff(np.r_[0, row.astype(int), 0])
    exp = [(int(a), int(b)) for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]) if b - a > 4]
    assert pt["segs"](row, 4) == exp

    mask = (rng.random((80, 100)) > 0.85).astype(np.uint8)
    exp_col = (mask[:60].sum(0) > 9.5).astype(np.uint8)
    assert np.array_equal(pt["col_active"](mask, 60, 9.5), exp_col)


@needs_lib
def test_median_turned_and_procrustes_parity():
    rng = np.random.default_rng(19)
    for n in (1, 2, 17, 200, 1024):
        s = rng.integers(0, 256, (n, 3), dtype=np.uint8)
        assert np.array_equal(pt["median_u8_3"](s), np.median(s, axis=0).astype(np.float32))

    m = rng.uniform(-0.8, 0.8, (4, 4)).astype(np.float32)
    m[3] = [0, 0, 0, 1]
    exp_t = (
        float(np.degrees(np.arctan2(m[0, 2], m[2, 2]))),
        float(np.degrees(np.arcsin(np.clip(-m[1, 2], -1, 1)))),
        float(np.degrees(np.arctan2(m[1, 0], m[1, 1]))),
    )
    assert np.allclose(pt["turned"](m), exp_t, atol=1e-4)

    a = rng.normal(0, 50, (468, 2)).astype(np.float32)
    b = (a * 0.73 + rng.normal(0, 1.5, a.shape) + [12.0, -7.0]).astype(np.float32)
    ac, bc = a - a.mean(0), b - b.mean(0)
    k = (ac * bc).sum() / (bc * bc).sum()
    exp_err = float(np.linalg.norm(ac - bc * k, axis=1).mean() / np.ptp(ac[:, 1]) * 100)
    assert np.isclose(pt["procrustes_error"](a, b), exp_err, atol=1e-4)


@needs_lib
def test_sheets_blood_equals_fallback():
    rng = np.random.default_rng(31)
    img = np.full((180, 360, 3), 245, dtype=np.uint8)
    for i in range(4):
        img[30:160, i * 90 + 25 : i * 90 + 65] = [40 + i * 30, 60 + i * 20, 120]
    img += rng.integers(0, 4, img.shape, dtype=np.uint8)

    fast_mask = sheets_mod["mask"](img)
    fast_cut = sheets_mod["cut"](img, tol=20, white=True)
    fast_paper = sheets_mod["paper"](img)

    # Temporarily disable native to verify exact fallback parity
    saved = sheets_mod["mask"].__globals__["_NATIVE"]
    try:
        sheets_mod["mask"].__globals__["_NATIVE"] = None
        slow_mask = sheets_mod["mask"](img)
        slow_cut = sheets_mod["cut"](img, tol=20, white=True)
        slow_paper = sheets_mod["paper"](img)
    finally:
        sheets_mod["mask"].__globals__["_NATIVE"] = saved

    assert np.array_equal(fast_mask, slow_mask)
    assert np.array_equal(fast_cut, slow_cut)
    assert np.allclose(fast_paper, slow_paper, atol=0.5)

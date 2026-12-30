"""Compiled Blood kernels for ue5-human/fitting (fitnative), following engine/bake.py conventions.
Where the shared library is absent or fails to load, LIB is None and callers use their numpy/scipy/OpenCV fallback."""

import ctypes
import os
import platform
import sys

import numpy as np


def _lib_name():
    if os.name == "nt":
        return "fitnative.dll"
    if sys.platform == "darwin":
        return "libfitnative.dylib"
    return "libfitnative.so"


def opened():
    if os.environ.get("UE5_DISABLE_BLOOD") == "1":
        return None
    if os.name == "nt" and (
        platform.machine() != "AMD64" or not ctypes.windll.kernel32.IsProcessorFeaturePresent(40)
    ):
        return None
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), _lib_name())
    if not os.path.isfile(path):
        return None
    try:
        lib = ctypes.CDLL(path)
        lib.blood_last_trap_code.restype = ctypes.c_int32
        lib.blood_last_trap_msg.restype = ctypes.c_char_p
        _bind(lib)
    except (OSError, AttributeError):
        return None
    return lib


def _bind(lib):
    vp = ctypes.c_void_p
    sz = ctypes.c_size_t
    u64 = ctypes.c_uint64
    i32 = ctypes.c_int32
    f32 = ctypes.c_float
    f64 = ctypes.c_double

    # tree.blood
    lib.fit_nearest_tri.argtypes = [vp, sz, vp, sz, vp, sz, vp, sz]
    lib.fit_nearest_tri.restype = i32
    lib.fit_nearest_pt.argtypes = [vp, sz, vp, sz, vp, sz, vp, sz]
    lib.fit_nearest_pt.restype = i32
    lib.fit_knn_pt.argtypes = [vp, sz, vp, sz, u64, vp, sz, vp, sz]
    lib.fit_knn_pt.restype = i32
    lib.fit_nearest_2d.argtypes = [vp, sz, vp, sz, vp, sz]
    lib.fit_nearest_2d.restype = i32
    lib.fit_ball_nearest_2d.argtypes = [vp, sz, vp, sz, vp, sz, f32, f32, f32, vp, sz]
    lib.fit_ball_nearest_2d.restype = i32

    # paint.blood
    lib.fit_cover.argtypes = [vp, sz, vp, sz, u64, vp, sz]
    lib.fit_cover.restype = i32
    lib.fit_fill.argtypes = [vp, sz, vp, sz, vp, sz, u64, vp, sz]
    lib.fit_fill.restype = i32
    lib.fit_spread.argtypes = [vp, sz, vp, sz, u64, u64]
    lib.fit_spread.restype = i32
    lib.fit_blur.argtypes = [vp, sz, u64, u64, u64, vp, sz]
    lib.fit_blur.restype = i32
    lib.fit_sample.argtypes = [vp, sz, u64, u64, vp, sz, vp, sz]
    lib.fit_sample.restype = i32

    # interp.blood
    lib.fit_pchip.argtypes = [vp, sz, vp, sz, vp, sz, vp, sz]
    lib.fit_pchip.restype = i32
    lib.fit_ear_move_lattice.argtypes = [vp, sz, vp, sz, f64, f64, f64, vp, sz, vp, sz, vp, sz]
    lib.fit_ear_move_lattice.restype = i32
    lib.fit_head_wide_lattice.argtypes = [vp, sz, vp, sz, f64, f64, vp, sz, vp, sz, vp, sz]
    lib.fit_head_wide_lattice.restype = i32
    lib.fit_nose_wide_lattice.argtypes = [vp, sz, vp, sz, f64, f64, f64, f64, vp, sz, vp, sz, vp, sz]
    lib.fit_nose_wide_lattice.restype = i32
    lib.fit_gauss1d.argtypes = [vp, sz, f64, vp, sz]
    lib.fit_gauss1d.restype = i32
    lib.fit_nape_shift.argtypes = [vp, sz, vp, sz, f64, f64, f64, vp, sz]
    lib.fit_nape_shift.restype = i32

    # mesh.blood
    lib.fit_laplacian_smooth.argtypes = [vp, sz, vp, sz, vp, sz, vp, sz, u64, vp, sz]
    lib.fit_laplacian_smooth.restype = i32
    lib.fit_idw_lattice.argtypes = [vp, sz, vp, sz, vp, sz, u64, f64, vp, sz]
    lib.fit_idw_lattice.restype = i32
    lib.fit_vertex_normals.argtypes = [vp, sz, vp, sz, vp, sz]
    lib.fit_vertex_normals.restype = i32
    lib.fit_project_perspective.argtypes = [
        vp, sz, vp, sz, vp, sz, vp, sz, vp, sz, f64, f64, f64, vp, sz, vp, sz
    ]
    lib.fit_project_perspective.restype = i32
    lib.fit_similar_2d.argtypes = [vp, sz, vp, sz, vp, sz, vp, sz]
    lib.fit_similar_2d.restype = i32

    # color.blood
    lib.fit_srgb_to_lin_log.argtypes = [vp, sz, f32, vp, sz]
    lib.fit_srgb_to_lin_log.restype = i32
    lib.fit_lin_log_to_srgb.argtypes = [vp, sz, f32, vp, sz]
    lib.fit_lin_log_to_srgb.restype = i32
    lib.fit_gamma_blend.argtypes = [vp, sz, vp, sz, vp, sz, vp, sz]
    lib.fit_gamma_blend.restype = i32
    lib.fit_laplace_inpaint.argtypes = [vp, sz, vp, sz, u64, u64, u64, vp, sz]
    lib.fit_laplace_inpaint.restype = i32
    lib.fit_neckflat_asym.argtypes = [vp, sz, u64, u64, vp, sz]
    lib.fit_neckflat_asym.restype = i32
    lib.fit_despot_mask.argtypes = [u64, f64, f64, vp, sz]
    lib.fit_despot_mask.restype = i32

    # image.blood
    lib.fit_mask_threshold.argtypes = [vp, sz, vp, sz, u64, u64, vp, sz]
    lib.fit_mask_threshold.restype = i32
    lib.fit_cut_threshold.argtypes = [vp, sz, vp, sz, u64, u64, f32, vp, sz]
    lib.fit_cut_threshold.restype = i32
    lib.fit_morph.argtypes = [vp, sz, u64, u64, u64, u64, i32, vp, sz]
    lib.fit_morph.restype = i32
    lib.fit_segs.argtypes = [vp, sz, u64, vp, sz, vp, sz]
    lib.fit_segs.restype = i32
    lib.fit_median_u8_3.argtypes = [vp, sz, u64, vp, sz]
    lib.fit_median_u8_3.restype = i32
    lib.fit_col_active.argtypes = [vp, sz, u64, u64, u64, f32, vp, sz]
    lib.fit_col_active.restype = i32

    # extra.blood
    lib.fit_median1d.argtypes = [vp, sz, u64, vp, sz]
    lib.fit_median1d.restype = i32
    lib.fit_connected_components.argtypes = [u64, vp, sz, vp, sz, vp, sz]
    lib.fit_connected_components.restype = i32
    lib.fit_edt_2d.argtypes = [vp, sz, u64, u64, vp, sz]
    lib.fit_edt_2d.restype = i32
    lib.fit_map_coords_3d.argtypes = [vp, sz, u64, u64, u64, vp, sz, vp, sz]
    lib.fit_map_coords_3d.restype = i32
    lib.fit_gauss2d.argtypes = [vp, sz, u64, u64, f64, vp, sz]
    lib.fit_gauss2d.restype = i32

    # geom.blood
    lib.fit_cc2d_labels.argtypes = [vp, sz, u64, u64, u64, vp, sz]
    lib.fit_cc2d_labels.restype = i32
    lib.fit_cc2d_stats.argtypes = [vp, sz, u64, u64, u64, vp, sz]
    lib.fit_cc2d_stats.restype = i32
    lib.fit_binary_fill_holes.argtypes = [vp, sz, u64, u64, vp, sz]
    lib.fit_binary_fill_holes.restype = i32
    lib.fit_convex_hull_2d.argtypes = [vp, sz, vp, sz]
    lib.fit_convex_hull_2d.restype = i32
    lib.fit_sobel_2d.argtypes = [vp, sz, u64, u64, vp, sz, vp, sz]
    lib.fit_sobel_2d.restype = i32
    lib.fit_morph_f32.argtypes = [vp, sz, u64, u64, u64, u64, i32, vp, sz]
    lib.fit_morph_f32.restype = i32
    lib.fit_warp_affine.argtypes = [vp, sz, u64, u64, u64, vp, sz, u64, u64, i32, i32, f32, vp, sz]
    lib.fit_warp_affine.restype = i32
    lib.fit_remap_2d.argtypes = [vp, sz, u64, u64, u64, vp, sz, vp, sz, i32, i32, f32, vp, sz]
    lib.fit_remap_2d.restype = i32
    lib.fit_bgr_to_lab.argtypes = [vp, sz, vp, sz]
    lib.fit_bgr_to_lab.restype = i32
    lib.fit_lab_diff_mask.argtypes = [vp, sz, vp, sz, f32, f32, f32, f32, vp, sz]
    lib.fit_lab_diff_mask.restype = i32

    # solver.blood
    lib.fit_csr_cg.argtypes = [vp, sz, vp, sz, vp, sz, vp, sz, f64, u64, vp, sz]
    lib.fit_csr_cg.restype = i32
    lib.fit_lstsq.argtypes = [vp, sz, u64, u64, vp, sz, u64, vp, sz]
    lib.fit_lstsq.restype = i32
    lib.fit_gauss2d_aniso.argtypes = [vp, sz, u64, u64, u64, f64, f64, i32, vp, sz]
    lib.fit_gauss2d_aniso.restype = i32
    lib.fit_gauss3d.argtypes = [vp, sz, u64, u64, u64, f64, f64, f64, i32, vp, sz]
    lib.fit_gauss3d.restype = i32
    lib.fit_gauss1d_axis.argtypes = [vp, sz, u64, u64, f64, i32, i32, vp, sz]
    lib.fit_gauss1d_axis.restype = i32
    lib.fit_median_axis.argtypes = [vp, sz, u64, u64, u64, i32, i32, vp, sz]
    lib.fit_median_axis.restype = i32
    lib.fit_map_coords_3d_mode.argtypes = [vp, sz, u64, u64, u64, vp, sz, i32, f64, vp, sz]
    lib.fit_map_coords_3d_mode.restype = i32
    lib.fit_map_coords_2d.argtypes = [vp, sz, u64, u64, u64, vp, sz, i32, i32, f32, vp, sz]
    lib.fit_map_coords_2d.restype = i32

    # pipeline.blood
    lib.fit_srgb_to_lin_f32.argtypes = [vp, sz, vp, sz]
    lib.fit_srgb_to_lin_f32.restype = i32
    lib.fit_lin_to_srgb_f32.argtypes = [vp, sz, vp, sz]
    lib.fit_lin_to_srgb_f32.restype = i32
    lib.fit_interp1d.argtypes = [vp, sz, vp, sz, vp, sz, f64, f64, i32, f64, vp, sz]
    lib.fit_interp1d.restype = i32
    lib.fit_weighted_gather.argtypes = [vp, sz, vp, sz, vp, sz, u64, u64, u64, vp, sz]
    lib.fit_weighted_gather.restype = i32
    lib.fit_strand_blend.argtypes = [vp, sz, vp, sz, u64, u64, u64, vp, sz]
    lib.fit_strand_blend.restype = i32
    lib.fit_hair_ao.argtypes = [vp, sz, vp, sz, vp, sz, f64, u64, f64, f64, f64, f64, vp, sz]
    lib.fit_hair_ao.restype = i32
    lib.fit_hair_tone_field.argtypes = [vp, sz, vp, sz, u64, u64, u64, vp, sz]
    lib.fit_hair_tone_field.restype = i32
    lib.fit_smooth_field_2d.argtypes = [vp, sz, vp, sz, u64, u64, u64, f64, f32, vp, sz]
    lib.fit_smooth_field_2d.restype = i32
    lib.fit_profile_align.argtypes = [vp, sz, vp, sz, vp, sz, vp, sz, vp, sz, f64, f64, f64, i32, vp, sz]
    lib.fit_profile_align.restype = i32
    lib.fit_structure_tensor_dir.argtypes = [vp, sz, vp, sz, u64, u64, f64, vp, sz, vp, sz]
    lib.fit_structure_tensor_dir.restype = i32
    lib.fit_idw_points.argtypes = [vp, sz, vp, sz, vp, sz, u64, f64, f64, f64, i32, vp, sz]
    lib.fit_idw_points.restype = i32
    lib.fit_distance_transfer_2d.argtypes = [vp, sz, vp, sz, u64, u64, u64, vp, sz, vp, sz]
    lib.fit_distance_transfer_2d.restype = i32
    lib.fit_silhouette_widths.argtypes = [vp, sz, u64, u64, i32, i32, vp, sz, vp, sz]
    lib.fit_silhouette_widths.restype = i32
    lib.fit_silhouette_depths.argtypes = [vp, sz, u64, u64, i32, i32, i32, vp, sz]
    lib.fit_silhouette_depths.restype = i32

    # outline.blood
    lib.fit_window_edge.argtypes = [vp, sz, vp, sz, vp, sz, vp, sz, f64, u64, vp, sz]
    lib.fit_window_edge.restype = i32
    lib.fit_window_percentile.argtypes = [vp, sz, vp, sz, vp, sz, vp, sz, f64, u64, f64, vp, sz]
    lib.fit_window_percentile.restype = i32

    # bones.blood
    lib.fit_bone_sums.argtypes = [vp, sz, vp, sz, vp, sz, vp, sz, vp, sz, vp, sz, vp, sz, vp, sz]
    lib.fit_bone_sums.restype = i32

    # solve_fit.blood
    lib.fit_solve_linear.argtypes = [vp, sz, vp, sz, u64, vp, sz]
    lib.fit_solve_linear.restype = i32
    lib.fit_solve_jacobian.argtypes = [vp, sz, u64, u64, vp, sz, vp, sz, vp, sz, vp, sz]
    lib.fit_solve_jacobian.restype = i32
    lib.fit_solve_step.argtypes = [vp, sz, u64, u64, vp, sz, vp, sz, vp, sz, u64, vp, sz, f64, f64, vp, sz]
    lib.fit_solve_step.restype = i32

    # groom_fit.blood
    lib.fit_cubic_spline_resample.argtypes = [vp, sz, u64, vp, sz, u64, vp, sz]
    lib.fit_cubic_spline_resample.restype = i32
    lib.fit_off_skin_propagate.argtypes = [vp, sz, u64, u64, vp, sz, f64, f64, vp, sz]
    lib.fit_off_skin_propagate.restype = i32

    # facepaint_fit.blood
    lib.fit_face_hollow.argtypes = [vp, sz, vp, sz, vp, sz, f64, vp, sz]
    lib.fit_face_hollow.restype = i32

    # wardrobe_fit.blood
    lib.fit_mesh_relax.argtypes = [u64, vp, sz, vp, sz, vp, sz, vp, sz, vp, sz, u64, u64, vp, sz]
    lib.fit_mesh_relax.restype = i32
    lib.fit_mesh_normals_raw.argtypes = [vp, sz, vp, sz, vp, sz]
    lib.fit_mesh_normals_raw.restype = i32


LIB = opened()


def _check(name, ret=0):
    if LIB.blood_last_trap_code():
        raise RuntimeError(f"{name}: {LIB.blood_last_trap_msg()}")
    return ret


def _arg(a, dtype):
    arr = np.ascontiguousarray(a, dtype=dtype)
    return arr, ctypes.c_void_p(arr.ctypes.data), ctypes.c_size_t(arr.size)


# --- tree.blood ---
def nearest_tri(points, corners, spots):
    p, pp, pn = _arg(points, np.float32)
    c, cp, cn = _arg(corners, np.int32)
    s, sp, sn = _arg(spots, np.float32)
    out = np.empty((s.shape[0], 4), dtype=np.float32)
    _check("fit_nearest_tri", LIB.fit_nearest_tri(pp, pn, cp, cn, sp, sn, out.ctypes.data, out.size))
    return out


def nearest_pt(cloud, queries):
    c, cp, cn = _arg(cloud, np.float32)
    q, qp, qn = _arg(queries, np.float32)
    nq = q.size // 3
    idx = np.empty(nq, dtype=np.int32)
    dist = np.empty(nq, dtype=np.float32)
    _check(
        "fit_nearest_pt",
        LIB.fit_nearest_pt(cp, cn, qp, qn, idx.ctypes.data, idx.size, dist.ctypes.data, dist.size),
    )
    return dist, idx


def knn_pt(cloud, queries, k):
    c, cp, cn = _arg(cloud, np.float32)
    q, qp, qn = _arg(queries, np.float32)
    nc = c.size // 3
    nq = q.size // 3
    k_eff = min(int(k), nc)
    idx = np.empty((nq, k_eff), dtype=np.int32)
    dist = np.empty((nq, k_eff), dtype=np.float32)
    _check(
        "fit_knn_pt",
        LIB.fit_knn_pt(cp, cn, qp, qn, k_eff, idx.ctypes.data, idx.size, dist.ctypes.data, dist.size),
    )
    return dist, idx


def nearest_2d(curve, queries):
    c, cp, cn = _arg(curve, np.float32)
    q, qp, qn = _arg(queries, np.float32)
    out = np.empty(q.size // 2, dtype=np.float32)
    _check("fit_nearest_2d", LIB.fit_nearest_2d(cp, cn, qp, qn, out.ctypes.data, out.size))
    return out


def ball_nearest_2d(pts_2d, depths, queries, r_ball, r_fallback, d_band):
    p, pp, pn = _arg(pts_2d, np.float32)
    d, dp, dn = _arg(depths, np.float32)
    q, qp, qn = _arg(queries, np.float32)
    out = np.empty(q.size // 2, dtype=np.int32)
    _check(
        "fit_ball_nearest_2d",
        LIB.fit_ball_nearest_2d(
            pp, pn, dp, dn, qp, qn, float(r_ball), float(r_fallback), float(d_band), out.ctypes.data, out.size
        ),
    )
    return out


# --- paint.blood ---
def draw(xy, tris, size, values, depth=None):
    w, h = size
    p, pp, pn = _arg(xy[tris], np.float32)
    d, dp, dn = _arg(np.empty(0, np.float32) if depth is None else depth[tris], np.float32)
    seen = np.empty((h, w), dtype=np.int32)
    _check("fit_cover", LIB.fit_cover(pp, pn, dp, dn, w, seen.ctypes.data, seen.size))
    v, vp, vn = _arg(values[tris], np.float32)
    out = np.zeros((h, w, values.shape[1]), dtype=np.float32)
    _check("fit_fill", LIB.fit_fill(pp, pn, seen.ctypes.data, seen.size, vp, vn, w, out.ctypes.data, out.size))
    return out, seen >= 0


def spread(image, seen, steps=12):
    out = np.ascontiguousarray(image, np.float32).copy()
    mask = np.ascontiguousarray(seen, np.uint8).copy()
    _check("fit_spread", LIB.fit_spread(out.ctypes.data, out.size, mask.ctypes.data, mask.size, mask.shape[1], int(steps)))
    return out


def sample(image, uv):
    if image.ndim == 2:
        image = image[..., None]
    h, w, d = image.shape
    img_c, ip, in_ = _arg(image, np.float32)
    at = np.empty((*uv.shape[:-1], 2), dtype=np.float64)
    at[..., 0] = np.clip(uv[..., 0] * w - 0.5, 0, w - 1.001)
    at[..., 1] = np.clip(uv[..., 1] * h - 0.5, 0, h - 1.001)
    at_c, ap, an = _arg(at, np.float64)
    out = np.empty((*uv.shape[:-1], d), dtype=np.float32)
    _check("fit_sample", LIB.fit_sample(ip, in_, w, d, ap, an, out.ctypes.data, out.size))
    return out


def blur(a, r):
    if r < 0.5:
        return a
    n = max(1, int(round(r * 0.97)))
    out = np.ascontiguousarray(a, np.float32).copy()
    two_d = out.ndim == 2
    if two_d:
        out = out[..., None]
    h, w, d = out.shape
    tmp = np.empty((w, h, d), dtype=np.float32)
    res = np.empty((h, w, d), dtype=np.float32)
    for _ in range(3):
        _check("fit_blur", LIB.fit_blur(out.ctypes.data, out.size, w, d, n, tmp.ctypes.data, tmp.size))
        _check("fit_blur", LIB.fit_blur(tmp.ctypes.data, tmp.size, h, d, n, res.ctypes.data, res.size))
        out, res = res, out
    return out[..., 0] if two_d else out


# --- interp.blood ---
def pchip(xs, ys, qx):
    xc, xp, xn = _arg(xs, np.float64)
    yc, yp, yn = _arg(ys, np.float64)
    qc, qp, qn = _arg(qx, np.float64)
    out = np.empty(qc.shape, dtype=np.float64)
    _check("fit_pchip", LIB.fit_pchip(xp, xn, yp, yn, qp, qn, out.ctypes.data, out.size))
    return out


def ear_move_lattice(o, n, step, e, ey, tx, ty):
    oc, op, on = _arg(o, np.float64)
    nc, np_, nn = _arg(n, np.int32)
    txc, txp, txn = _arg(tx, np.float64)
    tyc, typ, tyn = _arg(ty, np.float64)
    out = np.empty((int(nc[0]), int(nc[1]), int(nc[2]), 3), dtype=np.float64)
    _check(
        "fit_ear_move_lattice",
        LIB.fit_ear_move_lattice(op, on, np_, nn, float(step), float(e), float(ey), txp, txn, typ, tyn, out.ctypes.data, out.size),
    )
    return out


def head_wide_lattice(o, n, step, e, tx, ty):
    oc, op, on = _arg(o, np.float64)
    nc, np_, nn = _arg(n, np.int32)
    txc, txp, txn = _arg(tx, np.float64)
    tyc, typ, tyn = _arg(ty, np.float64)
    out = np.empty((int(nc[0]), int(nc[1]), int(nc[2]), 3), dtype=np.float64)
    _check(
        "fit_head_wide_lattice",
        LIB.fit_head_wide_lattice(op, on, np_, nn, float(step), float(e), txp, txn, typ, tyn, out.ctypes.data, out.size),
    )
    return out


def nose_wide_lattice(o, n, step, e, tip, wing, tx, ty):
    oc, op, on = _arg(o, np.float64)
    nc, np_, nn = _arg(n, np.int32)
    txc, txp, txn = _arg(tx, np.float64)
    tyc, typ, tyn = _arg(ty, np.float64)
    out = np.empty((int(nc[0]), int(nc[1]), int(nc[2]), 3), dtype=np.float64)
    _check(
        "fit_nose_wide_lattice",
        LIB.fit_nose_wide_lattice(
            op, on, np_, nn, float(step), float(e), float(tip), float(wing), txp, txn, typ, tyn, out.ctypes.data, out.size
        ),
    )
    return out


def gauss1d(src, sigma):
    sc, sp, sn = _arg(src, np.float64)
    out = np.empty_like(sc)
    _check("fit_gauss1d", LIB.fit_gauss1d(sp, sn, float(sigma), out.ctypes.data, out.size))
    return out


def nape_shift(z_vals, back, zn, span, sigma):
    zc, zp, zn_ = _arg(z_vals, np.float64)
    bc, bp, bn = _arg(back, np.float64)
    out = np.empty_like(zc)
    _check("fit_nape_shift", LIB.fit_nape_shift(zp, zn_, bp, bn, float(zn), float(span), float(sigma), out.ctypes.data, out.size))
    return out


# --- mesh.blood ---
def laplacian_smooth(row_ptr, col_idx, edge_w, vert_k, iters, verts):
    rp, rpp, rpn = _arg(row_ptr, np.int32)
    ci, cip, cin = _arg(col_idx, np.int32)
    ew, ewp, ewn = _arg(edge_w, np.float64)
    vk, vkp, vkn = _arg(vert_k, np.float64)
    out = np.ascontiguousarray(verts, np.float64).copy()
    _check("fit_laplacian_smooth", LIB.fit_laplacian_smooth(rpp, rpn, cip, cin, ewp, ewn, vkp, vkn, int(iters), out.ctypes.data, out.size))
    return out


def idw_lattice(pts, disp, grid_pts, k, eps):
    pc, pp, pn = _arg(pts, np.float32)
    dc, dp, dn = _arg(disp, np.float64)
    gc, gp, gn = _arg(grid_pts, np.float32)
    k_eff = min(int(k), pc.size // 3)
    out = np.empty((gc.size // 3, 3), dtype=np.float64)
    _check("fit_idw_lattice", LIB.fit_idw_lattice(pp, pn, dp, dn, gp, gn, k_eff, float(eps), out.ctypes.data, out.size))
    return out


def vertex_normals(verts, tris):
    vc, vp, vn = _arg(verts, np.float64)
    tc, tp, tn = _arg(tris, np.int32)
    out = np.empty_like(vc)
    if vc.size == 0:
        return out
    _check("fit_vertex_normals", LIB.fit_vertex_normals(vp, vn, tp, tn, out.ctypes.data, out.size))
    return out


def project_perspective(pts, r, u, f, target, dist, k, m):
    pc, pp, pn = _arg(pts, np.float64)
    rc, rp, rn = _arg(r, np.float64)
    uc, up, un = _arg(u, np.float64)
    fc, fp, fn = _arg(f, np.float64)
    tc, tp, tn = _arg(target, np.float64)
    n = pc.size // 3
    xy = np.empty((n, 2), dtype=np.float64)
    dep = np.empty(n, dtype=np.float64)
    _check(
        "fit_project_perspective",
        LIB.fit_project_perspective(pp, pn, rp, rn, up, un, fp, fn, tp, tn, float(dist), float(k), float(m), xy.ctypes.data, xy.size, dep.ctypes.data, dep.size),
    )
    return xy, dep


def similar_2d(a, b, w):
    ac, ap, an = _arg(a, np.float64)
    bc, bp, bn = _arg(b, np.float64)
    wc, wp, wn = _arg(w, np.float64)
    out = np.empty_like(ac)
    _check("fit_similar_2d", LIB.fit_similar_2d(ap, an, bp, bn, wp, wn, out.ctypes.data, out.size))
    return out


# --- color.blood ---
def srgb_to_lin_log(src, eps=2e-3):
    sc, sp, sn = _arg(src, np.uint8)
    out = np.empty(sc.shape, dtype=np.float32)
    _check("fit_srgb_to_lin_log", LIB.fit_srgb_to_lin_log(sp, sn, float(eps), out.ctypes.data, out.size))
    return out


def lin_log_to_srgb(src, eps=2e-3):
    sc, sp, sn = _arg(src, np.float32)
    out = np.empty(sc.shape, dtype=np.uint8)
    _check("fit_lin_log_to_srgb", LIB.fit_lin_log_to_srgb(sp, sn, float(eps), out.ctypes.data, out.size))
    return out


def gamma_blend(base, mask, tint):
    bc, bp, bn = _arg(base, np.uint8)
    mc, mp, mn = _arg(mask, np.float32)
    tc, tp, tn = _arg(tint, np.float32)
    out = np.empty(bc.shape, dtype=np.uint8)
    _check("fit_gamma_blend", LIB.fit_gamma_blend(bp, bn, mp, mn, tp, tn, out.ctypes.data, out.size))
    return out


def laplace_inpaint(hole, valid, img, iters):
    h, w = hole.shape[:2]
    hc, hp, hn = _arg(hole, np.uint8)
    vc, vp, vn = _arg(valid, np.uint8)
    out = np.ascontiguousarray(img, np.float32).copy()
    _check("fit_laplace_inpaint", LIB.fit_laplace_inpaint(hp, hn, vp, vn, w, h, int(iters), out.ctypes.data, out.size))
    return out


def neckflat_asym(l2):
    h, w = l2.shape[:2]
    lc, lp, ln = _arg(l2, np.float32)
    out = np.empty_like(lc)
    _check("fit_neckflat_asym", LIB.fit_neckflat_asym(lp, ln, w, h, out.ctypes.data, out.size))
    return out


def despot_mask(s, top, side):
    out = np.empty((int(s), int(s)), dtype=np.float32)
    _check("fit_despot_mask", LIB.fit_despot_mask(int(s), float(top), float(side), out.ctypes.data, out.size))
    return out


# --- image.blood ---
def mask_threshold(lab, bg):
    h, w = lab.shape[:2]
    lc, lp, ln = _arg(lab, np.uint8)
    bc, bp, bn = _arg(bg, np.float32)
    out = np.empty((h, w), dtype=np.uint8)
    _check("fit_mask_threshold", LIB.fit_mask_threshold(lp, ln, bp, bn, w, h, out.ctypes.data, out.size))
    return out


def cut_threshold(lab, bg, tol):
    h, w = lab.shape[:2]
    lc, lp, ln = _arg(lab, np.uint8)
    bc, bp, bn = _arg(bg, np.float32)
    out = np.empty((h, w), dtype=np.uint8)
    _check("fit_cut_threshold", LIB.fit_cut_threshold(lp, ln, bp, bn, w, h, float(tol), out.ctypes.data, out.size))
    return out


def morph(src, kw, kh, dilate):
    h, w = src.shape[:2]
    sc, sp, sn = _arg(src, np.uint8)
    out = np.empty((h, w), dtype=np.uint8)
    _check("fit_morph", LIB.fit_morph(sp, sn, w, h, kw, kh, int(bool(dilate)), out.ctypes.data, out.size))
    return out


def morph_open(src, kw, kh):
    return morph(morph(src, kw, kh, False), kw, kh, True)


def morph_close(src, kw, kh):
    return morph(morph(src, kw, kh, True), kw, kh, False)


def segs(row, min_len=5):
    rc, rp, rn = _arg(row, np.uint8)
    cap = max(1, (rn.value + 1) // 2)
    starts = np.empty(cap, dtype=np.int32)
    ends = np.empty(cap, dtype=np.int32)
    n = _check("fit_segs", LIB.fit_segs(rp, rn, int(min_len), starts.ctypes.data, starts.size, ends.ctypes.data, ends.size))
    return [(int(starts[i]), int(ends[i])) for i in range(n)]


def median_u8_3(samples):
    sc, sp, sn = _arg(samples, np.uint8)
    out = np.empty(3, dtype=np.float32)
    _check("fit_median_u8_3", LIB.fit_median_u8_3(sp, sn, sc.size // 3, out.ctypes.data, out.size))
    return out


def col_active(mask, rows, thresh):
    h, w = mask.shape[:2]
    mc, mp, mn = _arg(mask, np.uint8)
    out = np.empty(w, dtype=np.uint8)
    _check("fit_col_active", LIB.fit_col_active(mp, mn, w, h, int(rows), float(thresh), out.ctypes.data, out.size))
    return out


# --- extra.blood ---
def median1d(src, size):
    sc, sp, sn = _arg(src, np.float64)
    out = np.empty_like(sc)
    _check("fit_median1d", LIB.fit_median1d(sp, sn, int(size), out.ctypes.data, out.size))
    return out


def connected_components(n_verts, edge_u, edge_v):
    eu, eup, eun = _arg(edge_u, np.int32)
    ev, evp, evn = _arg(edge_v, np.int32)
    labels = np.empty(int(n_verts), dtype=np.int32)
    n = _check("fit_connected_components", LIB.fit_connected_components(int(n_verts), eup, eun, evp, evn, labels.ctypes.data, labels.size))
    return int(n), labels


def edt_2d(mask):
    h, w = mask.shape[:2]
    mc, mp, mn = _arg(mask, np.uint8)
    out = np.empty((h, w), dtype=np.float64)
    _check("fit_edt_2d", LIB.fit_edt_2d(mp, mn, w, h, out.ctypes.data, out.size))
    return out


def map_coords_3d(vol, coords):
    vc, vp, vn = _arg(vol, np.float64)
    nx, ny, nz = vc.shape
    cc, cp, cn = _arg(coords, np.float64)
    out = np.empty(cc.size // 3, dtype=np.float64)
    _check("fit_map_coords_3d", LIB.fit_map_coords_3d(vp, vn, nx, ny, nz, cp, cn, out.ctypes.data, out.size))
    return out


def gauss2d(src, sigma):
    h, w = src.shape[:2]
    sc, sp, sn = _arg(src, np.float32)
    out = np.empty((h, w), dtype=np.float32)
    _check("fit_gauss2d", LIB.fit_gauss2d(sp, sn, w, h, float(sigma), out.ctypes.data, out.size))
    return out


# --- geom.blood ---
def cc2d_labels(mask, conn=8):
    h, w = mask.shape[:2]
    mc, mp, mn = _arg(mask, np.uint8)
    labels = np.empty((h, w), dtype=np.int32)
    n = _check("fit_cc2d_labels", LIB.fit_cc2d_labels(mp, mn, w, h, int(conn), labels.ctypes.data, labels.size))
    return int(n), labels


def cc2d_with_stats(mask, conn=8):
    h, w = mask.shape[:2]
    n, labels = cc2d_labels(mask, conn=conn)
    stats = np.empty((n, 5), dtype=np.int32)
    _check(
        "fit_cc2d_stats",
        LIB.fit_cc2d_stats(labels.ctypes.data, labels.size, w, h, n, stats.ctypes.data, stats.size),
    )
    return int(n), labels, stats


def binary_fill_holes(mask):
    h, w = mask.shape[:2]
    mc, mp, mn = _arg(mask, np.uint8)
    out = np.empty((h, w), dtype=np.uint8)
    _check("fit_binary_fill_holes", LIB.fit_binary_fill_holes(mp, mn, w, h, out.ctypes.data, out.size))
    return out.astype(bool)


def convex_hull_2d(pts):
    pc, pp, pn = _arg(pts, np.float64)
    n = pc.size // 2
    out_idx = np.empty(max(1, n), dtype=np.int32)
    k = _check("fit_convex_hull_2d", LIB.fit_convex_hull_2d(pp, pn, out_idx.ctypes.data, out_idx.size))
    return out_idx[:k]


def sobel_2d(src):
    h, w = src.shape[:2]
    sc, sp, sn = _arg(src, np.float32)
    gx = np.empty((h, w), dtype=np.float32)
    gy = np.empty((h, w), dtype=np.float32)
    _check("fit_sobel_2d", LIB.fit_sobel_2d(sp, sn, w, h, gx.ctypes.data, gx.size, gy.ctypes.data, gy.size))
    return gx, gy


def morph_f32(src, kw, kh, dilate):
    h, w = src.shape[:2]
    sc, sp, sn = _arg(src, np.float32)
    out = np.empty((h, w), dtype=np.float32)
    _check("fit_morph_f32", LIB.fit_morph_f32(sp, sn, w, h, int(kw), int(kh), int(bool(dilate)), out.ctypes.data, out.size))
    return out


def warp_affine(src, M, dsize, nearest=False, replicate=False, border_value=0.0):
    arr = np.asarray(src, dtype=np.float32)
    two_d = arr.ndim == 2
    if two_d:
        arr = arr[..., None]
    sh, sw, ch = arr.shape
    dw, dh = int(dsize[0]), int(dsize[1])
    M3 = np.eye(3, dtype=np.float64)
    M3[:2, :] = np.asarray(M, dtype=np.float64)
    inv_m = np.linalg.inv(M3)[:2, :].ravel()
    sc, sp, sn = _arg(arr, np.float32)
    mc, mp, mn = _arg(inv_m, np.float64)
    out = np.empty((dh, dw, ch), dtype=np.float32)
    _check(
        "fit_warp_affine",
        LIB.fit_warp_affine(
            sp, sn, sw, sh, ch, mp, mn, dw, dh, 0 if nearest else 1, 1 if replicate else 0, float(border_value), out.ctypes.data, out.size
        ),
    )
    return out[..., 0] if two_d else out


def remap_2d(src, map_x, map_y, nearest=False, replicate=False, border_value=0.0):
    arr = np.asarray(src, dtype=np.float32)
    two_d = arr.ndim == 2
    if two_d:
        arr = arr[..., None]
    sh, sw, ch = arr.shape
    mx = np.ascontiguousarray(map_x, dtype=np.float32)
    my = np.ascontiguousarray(map_y, dtype=np.float32)
    shape_out = mx.shape
    sc, sp, sn = _arg(arr, np.float32)
    out = np.empty((*shape_out, ch), dtype=np.float32)
    _check(
        "fit_remap_2d",
        LIB.fit_remap_2d(
            sp,
            sn,
            sw,
            sh,
            ch,
            ctypes.c_void_p(mx.ctypes.data),
            ctypes.c_size_t(mx.size),
            ctypes.c_void_p(my.ctypes.data),
            ctypes.c_size_t(my.size),
            0 if nearest else 1,
            1 if replicate else 0,
            float(border_value),
            out.ctypes.data,
            out.size,
        ),
    )
    return out[..., 0] if two_d else out


def bgr_to_lab(bgr):
    bc, bp, bn = _arg(bgr, np.uint8)
    out = np.empty(bc.shape, dtype=np.float32)
    _check("fit_bgr_to_lab", LIB.fit_bgr_to_lab(bp, bn, out.ctypes.data, out.size))
    return out


def lab_diff_mask(lab, bg, wl=0.7, wa=1.6, wb=1.6, thresh=20.0):
    h, w = lab.shape[:2]
    lc, lp, ln = _arg(lab, np.float32)
    bc, bp, bn = _arg(bg, np.float32)
    out = np.empty((h, w), dtype=np.uint8)
    _check(
        "fit_lab_diff_mask",
        LIB.fit_lab_diff_mask(lp, ln, bp, bn, float(wl), float(wa), float(wb), float(thresh), out.ctypes.data, out.size),
    )
    return out


# --- solver.blood ---
def csr_cg(row_ptr, col_idx, vals, rhs, x0=None, tol=1e-4, maxiter=1500):
    rp, rpp, rpn = _arg(row_ptr, np.int32)
    ci, cip, cin = _arg(col_idx, np.int32)
    vc, vp, vn = _arg(vals, np.float64)
    bc, bp, bn = _arg(rhs, np.float64)
    x = np.zeros(bc.shape, dtype=np.float64) if x0 is None else np.ascontiguousarray(x0, dtype=np.float64).copy()
    iters = _check(
        "fit_csr_cg",
        LIB.fit_csr_cg(rpp, rpn, cip, cin, vp, vn, bp, bn, float(tol), int(maxiter), x.ctypes.data, x.size),
    )
    return x, int(iters)


def lstsq(A, b):
    ac = np.ascontiguousarray(A, dtype=np.float64)
    bc = np.ascontiguousarray(b, dtype=np.float64)
    one_d = bc.ndim == 1
    if one_d:
        bc = bc[:, None]
    m, n = ac.shape
    k = bc.shape[1]
    x = np.empty((n, k), dtype=np.float64)
    rc = _check(
        "fit_lstsq",
        LIB.fit_lstsq(ac.ctypes.data, ac.size, m, n, bc.ctypes.data, bc.size, k, x.ctypes.data, x.size),
    )
    if rc != 0:
        raise ValueError(f"fit_lstsq failed with code {rc} for shape ({m}, {n})")
    return x[:, 0] if one_d else x


def gauss2d_aniso(src, sigma, mode="reflect"):
    arr = np.asarray(src, dtype=np.float32)
    two_d = arr.ndim == 2
    if two_d:
        arr = arr[..., None]
    h, w, ch = arr.shape
    if isinstance(sigma, (int, float)):
        sy = sx = float(sigma)
    else:
        sy, sx = float(sigma[0]), float(sigma[1])
    sc, sp, sn = _arg(arr, np.float32)
    out = np.empty((h, w, ch), dtype=np.float32)
    m = 1 if mode == "nearest" else 0
    _check("fit_gauss2d_aniso", LIB.fit_gauss2d_aniso(sp, sn, w, h, ch, sy, sx, m, out.ctypes.data, out.size))
    return out[..., 0] if two_d else out


def gauss3d(src, sigma, mode="reflect"):
    arr = np.ascontiguousarray(src, dtype=np.float32)
    nx, ny, nz = arr.shape
    if isinstance(sigma, (int, float)):
        sx = sy = sz = float(sigma)
    else:
        sx, sy, sz = float(sigma[0]), float(sigma[1]), float(sigma[2])
    out = np.empty_like(arr)
    m = 1 if mode == "nearest" else 0
    _check("fit_gauss3d", LIB.fit_gauss3d(arr.ctypes.data, arr.size, nx, ny, nz, sx, sy, sz, m, out.ctypes.data, out.size))
    return out


def gauss1d_axis(src, sigma, axis=-1, mode="reflect"):
    arr = np.ascontiguousarray(src, dtype=np.float64)
    if arr.ndim == 1:
        return gauss1d(arr, sigma) if mode == "reflect" else gauss1d_axis(arr[:, None], sigma, axis=0, mode=mode)[:, 0]
    if arr.ndim == 2:
        ax = axis if axis >= 0 else axis + 2
        rows, cols = arr.shape
        out = np.empty_like(arr)
        m = 1 if mode == "nearest" else 0
        _check("fit_gauss1d_axis", LIB.fit_gauss1d_axis(arr.ctypes.data, arr.size, rows, cols, float(sigma), ax, m, out.ctypes.data, out.size))
        return out
    ax = axis if axis >= 0 else axis + arr.ndim
    if ax == arr.ndim - 1:
        flat = arr.reshape(-1, arr.shape[-1])
        return gauss1d_axis(flat, sigma, axis=1, mode=mode).reshape(arr.shape)
    moved = np.moveaxis(arr, ax, -1)
    res = gauss1d_axis(np.ascontiguousarray(moved).reshape(-1, moved.shape[-1]), sigma, axis=1, mode=mode)
    return np.moveaxis(res.reshape(moved.shape), -1, ax)


def median_axis(src, win, axis=0, mode="reflect"):
    arr = np.ascontiguousarray(src, dtype=np.float64)
    if arr.ndim == 1:
        if mode == "reflect":
            return median1d(arr, win)
        return median_axis(arr[:, None], win, axis=0, mode=mode)[:, 0]
    ax = axis if axis >= 0 else axis + arr.ndim
    rows, cols = arr.shape
    out = np.empty_like(arr)
    m = 1 if mode == "nearest" else 0
    _check("fit_median_axis", LIB.fit_median_axis(arr.ctypes.data, arr.size, rows, cols, int(win), ax, m, out.ctypes.data, out.size))
    return out


def map_coords_3d_mode(vol, coords, mode="nearest", cval=0.0):
    vc, vp, vn = _arg(vol, np.float64)
    nx, ny, nz = vc.shape
    cc, cp, cn = _arg(coords, np.float64)
    out = np.empty(cc.size // 3, dtype=np.float64)
    m = 1 if mode == "constant" else 0
    _check("fit_map_coords_3d_mode", LIB.fit_map_coords_3d_mode(vp, vn, nx, ny, nz, cp, cn, m, float(cval), out.ctypes.data, out.size))
    return out


def map_coords_2d(img, coords_yx, order=1, mode="nearest", cval=0.0):
    arr = np.asarray(img, dtype=np.float32)
    two_d = arr.ndim == 2
    if two_d:
        arr = arr[..., None]
    h, w, ch = arr.shape
    cc, cp, cn = _arg(coords_yx, np.float64)
    n = cc.size // 2
    sc, sp, sn = _arg(arr, np.float32)
    out = np.empty((n, ch), dtype=np.float32)
    m = 1 if mode == "constant" else 0
    _check("fit_map_coords_2d", LIB.fit_map_coords_2d(sp, sn, h, w, ch, cp, cn, int(order), m, float(cval), out.ctypes.data, out.size))
    return out[..., 0] if two_d else out


# --- pipeline.blood ---
def srgb_to_lin_f32(src):
    sc, sp, sn = _arg(src, np.float32)
    out = np.empty_like(sc)
    _check("fit_srgb_to_lin_f32", LIB.fit_srgb_to_lin_f32(sp, sn, out.ctypes.data, out.size))
    return out


def lin_to_srgb_f32(src):
    sc, sp, sn = _arg(src, np.float32)
    out = np.empty_like(sc)
    _check("fit_lin_to_srgb_f32", LIB.fit_lin_to_srgb_f32(sp, sn, out.ctypes.data, out.size))
    return out


def interp1d(qx, xs, ys, left=None, right=None, period=None):
    xc, xp, xn = _arg(xs, np.float64)
    yc, yp, yn = _arg(ys, np.float64)
    qc, qp, qn = _arg(qx, np.float64)
    out = np.empty(qc.shape, dtype=np.float64)
    use_edge = 1 if (left is not None or right is not None) else 0
    lv = float(ys[0] if left is None else left)
    rv = float(ys[-1] if right is None else right)
    pv = 0.0 if period is None else float(period)
    _check("fit_interp1d", LIB.fit_interp1d(xp, xn, yp, yn, qp, qn, lv, rv, use_edge, pv, out.ctypes.data, out.size))
    return out


def weighted_gather(w, idx, src):
    wc, wp, wn = _arg(w, np.float64)
    ic, ip, in_ = _arg(idx, np.int32)
    sc, sp, sn = _arg(src, np.float64)
    n, k = wc.shape
    c = sc.shape[1]
    out = np.empty((n, c), dtype=np.float64)
    _check("fit_weighted_gather", LIB.fit_weighted_gather(wp, wn, ip, in_, sp, sn, n, k, c, out.ctypes.data, out.size))
    return out


def strand_blend(w, guides):
    wc, wp, wn = _arg(w, np.float64)
    gc, gp, gn = _arg(guides, np.float64)
    n, ng = wc.shape
    tail = gc.shape[1:]
    kc = int(np.prod(tail))
    out = np.empty((n, *tail), dtype=np.float64)
    _check("fit_strand_blend", LIB.fit_strand_blend(wp, wn, gp, gn, n, ng, kc, out.ctypes.data, out.size))
    return out


def hair_ao(pts, nrm, seg_len, vox_step=0.25, pad_vox=2, s_min=0.35, s_max=3.6, s_step=0.35, sigma=0.7):
    pc, pp, pn = _arg(pts, np.float64)
    nc, np_, nn = _arg(nrm, np.float64)
    sc, sp, sn = _arg(np.atleast_1d(seg_len), np.float64)  # one length for all, or one for each strand
    if pc.shape[0] % sc.size:
        raise ValueError("hair_ao: points do not divide into strands")
    out = np.empty(pc.shape[0], dtype=np.float64)
    _check(
        "fit_hair_ao",
        LIB.fit_hair_ao(pp, pn, np_, nn, sp, sn, float(vox_step), int(pad_vox), float(s_min), float(s_max), float(s_step), float(sigma), out.ctypes.data, out.size),
    )
    return out


def hair_tone_field(num, den):
    nc, np_, nn = _arg(num, np.float32)
    dc, dp, dn = _arg(den, np.float32)
    nx, ny, nz = dc.shape
    out = np.empty((nx, ny, nz, 3), dtype=np.float32)
    _check("fit_hair_tone_field", LIB.fit_hair_tone_field(np_, nn, dp, dn, nx, ny, nz, out.ctypes.data, out.size))
    return out


def smooth_field_2d(num, den, sigma, eps=1e-3):
    arr = np.asarray(num, dtype=np.float32)
    two_d = arr.ndim == 2
    if two_d:
        arr = arr[..., None]
    h, w, ch = arr.shape
    nc, np_, nn = _arg(arr, np.float32)
    dc, dp, dn = _arg(den, np.float32)
    out = np.empty((h, w, ch), dtype=np.float32)
    _check("fit_smooth_field_2d", LIB.fit_smooth_field_2d(np_, nn, dp, dn, w, h, ch, float(sigma), float(eps), out.ctypes.data, out.size))
    return out[..., 0] if two_d else out


def profile_align(ed, er, ry, s_vals, ty_offs, ty_base=0.0, pivot=0.0, min_frac=0.95, sign_mode=0):
    edc, edp, edn = _arg(ed, np.float64)
    erc, erp, ern = _arg(er, np.float64)
    ryc, ryp, ryn = _arg(ry, np.int32)
    sc, sp, sn = _arg(s_vals, np.float64)
    tc, tp, tn = _arg(ty_offs, np.float64)
    out = np.empty(4, dtype=np.float64)
    _check(
        "fit_profile_align",
        LIB.fit_profile_align(edp, edn, erp, ern, ryp, ryn, sp, sn, tp, tn, float(ty_base), float(pivot), float(min_frac), int(sign_mode), out.ctypes.data, out.size),
    )
    return float(out[0]), float(out[1]), float(out[2]), float(out[3])


def structure_tensor_dir(gx, gy, s_fine):
    h, w = gx.shape[:2]
    xc, xp, xn = _arg(gx, np.float32)
    yc, yp, yn = _arg(gy, np.float32)
    out_dir = np.empty((h, w, 2), dtype=np.float32)
    out_coh = np.empty((h, w), dtype=np.float32)
    _check(
        "fit_structure_tensor_dir",
        LIB.fit_structure_tensor_dir(xp, xn, yp, yn, w, h, float(s_fine), out_dir.ctypes.data, out_dir.size, out_coh.ctypes.data, out_coh.size),
    )
    return out_dir, out_coh


def idw_points(pts, disp, queries, k=8, sigma=0.35, eps=1e-9, power=2.0, mode=0):
    pc, pp, pn = _arg(pts, np.float32)
    dc, dp, dn = _arg(disp, np.float64)
    qc, qp, qn = _arg(queries, np.float32)
    k_eff = min(int(k), pc.size // 3)
    out = np.empty((qc.size // 3, 3), dtype=np.float64)
    _check(
        "fit_idw_points",
        LIB.fit_idw_points(pp, pn, dp, dn, qp, qn, k_eff, float(sigma), float(eps), float(power), int(mode), out.ctypes.data, out.size),
    )
    return out


def distance_transfer_2d(src, valid):
    arr = np.asarray(src, dtype=np.float32)
    two_d = arr.ndim == 2
    if two_d:
        arr = arr[..., None]
    h, w, ch = arr.shape
    sc, sp, sn = _arg(arr, np.float32)
    vc, vp, vn = _arg(valid, np.uint8)
    out = np.empty((h, w, ch), dtype=np.float32)
    dist = np.empty((h, w), dtype=np.float64)
    _check("fit_distance_transfer_2d", LIB.fit_distance_transfer_2d(sp, sn, vp, vn, w, h, ch, out.ctypes.data, out.size, dist.ctypes.data, dist.size))
    return (out[..., 0] if two_d else out), dist


def silhouette_widths(mask, y0, t, qs):
    h, w = mask.shape[:2]
    mc, mp, mn = _arg(mask, np.uint8)
    qc, qp, qn = _arg(qs, np.float64)
    out = np.empty(qc.shape, dtype=np.float64)
    _check("fit_silhouette_widths", LIB.fit_silhouette_widths(mp, mn, w, h, int(y0), int(t), qp, qn, out.ctypes.data, out.size))
    return out


def silhouette_depths(mask, y0, t, side):
    h, w = mask.shape[:2]
    mc, mp, mn = _arg(mask, np.uint8)
    out = np.empty(7 if side else 5, dtype=np.float64)
    _check("fit_silhouette_depths", LIB.fit_silhouette_depths(mp, mn, w, h, int(y0), int(t), int(bool(side)), out.ctypes.data, out.size))
    return out


# --- outline.blood ---
def window_edge(pos, val, use, at, half, least):
    """groom.py edge_() of the values in every window: evenly spaced middles `at`, `half` to each side"""
    p, pp, pn = _arg(pos, np.float64)
    v, vp, vn = _arg(val, np.float64)
    u, up, un = _arg(use, np.uint8)
    a, ap, an = _arg(at, np.float64)
    out = np.empty(a.size)
    _check(
        "fit_window_edge", LIB.fit_window_edge(pp, pn, vp, vn, up, un, ap, an, half, least, out.ctypes.data, out.size)
    )
    return out


def window_percentile(pos, val, use, at, half, least, q):
    """np.percentile(values, q) in every window"""
    p, pp, pn = _arg(pos, np.float64)
    v, vp, vn = _arg(val, np.float64)
    u, up, un = _arg(use, np.uint8)
    a, ap, an = _arg(at, np.float64)
    out = np.empty(a.size)
    _check(
        "fit_window_percentile",
        LIB.fit_window_percentile(pp, pn, vp, vn, up, un, ap, an, half, least, q / 100, out.ctypes.data, out.size),
    )
    return out


def bone_moves(rest, posed, weights, moves, rounds):
    """wardrobe.py unposed(): the bones' stiff moves (n, 4 rows, 3) that best carry the skin from rest to posed, bettered `rounds` times. Returns them and what every point is still off by."""
    a, ap, an = _arg(rest, np.float64)
    b, bp, bn = _arg(posed, np.float64)
    bone, point = np.nonzero(np.asarray(weights).T)
    w, wp, wn = _arg(np.asarray(weights)[point, bone], np.float64)
    i, ip, in_ = _arg(point, np.int32)
    r, rp, rn = _arg(np.searchsorted(bone, np.arange(len(moves) + 1)), np.int32)
    m = np.array(moves, np.float64)
    left, sums = np.empty(a.shape), np.empty((len(m), 17))

    def once():
        args = (ap, an, bp, bn, rp, rn, ip, in_, wp, wn, m.ctypes.data, m.size)
        _check("fit_bone_sums", LIB.fit_bone_sums(*args, left.ctypes.data, left.size, sums.ctypes.data, sums.size))

    for _ in range(rounds):
        once()
        k = sums[:, 0] > 12
        s = sums[k, 1:] / sums[k, 1:2]
        ca, cb = s[:, 1:4], s[:, 4:7]
        U, _, V = np.linalg.svd(s[:, 7:].reshape(-1, 3, 3) - ca[:, :, None] * cb[:, None])
        U[:, :, 2] *= np.sign(np.linalg.det(U @ V))[:, None]
        Q = U @ V
        m[k] = np.concatenate([Q, cb[:, None] - ca[:, None] @ Q], 1)
    once()
    return m, left


# --- solve_fit.blood ---
def solve_linear(a, b):
    """Solve dense linear system A * x = b via Gaussian elimination with partial pivoting."""
    ac, ap, an = _arg(a, np.float64)
    bc, bp, bn = _arg(b, np.float64)
    n = int(bc.shape[0])
    out = np.empty(n, dtype=np.float64)
    ret = _check("fit_solve_linear", LIB.fit_solve_linear(ap, an, bp, bn, n, out.ctypes.data, out.size))
    if ret != 0:
        raise np.linalg.LinAlgError("Singular matrix in fit_solve_linear")
    return out


def solve_jacobian(bu, inv, dirs, sd):
    """Assemble solve.py Jacobian G (m x k) = einsum('kij,ij->ki', Bu[:, inv], D).T * sd."""
    buc, bup, bun = _arg(bu, np.float64)
    k, nu, _ = buc.shape
    ic, ip, in_ = _arg(inv, np.int32)
    dc, dp, dn = _arg(dirs, np.float64)
    sc, sp, sn = _arg(sd, np.float64)
    m = int(ic.shape[0])
    out = np.empty((m, k), dtype=np.float64)
    _check(
        "fit_solve_jacobian",
        LIB.fit_solve_jacobian(bup, bun, k, nu, ip, in_, dp, dn, sp, sn, out.ctypes.data, out.size),
    )
    return out


def solve_step(g, w, y, lmat, x, lam, smo):
    """Assemble and solve solve.py Gauss-Newton normal equations for dx."""
    gc, gp, gn = _arg(g, np.float64)
    m, k = gc.shape
    wc, wp, wn = _arg(w, np.float64)
    yc, yp, yn = _arg(y, np.float64)
    lc, lp, ln = _arg(lmat, np.float64)
    ml = int(lc.shape[0]) if lc.ndim == 2 else 0
    xc, xp, xn = _arg(x, np.float64)
    dx = np.empty(k, dtype=np.float64)
    ret = _check(
        "fit_solve_step",
        LIB.fit_solve_step(
            gp, gn, m, k, wp, wn, yp, yn, lp, ln, ml, xp, xn, float(lam), float(smo), dx.ctypes.data, dx.size
        ),
    )
    if ret != 0:
        raise np.linalg.LinAlgError("Singular normal equations in fit_solve_step")
    return dx


# --- groom_fit.blood ---
def cubic_spline_resample(pts, tt, dense=400):
    """groom.py spline(P): centripetal natural cubic spline resampled uniformly by arc length."""
    pc, pp, pn = _arg(pts, np.float64)
    n = int(pc.shape[0])
    tc, tp, tn = _arg(tt, np.float64)
    out = np.empty((int(tc.size), 3), dtype=np.float64)
    _check(
        "fit_cubic_spline_resample",
        LIB.fit_cubic_spline_resample(pp, pn, n, tp, tn, int(dense), out.ctypes.data, out.size),
    )
    return out


def off_skin_propagate(push, tt, decay=0.86, ramp_hi=0.06):
    """groom.py off_skin() bidirectional max-decay propagation + root smoothstep ramp."""
    pc, pp, pn = _arg(push, np.float64)
    n_strands, k = pc.shape
    tc, tp, tn = _arg(tt, np.float64)
    out = np.empty_like(pc)
    _check(
        "fit_off_skin_propagate",
        LIB.fit_off_skin_propagate(
            pp, pn, n_strands, k, tp, tn, float(decay), float(ramp_hi), out.ctypes.data, out.size
        ),
    )
    return out


# --- facepaint_fit.blood ---
def face_hollow(verts, tris, vn, r=0.42):
    """facepaint.py hollow(X, T, VN, r) using a 3D spatial hash grid in Blood."""
    vc, vp, vn_sz = _arg(verts, np.float64)
    tc, tp, tn = _arg(tris, np.int32)
    nc, np_, nn = _arg(vn, np.float64)
    out = np.empty(int(vc.shape[0]), dtype=np.float64)
    _check("fit_face_hollow", LIB.fit_face_hollow(vp, vn_sz, tp, tn, np_, nn, float(r), out.ctypes.data, out.size))
    return out


# --- wardrobe_fit.blood ---
def _edges_to_csr(nv, edges):
    if len(edges) == 0:
        return np.zeros(nv + 1, dtype=np.int32), np.empty(0, dtype=np.int32)
    e = np.asarray(edges, dtype=np.int32)
    src = np.concatenate([e[:, 0], e[:, 1]])
    dst = np.concatenate([e[:, 1], e[:, 0]])
    order = np.argsort(src, kind="stable")
    src, dst = src[order], dst[order]
    counts = np.bincount(src, minlength=nv).astype(np.int32)
    ptr = np.empty(nv + 1, dtype=np.int32)
    ptr[0] = 0
    np.cumsum(counts, out=ptr[1:])
    return ptr, np.ascontiguousarray(dst, dtype=np.int32)


def mesh_relax(x, rim_mask, rim_edges, all_edges, turns=12, rim_turns=60):
    """wardrobe.py relax() Taubin-like rim + interior edge smoothing loop in Blood."""
    xc = np.ascontiguousarray(x, dtype=np.float64).copy()
    nv = int(xc.shape[0])
    rm, rmp, rmn = _arg(rim_mask, np.uint8)
    rptr, ridx = _edges_to_csr(nv, rim_edges)
    aptr, aidx = _edges_to_csr(nv, all_edges)
    rp_c, rp_p, rp_n = _arg(rptr, np.int32)
    ri_c, ri_p, ri_n = _arg(ridx, np.int32)
    ap_c, ap_p, ap_n = _arg(aptr, np.int32)
    ai_c, ai_p, ai_n = _arg(aidx, np.int32)
    _check(
        "fit_mesh_relax",
        LIB.fit_mesh_relax(
            nv,
            rmp,
            rmn,
            rp_p,
            rp_n,
            ri_p,
            ri_n,
            ap_p,
            ap_n,
            ai_p,
            ai_n,
            int(turns),
            int(rim_turns),
            xc.ctypes.data,
            xc.size,
        ),
    )
    return xc


def mesh_normals_raw(verts, tris):
    """wardrobe.py normals(V, T): area-weighted vertex normals normalized with +1e-9 guard."""
    vc, vp, vn_sz = _arg(verts, np.float64)
    tc, tp, tn = _arg(tris, np.int32)
    out = np.empty_like(vc)
    _check("fit_mesh_normals_raw", LIB.fit_mesh_normals_raw(vp, vn_sz, tp, tn, out.ctypes.data, out.size))
    return out

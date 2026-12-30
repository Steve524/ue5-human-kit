"""Compiled Blood kernels for ue5-portrait (portraitnative), following engine/bake.py conventions.
Where the shared library is absent or fails to load, LIB is None and sheets.py uses its numpy/OpenCV fallback."""

import ctypes
import os
import platform
import sys

import numpy as np


def _lib_name():
    if os.name == "nt":
        return "portraitnative.dll"
    if sys.platform == "darwin":
        return "libportraitnative.dylib"
    return "libportraitnative.so"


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

    lib.pt_mask_threshold.argtypes = [vp, sz, vp, sz, u64, u64, vp, sz]
    lib.pt_mask_threshold.restype = i32

    lib.pt_cut_threshold.argtypes = [vp, sz, vp, sz, u64, u64, f32, vp, sz]
    lib.pt_cut_threshold.restype = i32

    lib.pt_morph.argtypes = [vp, sz, u64, u64, u64, u64, i32, vp, sz]
    lib.pt_morph.restype = i32

    lib.pt_segs.argtypes = [vp, sz, u64, vp, sz, vp, sz]
    lib.pt_segs.restype = i32

    lib.pt_col_active.argtypes = [vp, sz, u64, u64, u64, f32, vp, sz]
    lib.pt_col_active.restype = i32

    lib.pt_procrustes_error.argtypes = [vp, sz, vp, sz, u64]
    lib.pt_procrustes_error.restype = f32

    lib.pt_median_u8_3.argtypes = [vp, sz, u64, vp, sz]
    lib.pt_median_u8_3.restype = i32

    lib.pt_turned.argtypes = [vp, sz, vp, sz]
    lib.pt_turned.restype = i32


LIB = opened()


def _check(name, ret):
    if LIB.blood_last_trap_code():
        raise RuntimeError(f"{name}: {LIB.blood_last_trap_msg()}")
    return ret


def _arg(a, dtype):
    arr = np.ascontiguousarray(a, dtype=dtype)
    return arr, ctypes.c_void_p(arr.ctypes.data), ctypes.c_size_t(arr.size)


def mask_threshold(lab, bg):
    h, w = lab.shape[:2]
    lab_c, lp, ln = _arg(lab, np.uint8)
    bg_c, bp, bn = _arg(bg, np.float32)
    out = np.empty((h, w), dtype=np.uint8)
    _check("pt_mask_threshold", LIB.pt_mask_threshold(lp, ln, bp, bn, w, h, out.ctypes.data, out.size))
    return out


def cut_threshold(lab, bg, tol):
    h, w = lab.shape[:2]
    lab_c, lp, ln = _arg(lab, np.uint8)
    bg_c, bp, bn = _arg(bg, np.float32)
    out = np.empty((h, w), dtype=np.uint8)
    _check(
        "pt_cut_threshold",
        LIB.pt_cut_threshold(lp, ln, bp, bn, w, h, float(tol), out.ctypes.data, out.size),
    )
    return out


def morph(src, kw, kh, dilate):
    h, w = src.shape[:2]
    src_c, sp, sn = _arg(src, np.uint8)
    out = np.empty((h, w), dtype=np.uint8)
    _check("pt_morph", LIB.pt_morph(sp, sn, w, h, kw, kh, int(bool(dilate)), out.ctypes.data, out.size))
    return out


def morph_open(src, kw, kh):
    return morph(morph(src, kw, kh, False), kw, kh, True)


def morph_close(src, kw, kh):
    return morph(morph(src, kw, kh, True), kw, kh, False)


def segs(row, min_len=4):
    r_c, rp, rn = _arg(row, np.uint8)
    cap = max(1, (rn.value + 1) // 2)
    starts = np.empty(cap, dtype=np.int32)
    ends = np.empty(cap, dtype=np.int32)
    n = _check(
        "pt_segs",
        LIB.pt_segs(rp, rn, min_len, starts.ctypes.data, starts.size, ends.ctypes.data, ends.size),
    )
    return [(int(starts[i]), int(ends[i])) for i in range(n)]


def col_active(mask, rows, thresh):
    h, w = mask.shape[:2]
    m_c, mp, mn = _arg(mask, np.uint8)
    out = np.empty(w, dtype=np.uint8)
    _check("pt_col_active", LIB.pt_col_active(mp, mn, w, h, int(rows), float(thresh), out.ctypes.data, out.size))
    return out


def procrustes_error(a, b):
    a_c, ap, an = _arg(a, np.float32)
    b_c, bp, bn = _arg(b, np.float32)
    return float(_check("pt_procrustes_error", LIB.pt_procrustes_error(ap, an, bp, bn, a_c.shape[0])))


def median_u8_3(samples):
    s_c, sp, sn = _arg(samples, np.uint8)
    n = s_c.size // 3
    out = np.empty(3, dtype=np.float32)
    _check("pt_median_u8_3", LIB.pt_median_u8_3(sp, sn, n, out.ctypes.data, out.size))
    return out


def turned(m):
    m_c, mp, mn = _arg(m, np.float32)
    out = np.empty(3, dtype=np.float32)
    _check("pt_turned", LIB.pt_turned(mp, mn, out.ctypes.data, out.size))
    return float(out[0]), float(out[1]), float(out[2])

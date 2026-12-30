"""Draws triangles into arrays with numpy (or compiled Blood via fitnative): how the people's textures are baked, without a GPU."""

import importlib.util
from pathlib import Path

import numpy as np


def _load_native():
    path = Path(__file__).resolve().parent / "fitnative.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("fitnative", path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod if getattr(mod, "LIB", None) is not None else None


_NATIVE = _load_native()


def draw(xy, tris, size, values, depth=None, test=None):
    """values (vertices or corners given by tris, channels) spread over triangles. xy in pixels, y up. size (w, h).
    Returns (h, w, channels) and a mask. With depth, the highest wins. test(triangles, weights) can turn spots down."""
    if test is None and _NATIVE is not None:
        return _NATIVE.draw(xy, tris, size, values, depth)
    w, h = size
    out = np.zeros((h * w, values.shape[1]), np.float32)
    seen = np.zeros(h * w, bool)
    top = np.full(h * w, -1e9, np.float32)
    p = xy[tris].astype(np.float32)
    lost = ~np.isfinite(p).all((1, 2)) | (np.abs(p) > 20000).any((1, 2))
    p[lost] = 0
    lo = np.clip(np.floor(p.min(1) - 0.5).astype(int), 0, (w, h))
    hi = np.clip(np.ceil(p.max(1) + 0.5).astype(int), 0, (w, h))
    span = (hi - lo).max(1) + 1
    a, b, c = p[:, 0], p[:, 1], p[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    good = np.abs(area) > 1e-9
    k = 4
    while True:
        pick = np.nonzero(good & (span <= k) & ((span > k // 2) | (k == 4)))[0]
        if len(pick):
            gy, gx = np.mgrid[0:k, 0:k]
            gx, gy = gx.ravel(), gy.ravel()
            step = max(1, 4000000 // (k * k))
            for s in range(0, len(pick), step):
                t = pick[s : s + step]
                x, y = lo[t, 0, None] + gx, lo[t, 1, None] + gy
                px, py = x + 0.5, y + 0.5
                A, B, C = a[t], b[t], c[t]
                d = area[t, None]
                u = (
                    (B[:, 0, None] - px) * (C[:, 1, None] - py) - (B[:, 1, None] - py) * (C[:, 0, None] - px)
                ) / d
                v = (
                    (C[:, 0, None] - px) * (A[:, 1, None] - py) - (C[:, 1, None] - py) * (A[:, 0, None] - px)
                ) / d
                z = 1 - u - v
                inside = (
                    (u >= -0.001) & (v >= -0.001) & (z >= -0.001) & (x >= 0) & (y >= 0) & (x < w) & (y < h)
                )
                i, j = np.nonzero(inside)
                at = y[i, j] * w + x[i, j]
                bary = np.stack([u[i, j], v[i, j], z[i, j]], 1)
                f = tris[t[i]]
                if test is not None:
                    ok = test(t[i], bary)
                    at, bary, f = at[ok], bary[ok], f[ok]
                if depth is not None:
                    q = (depth[f] * bary).sum(1)
                    order = np.argsort(q)
                    at, bary, f, q = at[order], bary[order], f[order], q[order]
                    keep = q > top[at]
                    at, bary, f, q = at[keep], bary[keep], f[keep], q[keep]
                    top[at] = q
                out[at] = (values[f] * bary[..., None]).sum(1)
                seen[at] = True
        if k >= span.max(initial=1):
            break
        k *= 2
    return out.reshape(h, w, -1), seen.reshape(h, w)


def spread(image, seen, steps=12):
    """Lets the colours run past the edges of the islands, so mips don't show seams."""
    if _NATIVE is not None:
        return _NATIVE.spread(image, seen, steps)
    image, seen = image.copy(), seen.copy()
    for _ in range(steps):
        total, count = np.zeros_like(image), np.zeros(seen.shape, np.float32)
        for ax, d in ((0, 1), (0, -1), (1, 1), (1, -1)):
            s = np.roll(seen, d, ax)
            total += np.roll(image, d, ax) * s[..., None]
            count += s
        new = ~seen & (count > 0)
        image[new] = total[new] / count[new][:, None]
        seen |= new
    return image


def sample(image, uv):
    """Bilinear, uv (…, 2) 0 to 1 with v up; the image's row 0 is the bottom."""
    if _NATIVE is not None:
        return _NATIVE.sample(image, uv)
    h, w = image.shape[:2]
    x, y = np.clip(uv[..., 0] * w - 0.5, 0, w - 1.001), np.clip(uv[..., 1] * h - 0.5, 0, h - 1.001)
    i, j = x.astype(int), y.astype(int)
    fx, fy = (x - i)[..., None], (y - j)[..., None]
    if image.ndim == 2:
        image = image[..., None]
    return (
        (image[j, i] * (1 - fx) + image[j, i + 1] * fx) * (1 - fy)
        + (image[j + 1, i] * (1 - fx) + image[j + 1, i + 1] * fx) * fy
    ).astype(np.float32)


def blur(a, r):
    """Gaussian, by FFT-free box passes. r in pixels."""
    if _NATIVE is not None:
        return _NATIVE.blur(a, r)
    if r < 0.5:
        return a
    n = max(1, int(round(r * 0.97)))
    out = a.astype(np.float32)
    for _ in range(3):
        for ax in (0, 1):
            pad = [(n + 1, n) if i == ax else (0, 0) for i in range(out.ndim)]
            c = np.cumsum(np.pad(out, pad, mode="edge"), axis=ax, dtype=np.float64)
            hi = np.take(c, range(2 * n + 1, c.shape[ax]), ax)
            lo = np.take(c, range(0, c.shape[ax] - 2 * n - 1), ax)
            out = ((hi - lo) / (2 * n + 1)).astype(np.float32)
    return out

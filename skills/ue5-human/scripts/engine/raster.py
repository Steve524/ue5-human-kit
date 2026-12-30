"""Draws triangles into arrays with numpy: how the people's textures are baked, without a GPU."""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import bake


def draw(xy, tris, size, values, depth=None):
    """values (vertices or corners given by tris, channels) spread over triangles. xy in pixels, y up. size (w, h).
    Returns (h, w, channels) and a mask. With depth, the highest wins."""
    w, h = size
    if bake.LIB:
        p, on, out = bake.of(xy[tris]), np.empty((h, w), np.int32), np.zeros((h, w, values.shape[1]), np.float32)
        bake.call("bake_cover", p, bake.of(depth[tris] if depth is not None else ()), w, on)
        bake.call("bake_fill", p, on, bake.of(values[tris]), w, out)
        return out, on >= 0
    out = np.zeros((h * w, values.shape[1]), np.float32)
    seen = np.zeros(h * w, bool)
    top = np.full(h * w, -1e9, np.float32)
    p = xy[tris].astype(np.float32)
    lost = ~np.isfinite(p).all((1, 2)) | (np.abs(p) > 20000).any((1, 2))
    p[lost] = 0
    lo = np.clip(np.floor(p.min(1) - .5).astype(int), 0, (w, h))
    hi = np.clip(np.ceil(p.max(1) + .5).astype(int), 0, (w, h))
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
                t = pick[s:s + step]
                x, y = lo[t, 0, None] + gx, lo[t, 1, None] + gy
                px, py = x + .5, y + .5
                A, B, C = a[t], b[t], c[t]
                d = area[t, None]
                u = ((B[:, 0, None] - px) * (C[:, 1, None] - py) - (B[:, 1, None] - py) * (C[:, 0, None] - px)) / d
                v = ((C[:, 0, None] - px) * (A[:, 1, None] - py) - (C[:, 1, None] - py) * (A[:, 0, None] - px)) / d
                z = 1 - u - v
                inside = (u >= -.001) & (v >= -.001) & (z >= -.001) & (x >= 0) & (y >= 0) & (x < w) & (y < h)
                i, j = np.nonzero(inside)
                at = y[i, j] * w + x[i, j]
                bary = np.stack([u[i, j], v[i, j], z[i, j]], 1)
                f = tris[t[i]]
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
    """Lets the colours run past the edges of the islands, so mips don't show seams. Sideways the sheet goes round."""
    h, w = seen.shape
    if bake.LIB:
        out = np.array(image, np.float32, order="C")
        bake.call("bake_spread", out, bake.of(seen, np.uint8), w, steps)
        return out
    flat, seen = image.reshape(h * w, -1).copy(), seen.ravel().copy()

    def beside(at):
        y, x = np.divmod(at, w)
        return np.stack([(y - 1) % h * w + x, (y + 1) % h * w + x, y * w + (x - 1) % w, y * w + (x + 1) % w])
    known = seen.reshape(h, w)
    edge = np.nonzero((~known & (np.roll(known, 1, 0) | np.roll(known, -1, 0) | np.roll(known, 1, 1) | np.roll(known, -1, 1))).ravel())[0]
    for _ in range(steps):    # only the rim of what is known can grow
        near = beside(edge)
        on = seen[near]
        total = np.zeros((len(edge), flat.shape[1]), flat.dtype)
        for n, k in zip(near, on):
            total += flat[n] * k[:, None]
        flat[edge] = total / on.sum(0).astype(np.float32)[:, None]
        seen[edge] = True
        edge = np.unique(near[~seen[near]])
    return flat.reshape(image.shape)


def sample(image, uv):
    """Bilinear, uv (…, 2) 0 to 1 with v up; the image's row 0 is the bottom."""
    h, w = image.shape[:2]
    x, y = np.clip(uv[..., 0] * w - .5, 0, w - 1.001), np.clip(uv[..., 1] * h - .5, 0, h - 1.001)
    if image.ndim == 2:
        image = image[..., None]
    if bake.LIB:
        out = np.empty((*x.shape, image.shape[2]), np.float32)
        bake.call("bake_sample", bake.of(image), w, image.shape[2], np.stack([x, y], -1).astype(float), out)
        return out
    i, j = x.astype(int), y.astype(int)
    fx, fy = (x - i)[..., None], (y - j)[..., None]
    return ((image[j, i] * (1 - fx) + image[j, i + 1] * fx) * (1 - fy) + (image[j + 1, i] * (1 - fx) + image[j + 1, i + 1] * fx) * fy).astype(np.float32)


def blur(a, r):
    """Gaussian, by FFT-free box passes. r in pixels."""
    if r < .5:
        return a
    n = max(1, int(round(r * .97)))
    out = a.astype(np.float32)
    if bake.LIB:
        h, w = a.shape[:2]
        out, side, deep = bake.of(out), np.empty((w, h, *a.shape[2:]), np.float32), out.size // (h * w)
        for _ in range(3):
            bake.call("bake_blur", out, w, deep, n, side)
            bake.call("bake_blur", side, h, deep, n, out)
        return out
    for _ in range(3):
        for ax in (0, 1):
            pad = [(n + 1, n) if i == ax else (0, 0) for i in range(out.ndim)]
            c = np.cumsum(np.pad(out, pad, mode="edge"), axis=ax, dtype=np.float64)
            hi = np.take(c, range(2 * n + 1, c.shape[ax]), ax)
            lo = np.take(c, range(0, c.shape[ax] - 2 * n - 1), ax)
            out = ((hi - lo) / (2 * n + 1)).astype(np.float32)
    return out


def in_blood(a, *numbers):
    """Whether Blood does it: with many values, and only of the kinds with which it comes out as numpy has it, to the last bit."""
    return bake.LIB and isinstance(a, np.ndarray) and a.dtype == np.float32 and a.size > 9999 and all(type(n) in (int, float) for n in numbers)


def ease(a, b, x):
    """0 at a, 1 at b, and soft between."""
    if in_blood(x, a, b):
        out = np.empty(x.shape, np.float32)
        bake.call("bake_ease", bake.of(x), float(a), float(b - a), out)
        return out
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def unit(v):
    """Ways, (..., 3), each one long."""
    if in_blood(v) and v.shape[-1] == 3:
        out = np.empty(v.shape, np.float32)
        bake.call("bake_unit", bake.of(v), out)
        return out
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def inside(a, tri, shares):
    """Values given at the corners of triangles, (3 n, deep), at places inside them: the triangle of each, and its shares of the three corners."""
    if bake.LIB and a.dtype == np.float32 and shares.dtype == np.float64 and len(tri) > 9999:
        out = np.empty((len(tri), a.shape[1]), np.float32)
        bake.call("bake_take", bake.of(a), a.shape[1], bake.of(tri, np.int64), bake.of(shares, float), out)
        return out
    return sum(a[tri * 3 + j] * shares[:, j, None] for j in range(3)).astype(np.float32)


def lumps(q, cell, seed, octaves):
    q, total, much_n = np.asarray(q, np.float32), 0, 0
    for o in range(octaves):
        s = q / (np.array(cell, np.float32) / 2 ** o)
        i = np.floor(s).astype(np.int64)
        f = s - i
        f = f * f * (3 - 2 * f)
        got_ = 0
        for c_ in range(8):
            d = np.array([c_ & 1, c_ >> 1 & 1, c_ >> 2 & 1])
            n = i + d
            k = (n[..., 0] * 73856093 ^ n[..., 1] * 19349663 ^ n[..., 2] * 83492791 ^ (seed + o) * 2654435761) & 0xFFFFFFFF
            k = ((k ^ k >> 15) * 2246822519) & 0xFFFFFFFF
            k = ((k ^ k >> 13) * 3266489917) & 0xFFFFFFFF
            got_ = got_ + ((k ^ k >> 16) & 0xFFFF) / 65535 * np.where(d, f, 1 - f).prod(-1)
        total, much_n = total + got_ * .5 ** o, much_n + .5 ** o
    return total / much_n


def noise(q, cell, seed=0, octaves=3):
    """Soft noise from 0 to 1 at places in space, (n, 3); cell: how wide its largest lumps are, one number or three. Each spot stands alone, so all cores share the work."""
    q = np.asarray(q, np.float32)
    if bake.LIB:
        out = np.empty(len(q))
        bake.call("bake_lumps", bake.of(q), np.concatenate([np.broadcast_to(np.array(cell, np.float32) / 2 ** o, 3) for o in range(octaves)]).astype(np.float32), seed, out)
        return out
    many = min(8, os.cpu_count() or 1) if len(q) > 50000 else 1
    with ThreadPoolExecutor(many) as pool:
        return np.concatenate(list(pool.map(lambda part: lumps(part, cell, seed, octaves), np.array_split(q, many))))

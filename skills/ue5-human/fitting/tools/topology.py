"""Map a local body export onto the combined conforming mesh, including the neck seam."""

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


def remap(combined, body, triangles):
    if not len(triangles) or triangles.min() < 0 or triangles.max() >= len(body):
        raise ValueError("Invalid body indices")
    if _NATIVE is not None:
        distance, indices = _NATIVE.nearest_pt(combined, body)
    else:
        from scipy.spatial import cKDTree

        distance, indices = cKDTree(combined).query(body)
    if not np.isfinite(distance).all() or distance.max() > 0.01:
        raise ValueError("Body and combined mesh must share the same pose and coordinates (cm)")
    result = indices[triangles]
    if np.any(np.diff(np.sort(result, axis=1), axis=1) == 0):
        raise ValueError("Ambiguous seam in body mesh")
    return result


if __name__ == "__main__":

    def read(name, dtype="<f4"):
        return np.fromfile(name + ".bin", dtype).reshape(-1, 3)

    np.savez("topology.npz", tris=remap(read("combined"), read("body_v"), read("body_t", "<i4")))

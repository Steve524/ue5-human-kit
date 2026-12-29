"""Map a local body export onto the combined conforming mesh, including the neck seam."""

import numpy as np
from scipy.spatial import cKDTree


def remap(combined, body, triangles):
    if not len(triangles) or triangles.min() < 0 or triangles.max() >= len(body):
        raise ValueError("Invalid body indices")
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

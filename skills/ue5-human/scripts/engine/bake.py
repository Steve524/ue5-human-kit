"""The slow parts of the kit, written in Blood and built from native/ in the kit's repository, for the computers Blender 5.3 runs on. Where it does not
load (Windows without AVX2, macOS before 15) LIB is None, and everything that calls it has a slower way of its own."""
import ctypes
import os
import platform

import numpy as np


BUILT = {("Windows", "AMD64"): "bake.dll", ("Darwin", "arm64"): "libbake.dylib", ("Linux", "x86_64"): "libbake.so"}


def opened():
    name = BUILT.get((platform.system(), platform.machine()))
    if not name or name == "bake.dll" and not ctypes.windll.kernel32.IsProcessorFeaturePresent(40):    # 40: AVX2
        return None
    try:
        lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), name))
    except OSError:
        return None
    lib.blood_last_trap_msg.restype = ctypes.c_char_p
    return lib


LIB = opened()


def call(name, *given):
    """Arrays go as they are, so they have to be of the type the function takes, and in one piece."""
    said = []
    for g in given:
        if isinstance(g, np.ndarray):
            assert g.flags.c_contiguous
            said += [ctypes.c_void_p(g.ctypes.data), ctypes.c_size_t(g.size)]
        else:
            said.append(ctypes.c_double(g) if isinstance(g, float) else ctypes.c_int64(g))
    getattr(LIB, name)(*said)
    if LIB.blood_last_trap_code():
        raise RuntimeError(f"{name}: {LIB.blood_last_trap_msg()}")


def of(a, kind=np.float32):
    return np.ascontiguousarray(a, kind)

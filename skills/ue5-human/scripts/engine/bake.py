"""The slow parts of the kit, written in Blood: bake.dll, built from native/ in the kit's repository. Where it does not load (it is for 64-bit Windows)
LIB is None, and everything that calls it has a slower way of its own."""
import ctypes
import os
import platform

import numpy as np


def opened():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bake.dll")
    if os.name != "nt" or platform.machine() != "AMD64" or not ctypes.windll.kernel32.IsProcessorFeaturePresent(40):    # 40: AVX2
        return None
    try:
        lib = ctypes.CDLL(path)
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

#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

import zipfile, pickle, numpy as np, sys
DT = {"FloatStorage": np.float32, "LongStorage": np.int64, "IntStorage": np.int32, "ByteStorage": np.uint8,
      "DoubleStorage": np.float64, "HalfStorage": np.float16, "BoolStorage": np.bool_, "ShortStorage": np.int16, "CharStorage": np.int8}
class _St:
    def __init__(self, name): self.name = name
def load(path):
    z = zipfile.ZipFile(path)
    prefix = z.namelist()[0].split("/")[0]
    cache = {}
    def rebuild(storage, offset, size, stride, *a):
        arr = storage
        n = int(np.prod(size)) if len(size) else 1
        if len(size) == 0: return arr[offset]
        st = np.lib.stride_tricks.as_strided(arr[offset:], shape=size, strides=[s * arr.itemsize for s in stride])
        return np.array(st)
    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if name == "_rebuild_tensor_v2": return rebuild
            if mod == "torch" and name.endswith("Storage"): return _St(name)
            if mod == "collections" and name == "OrderedDict":
                import collections; return collections.OrderedDict
            if name == "_rebuild_parameter": return lambda d, *a: d
            return super().find_class(mod, name)
        def persistent_load(self, pid):
            typ, key, loc, numel = pid[1], pid[2], pid[3], pid[4]
            if key not in cache:
                dt = DT[typ.name] if isinstance(typ, _St) else np.float32
                cache[key] = np.frombuffer(z.read(f"{prefix}/data/{key}"), dtype=dt)
            return cache[key]
    return U(z.open(f"{prefix}/data.pkl")).load()
if __name__ == "__main__":
    o = load(sys.argv[1])
    def show(x, d=0):
        if isinstance(x, dict):
            for k, v in x.items(): print(" " * d, k); show(v, d + 2)
        elif isinstance(x, (list, tuple)):
            for v in x: show(v, d + 2)
        else: print(" " * d, type(x), getattr(x, "shape", x if not hasattr(x,'__len__') else len(x)), getattr(x,'dtype',''))
    show(o)

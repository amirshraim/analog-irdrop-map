"""Load object arrays from an untrusted .npz WITHOUT executing arbitrary pickle code:
only numpy array/dtype reconstruction and plain builtins are allowed."""
import zipfile, pickle, io, numpy as np, numpy.lib.format as F
ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
           ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
           ("numpy._core.multiarray", "scalar"), ("builtins", "list"), ("builtins", "dict")}
class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED: return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")
def load(path):
    out = {}; z = zipfile.ZipFile(path)
    for n in z.namelist():
        f = z.open(n); v = F.read_magic(f)
        shape, fortran, dtype = (F.read_array_header_1_0 if v == (1, 0) else F.read_array_header_2_0)(f)
        if dtype.hasobject: out[n[:-4]] = SafeUnpickler(io.BytesIO(f.read())).load()
        else: out[n[:-4]] = np.frombuffer(f.read(), dtype=dtype).reshape(shape, order="F" if fortran else "C")
    return out

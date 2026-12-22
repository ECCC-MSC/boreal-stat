"""Buffer views and missing-value helpers for NumPy zero-copy kernels."""
from std.memory import Pointer
from std.python import Python, PythonObject
from std.sys.info import simd_width_of

comptime SIMD_F64 = simd_width_of[DType.float64]()
comptime SIMD_F32 = simd_width_of[DType.float32]()


def ensure_float64_contig(arr: PythonObject) raises -> PythonObject:
    var np = Python.import_module("numpy")
    return np.ascontiguousarray(arr, dtype=np.float64)


def empty_like_f64(arr: PythonObject) raises -> PythonObject:
    var np = Python.import_module("numpy")
    var a = np.ascontiguousarray(arr, dtype=np.float64)
    return np.empty_like(a)


def numpy_size(arr: PythonObject) raises -> Int:
    return Int(py=arr.size)


def ptr_f64(arr: PythonObject) raises -> Pointer[mut=True, Float64, MutUntrackedOrigin]:
    return Pointer[mut=True, Float64, MutUntrackedOrigin](
        unsafe_from_address=Int(py=arr.ctypes.data)
    )

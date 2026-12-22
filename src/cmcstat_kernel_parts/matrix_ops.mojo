"""Matrix / series kernels (legacy mmult / mtrace / lagcor family).

Matrices are ``(nrows, ncols)`` column-oriented like classic diag dumps.
Time series are 1-D or trailing time on axis 0.
"""
from std.python import Python, PythonObject
from cmcstat_kernel_parts.core import ensure_float64_contig, empty_like_f64, ptr_f64, numpy_size


def matrix_multiply(a: PythonObject, b: PythonObject) raises -> PythonObject:
    """``A @ B`` (legacy: mmult column-mode product)."""
    var np = Python.import_module("numpy")
    var aa = np.ascontiguousarray(a, dtype=np.float64)
    var bb = np.ascontiguousarray(b, dtype=np.float64)
    if Int(py=aa.ndim) != 2 or Int(py=bb.ndim) != 2:
        raise Error("matrix_multiply needs 2-D arrays")
    if Int(py=aa.shape[1]) != Int(py=bb.shape[0]):
        raise Error("matrix_multiply: inner dimensions mismatch")
    return np.asarray(np.matmul(aa, bb), dtype=np.float64)


def matrix_multiply_transpose(a: PythonObject, b: PythonObject) raises -> PythonObject:
    """``A.T @ B`` (legacy: tmmult)."""
    var np = Python.import_module("numpy")
    var aa = np.ascontiguousarray(a, dtype=np.float64)
    var bb = np.ascontiguousarray(b, dtype=np.float64)
    if Int(py=aa.ndim) != 2 or Int(py=bb.ndim) != 2:
        raise Error("matrix_multiply_transpose needs 2-D arrays")
    if Int(py=aa.shape[0]) != Int(py=bb.shape[0]):
        raise Error("matrix_multiply_transpose: row dimensions mismatch")
    return np.asarray(np.matmul(aa.T, bb), dtype=np.float64)


def matrix_trace(a: PythonObject) raises -> PythonObject:
    """Trace of a square matrix (legacy: mtrace)."""
    var np = Python.import_module("numpy")
    var aa = np.ascontiguousarray(a, dtype=np.float64)
    if Int(py=aa.ndim) != 2:
        raise Error("matrix_trace needs 2-D array")
    if Int(py=aa.shape[0]) != Int(py=aa.shape[1]):
        raise Error("matrix_trace: matrix must be square")
    return np.asarray(np.trace(aa), dtype=np.float64)


def matrix_invert(a: PythonObject) raises -> PythonObject:
    """Dense inverse (legacy: minvers kernel via NumPy linalg)."""
    var np = Python.import_module("numpy")
    var aa = np.ascontiguousarray(a, dtype=np.float64)
    if Int(py=aa.ndim) != 2:
        raise Error("matrix_invert needs 2-D array")
    if Int(py=aa.shape[0]) != Int(py=aa.shape[1]):
        raise Error("matrix_invert: matrix must be square")
    return np.asarray(np.linalg.inv(aa), dtype=np.float64)


def lag_correlation(
    a: PythonObject, b: PythonObject, lag: PythonObject
) raises -> PythonObject:
    """Pearson correlation of two 1-D series at integer lag (legacy: lagcor kernel).

    Positive ``lag``: correlate ``a[lag:]`` with ``b[:-lag]`` (a leads).
    """
    var np = Python.import_module("numpy")
    var aa = np.ascontiguousarray(np.ravel(a), dtype=np.float64)
    var bb = np.ascontiguousarray(np.ravel(b), dtype=np.float64)
    var n = Int(py=aa.size)
    if n != Int(py=bb.size):
        raise Error("lag_correlation: series length mismatch")
    var L = Int(py=lag)
    if L < 0:
        L = -L
        # swap roles so positive lag means first arg leads
        var tmp = aa
        aa = bb
        bb = tmp
    if L >= n:
        raise Error("lag_correlation: |lag| >= length")
    var x = aa[L:]
    var y = bb[: n - L]
    var xm = Float64(py=x.mean())
    var ym = Float64(py=y.mean())
    var xd = x - xm
    var yd = y - ym
    var num = Float64(py=(xd * yd).sum())
    var den = Float64(py=np.sqrt((xd * xd).sum() * (yd * yd).sum()))
    if den == 0.0:
        return np.asarray(0.0, dtype=np.float64)
    return np.asarray(num / den, dtype=np.float64)


def record_correlation(a: PythonObject, b: PythonObject) raises -> PythonObject:
    """Pearson correlation of two equal-length flat records (legacy: fullcor pair)."""
    return lag_correlation(a, b, 0)

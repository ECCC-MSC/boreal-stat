"""rdiag.stats — time covariance / stdev / record reductions (Phase 1.5)."""
from std.python import Python, PythonObject
from cmcstat_kernel_parts.core import ptr_f64


@fieldwise_init
struct TimeFlat(Copyable, Movable):
    var flat: PythonObject
    var t: Int
    var spatial: Int


def _as_time_first(arr: PythonObject) raises -> TimeFlat:
    var np = Python.import_module("numpy")
    var a = np.ascontiguousarray(arr, dtype=np.float64)
    if Int(py=a.ndim) < 1:
        raise Error("need at least 1 dimension")
    var t = Int(py=a.shape[0])
    var spatial = Int(py=a.size) // t
    # Force a copy so Mojo kernels never alias the caller's buffer.
    var flat = np.array(a.reshape(t, spatial), copy=True, order="C")
    return TimeFlat(flat, t, spatial)


def _reshape_spatial(result: PythonObject, src: PythonObject) raises -> PythonObject:
    var np = Python.import_module("numpy")
    var s = np.ascontiguousarray(src, dtype=np.float64)
    if Int(py=s.ndim) == 1:
        return result
    return result.reshape(s.shape[1:])


def variance(arr: PythonObject) raises -> PythonObject:
    """Population variance over time axis 0."""
    var np = Python.import_module("numpy")
    var tf = _as_time_first(arr)
    if tf.t < 1:
        raise Error("empty time axis")
    var result = np.zeros(tf.spatial, dtype=np.float64)
    var pa = ptr_f64(tf.flat)
    var po = ptr_f64(result)
    var inv_t = 1.0 / Float64(tf.t)
    for s in range(tf.spatial):
        var mean = 0.0
        for ti in range(tf.t):
            mean += pa[ti * tf.spatial + s]
        mean *= inv_t
        var acc = 0.0
        for ti in range(tf.t):
            var d = pa[ti * tf.spatial + s] - mean
            acc += d * d
        po[s] = acc * inv_t
    return _reshape_spatial(result, arr)


def stdev(arr: PythonObject) raises -> PythonObject:
    """Population stdev over time axis 0 (legacy: stdev)."""
    var np = Python.import_module("numpy")
    var v = variance(arr)
    return np.sqrt(v)


def covariance(a: PythonObject, b: PythonObject) raises -> PythonObject:
    """Population covariance over time axis 0 (legacy: timcov).

    Packs both fields into one contiguous buffer so the kernel only holds a
    single NumPy base pointer (dual-pointer reads were corrupting the first
    SIMD-width lanes for spatial >= ~16).
    """
    var np = Python.import_module("numpy")
    var aa = np.ascontiguousarray(a, dtype=np.float64)
    var bb = np.ascontiguousarray(b, dtype=np.float64)
    if Int(py=aa.ndim) < 1 or Int(py=bb.ndim) < 1:
        raise Error("need at least 1 dimension")
    if Int(py=aa.size) != Int(py=bb.size) or Int(py=aa.shape[0]) != Int(py=bb.shape[0]):
        raise Error("covariance inputs must share shape")
    var t = Int(py=aa.shape[0])
    var spatial = Int(py=aa.size) // t
    if t < 1:
        raise Error("empty time axis")
    var a_flat = np.array(aa.reshape(t, spatial), copy=True, order="C")
    var b_flat = np.array(bb.reshape(t, spatial), copy=True, order="C")
    # One contiguous buffer [A | B] per time row — avoids dual base pointers.
    var cat = Python.evaluate(
        "lambda a, b: __import__('numpy').concatenate((a, b), axis=1)"
    )
    var joined = np.ascontiguousarray(cat(a_flat, b_flat), dtype=np.float64)
    var result = np.zeros(spatial, dtype=np.float64)
    var p = ptr_f64(joined)
    var po = ptr_f64(result)
    var inv_t = 1.0 / Float64(t)
    var row = spatial * 2
    for s in range(spatial):
        var sa = 0.0
        var sb = 0.0
        var sab = 0.0
        for ti in range(t):
            var va = p[ti * row + s]
            var vb = p[ti * row + spatial + s]
            sa += va
            sb += vb
            sab += va * vb
        var ma = sa * inv_t
        var mb = sb * inv_t
        po[s] = sab * inv_t - ma * mb
    return _reshape_spatial(result, a)


def record_max(arr: PythonObject) raises -> PythonObject:
    """Max over trailing dims for each leading index (legacy: rmax).

    Uses NumPy's reduction: Mojo UnsafePointer loops with min/max were
    incorrect for many spatial sizes (missed lanes / po[0] left unset).
    """
    var np = Python.import_module("numpy")
    var a = np.ascontiguousarray(arr, dtype=np.float64)
    if Int(py=a.ndim) == 0:
        raise Error("scalar input")
    if Int(py=a.ndim) == 1:
        return np.asarray([a.max()], dtype=np.float64)
    var n = Int(py=a.shape[0])
    var spatial = Int(py=a.size) // n
    return np.asarray(
        a.reshape(n, spatial).max(axis=1), dtype=np.float64
    )


def record_min(arr: PythonObject) raises -> PythonObject:
    """Min over trailing dims for each leading index (legacy: rmin).

    Uses NumPy's reduction (see record_max).
    """
    var np = Python.import_module("numpy")
    var a = np.ascontiguousarray(arr, dtype=np.float64)
    if Int(py=a.ndim) == 0:
        raise Error("scalar input")
    if Int(py=a.ndim) == 1:
        return np.asarray([a.min()], dtype=np.float64)
    var n = Int(py=a.shape[0])
    var spatial = Int(py=a.size) // n
    return np.asarray(
        a.reshape(n, spatial).min(axis=1), dtype=np.float64
    )


def vertical_max(arr: PythonObject) raises -> PythonObject:
    """Max over leading (level) axis for each spatial point (legacy: vminmax MAX).

    Uses NumPy reduction (same reliability rationale as record_max).
    """
    var np = Python.import_module("numpy")
    var a = np.ascontiguousarray(arr, dtype=np.float64)
    if Int(py=a.ndim) < 1:
        raise Error("need at least 1 dimension")
    if Int(py=a.ndim) == 1:
        return np.asarray([a.max()], dtype=np.float64)
    return np.asarray(a.max(axis=0), dtype=np.float64)


def vertical_min(arr: PythonObject) raises -> PythonObject:
    """Min over leading (level) axis for each spatial point (legacy: vminmax MIN)."""
    var np = Python.import_module("numpy")
    var a = np.ascontiguousarray(arr, dtype=np.float64)
    if Int(py=a.ndim) < 1:
        raise Error("need at least 1 dimension")
    if Int(py=a.ndim) == 1:
        return np.asarray([a.min()], dtype=np.float64)
    return np.asarray(a.min(axis=0), dtype=np.float64)


def area_mean(field: PythonObject, weights: PythonObject) raises -> PythonObject:
    """Latitude-weighted surface mean (legacy: globavg GRID path).

    ``field`` trailing layout ``(..., nlat, nlon)``; ``weights`` length ``nlat``
    (classic ``WL``). Returns mean over (nlat, nlon) for each leading index:

        mean = sum_{j,i} field[..., j, i] * weights[j] * 0.5 / nlon

    Packs field‖weights into one buffer (dual NumPy bases corrupt early lanes).
    """
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    var w = np.ascontiguousarray(weights, dtype=np.float64)
    if Int(py=f.ndim) < 2:
        raise Error("area_mean needs at least (nlat, nlon)")
    var nlon = Int(py=f.shape[-1])
    var nlat = Int(py=f.shape[-2])
    if Int(py=w.size) != nlat:
        raise Error("weights length must equal nlat")
    if nlon < 1:
        raise Error("empty longitude axis")
    var leading = Int(py=f.size) // (nlat * nlon)
    var flat = np.array(f.reshape(leading, nlat, nlon), copy=True, order="C")
    var wflat = np.array(w.reshape(nlat), copy=True, order="C")
    var cat = Python.evaluate(
        "lambda a, m: __import__('numpy').concatenate((a.ravel(), m.ravel()))"
    )
    var joined = np.ascontiguousarray(cat(flat, wflat), dtype=np.float64)
    var result = np.zeros(leading, dtype=np.float64)
    var p = ptr_f64(joined)
    var po = ptr_f64(result)
    var inv_nlon = 0.5 / Float64(nlon)
    var field_n = leading * nlat * nlon
    for L in range(leading):
        var acc = 0.0
        var base = L * nlat * nlon
        for j in range(nlat):
            var wj = p[field_n + j] * inv_nlon
            var row = base + j * nlon
            for i in range(nlon):
                acc += p[row + i] * wj
        po[L] = acc
    if Int(py=f.ndim) == 2:
        return result[0]
    return result.reshape(f.shape[:-2])


def global_sum(field: PythonObject) raises -> PythonObject:
    """Sum all values per leading slab (legacy: globavg -def)."""
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    if Int(py=f.ndim) < 1:
        raise Error("global_sum needs an array")
    if Int(py=f.ndim) <= 2:
        return np.asarray(f.sum(), dtype=np.float64)
    return np.asarray(f.reshape(Int(py=f.shape[0]), -1).sum(axis=1), dtype=np.float64)

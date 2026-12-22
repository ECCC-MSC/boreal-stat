"""Time-axis aggregate kernels (legacy timavg / inttim / dertim family)."""
from std.python import Python, PythonObject
from cmcstat_kernel_parts.core import ensure_float64_contig, empty_like_f64, ptr_f64, numpy_size


@fieldwise_init
struct TimeFlat(Copyable, Movable):
    var flat: PythonObject
    var t: Int
    var spatial: Int


def _as_time_first(arr: PythonObject) raises -> TimeFlat:
    """Accept (T, ...) arrays; flatten trailing dims into one spatial axis."""
    var np = Python.import_module("numpy")
    var a = np.ascontiguousarray(arr, dtype=np.float64)
    if Int(py=a.ndim) < 1:
        raise Error("time arrays need at least 1 dimension")
    var t = Int(py=a.shape[0])
    var spatial = Int(py=a.size) // t
    var flat = np.array(a.reshape(t, spatial), copy=True, order="C")
    return TimeFlat(flat, t, spatial)


def _reshape_spatial(result: PythonObject, src: PythonObject) raises -> PythonObject:
    var np = Python.import_module("numpy")
    var s = np.ascontiguousarray(src, dtype=np.float64)
    if Int(py=s.ndim) == 1:
        return result
    return result.reshape(s.shape[1:])


def mean(arr: PythonObject) raises -> PythonObject:
    """Time mean over axis 0 (legacy: timavg)."""
    var np = Python.import_module("numpy")
    var tf = _as_time_first(arr)
    if tf.t == 0:
        raise Error("empty time axis")
    var result = np.zeros(tf.spatial, dtype=np.float64)
    var pa = ptr_f64(tf.flat)
    var po = ptr_f64(result)
    var inv_t = 1.0 / Float64(tf.t)
    for s in range(tf.spatial):
        var acc = 0.0
        for ti in range(tf.t):
            acc += pa[ti * tf.spatial + s]
        po[s] = acc * inv_t
    return _reshape_spatial(result, arr)


def accumulate(arr: PythonObject) raises -> PythonObject:
    """Sum over time axis 0 (legacy: accumul fold / inttim / timsum)."""
    var np = Python.import_module("numpy")
    var tf = _as_time_first(arr)
    var result = np.zeros(tf.spatial, dtype=np.float64)
    var pa = ptr_f64(tf.flat)
    var po = ptr_f64(result)
    for s in range(tf.spatial):
        var acc = 0.0
        for ti in range(tf.t):
            acc += pa[ti * tf.spatial + s]
        po[s] = acc
    return _reshape_spatial(result, arr)


def max_time(arr: PythonObject) raises -> PythonObject:
    """Pointwise max over time axis 0 (legacy: timmax)."""
    var np = Python.import_module("numpy")
    var tf = _as_time_first(arr)
    if tf.t == 0:
        raise Error("empty time axis")
    var result = np.empty(tf.spatial, dtype=np.float64)
    var pa = ptr_f64(tf.flat)
    var po = ptr_f64(result)
    for s in range(tf.spatial):
        var m = pa[s]
        for ti in range(1, tf.t):
            var v = pa[ti * tf.spatial + s]
            if v > m:
                m = v
        po[s] = m
    return _reshape_spatial(result, arr)


def min_time(arr: PythonObject) raises -> PythonObject:
    """Pointwise min over time axis 0 (legacy: timmin)."""
    var np = Python.import_module("numpy")
    var tf = _as_time_first(arr)
    if tf.t == 0:
        raise Error("empty time axis")
    var result = np.empty(tf.spatial, dtype=np.float64)
    var pa = ptr_f64(tf.flat)
    var po = ptr_f64(result)
    for s in range(tf.spatial):
        var m = pa[s]
        for ti in range(1, tf.t):
            var v = pa[ti * tf.spatial + s]
            if v < m:
                m = v
        po[s] = m
    return _reshape_spatial(result, arr)


def sum_time(arr: PythonObject) raises -> PythonObject:
    """Sum over time axis 0 (fold; not classic inttim — see cumsum_time)."""
    return accumulate(arr)


def cumsum_time(arr: PythonObject) raises -> PythonObject:
    """Running sum along time axis 0 (legacy: inttim / timsum).

    Writes one output field per input timestep: out[t] = sum(in[0:t+1]).
    """
    var np = Python.import_module("numpy")
    var tf = _as_time_first(arr)
    if tf.t < 1:
        raise Error("cumsum_time needs at least 1 time step")
    var result = np.empty(tf.t * tf.spatial, dtype=np.float64)
    var pa = ptr_f64(tf.flat)
    var po = ptr_f64(result)
    for s in range(tf.spatial):
        var acc = 0.0
        for ti in range(tf.t):
            acc += pa[ti * tf.spatial + s]
            po[ti * tf.spatial + s] = acc
    var src = np.ascontiguousarray(arr, dtype=np.float64)
    if Int(py=src.ndim) == 1:
        return result.reshape(tf.t)
    var helper = Python.evaluate(
        "lambda a, t, src: a.reshape((t,) + tuple(src.shape[1:]))"
    )
    return helper(result, tf.t, src)


def diff_time(arr: PythonObject) raises -> PythonObject:
    """Forward differences: out[t] = in[t+1] - in[t] (NumPy ``diff`` style)."""
    var np = Python.import_module("numpy")
    var tf = _as_time_first(arr)
    if tf.t < 2:
        raise Error("diff_time needs at least 2 time steps")
    var n_out = (tf.t - 1) * tf.spatial
    var result = np.empty(n_out, dtype=np.float64)
    var pa = ptr_f64(tf.flat)
    var po = ptr_f64(result)
    for ti in range(tf.t - 1):
        for s in range(tf.spatial):
            po[ti * tf.spatial + s] = (
                pa[(ti + 1) * tf.spatial + s] - pa[ti * tf.spatial + s]
            )
    var src = np.ascontiguousarray(arr, dtype=np.float64)
    if Int(py=src.ndim) == 1:
        return result.reshape(tf.t - 1)
    var helper = Python.evaluate(
        "lambda a, t, src: a.reshape((t,) + tuple(src.shape[1:]))"
    )
    return helper(result, tf.t - 1, src)


def dertim(arr: PythonObject) raises -> PythonObject:
    """Classic dertim: out[0]=in[0], out[t]=in[t]-in[t-1] (same length as input)."""
    var np = Python.import_module("numpy")
    var tf = _as_time_first(arr)
    if tf.t < 1:
        raise Error("dertim needs at least 1 time step")
    var result = np.empty(tf.t * tf.spatial, dtype=np.float64)
    var pa = ptr_f64(tf.flat)
    var po = ptr_f64(result)
    for s in range(tf.spatial):
        po[s] = pa[s]
    for ti in range(1, tf.t):
        for s in range(tf.spatial):
            po[ti * tf.spatial + s] = (
                pa[ti * tf.spatial + s] - pa[(ti - 1) * tf.spatial + s]
            )
    var src = np.ascontiguousarray(arr, dtype=np.float64)
    if Int(py=src.ndim) == 1:
        return result.reshape(tf.t)
    var helper = Python.evaluate(
        "lambda a, t, src: a.reshape((t,) + tuple(src.shape[1:]))"
    )
    return helper(result, tf.t, src)


def deviation(arr: PythonObject, avg: PythonObject) raises -> PythonObject:
    """Subtract a spatial mean from each time slice (legacy: timdev).

    `avg` is the time-mean field with shape matching `arr[0, ...]` (or flat
    length `spatial`). Classic timdev takes SERA and precomputed AVGA.

    Mean is concatenated onto the series buffer so the kernel holds one input
    base pointer (dual NumPy bases corrupt early spatial lanes).
    """
    var np = Python.import_module("numpy")
    var tf = _as_time_first(arr)
    var mean_a = np.ascontiguousarray(avg, dtype=np.float64)
    if Int(py=mean_a.size) != tf.spatial:
        raise Error("deviation mean size must match spatial size of arr")
    var mean_flat = np.array(mean_a.reshape(tf.spatial), copy=True, order="C")
    var cat = Python.evaluate(
        "lambda a, m: __import__('numpy').concatenate((a.ravel(), m.ravel()))"
    )
    var joined = np.ascontiguousarray(cat(tf.flat, mean_flat), dtype=np.float64)
    var result = np.empty(tf.t * tf.spatial, dtype=np.float64)
    var p = ptr_f64(joined)
    var po = ptr_f64(result)
    var mean_off = tf.t * tf.spatial
    for ti in range(tf.t):
        for s in range(tf.spatial):
            po[ti * tf.spatial + s] = p[ti * tf.spatial + s] - p[mean_off + s]
    var src = np.ascontiguousarray(arr, dtype=np.float64)
    if Int(py=src.ndim) == 1:
        return result.reshape(tf.t)
    var helper = Python.evaluate(
        "lambda a, t, src: a.reshape((t,) + tuple(src.shape[1:]))"
    )
    return helper(result, tf.t, src)


def diff_sets(
    a: PythonObject, b: PythonObject, scale: PythonObject
) raises -> PythonObject:
    """Scaled set difference: scale * (b - a) (legacy: diftim kernel).

    Classic DIFTIM selects two timesteps then applies SIGN*(G2-G1)*CONST
    where CONST is 1 or 1/Δt. File/card selection stays in Python.
    """
    var aa = ensure_float64_contig(a)
    var bb = ensure_float64_contig(b)
    var n = numpy_size(aa)
    if n != numpy_size(bb):
        raise Error("diff_sets: array size mismatch")
    var s = Float64(py=scale)
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var pb = ptr_f64(bb)
    var po = ptr_f64(out)
    for i in range(n):
        po[i] = s * (pb[i] - pa[i])
    return out


def shift_time(
    arr: PythonObject, delt: PythonObject, circular: PythonObject
) raises -> PythonObject:
    """Shift along time axis 0 (legacy: shiftf).

    Positive ``delt`` moves samples toward the series start (``out[t]=in[t+delt]``).
    Circular wraps; non-circular zero-fills vacated samples.
    """
    var np = Python.import_module("numpy")
    var tf = _as_time_first(arr)
    var d = Int(py=delt)
    if d == 0:
        return np.ascontiguousarray(arr, dtype=np.float64)
    var circ = Bool(py=circular)
    var abs_d = d if d > 0 else -d
    if abs_d > tf.t:
        raise Error("shift_time: |delt| larger than time length")
    var result = np.empty(tf.t * tf.spatial, dtype=np.float64)
    var pa = ptr_f64(tf.flat)
    var po = ptr_f64(result)
    for ti in range(tf.t):
        var src_t = ti + d
        var valid = True
        if circ:
            src_t = ((src_t % tf.t) + tf.t) % tf.t
        else:
            if src_t < 0 or src_t >= tf.t:
                valid = False
        for s in range(tf.spatial):
            if valid:
                po[ti * tf.spatial + s] = pa[src_t * tf.spatial + s]
            else:
                po[ti * tf.spatial + s] = 0.0
    var src = np.ascontiguousarray(arr, dtype=np.float64)
    if Int(py=src.ndim) == 1:
        return result.reshape(tf.t)
    var helper = Python.evaluate(
        "lambda a, t, src: a.reshape((t,) + tuple(src.shape[1:]))"
    )
    return helper(result, tf.t, src)


def fill_constant(
    shape: PythonObject, value: PythonObject
) raises -> PythonObject:
    """Fill an array with a constant (legacy: timegen mode-1 kernel).

    ``shape`` is a sequence of ints; ``value`` is the fill (timestep).
    """
    var np = Python.import_module("numpy")
    var maker = Python.evaluate(
        "lambda s, v: __import__('numpy').full(tuple(s), float(v), dtype=__import__('numpy').float64)"
    )
    return maker(shape, value)

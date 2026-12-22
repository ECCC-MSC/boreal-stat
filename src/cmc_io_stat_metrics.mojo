"""Mojo pair metrics for parity gates (Python extension).

Build (from packages/stat with pixi/mojo on PATH):
  bash scripts/build_mojo_metrics.sh

Exposes ``pair_metrics_f32_into(a, b, out7)`` where ``out7`` is float64[7]:
n, e_max, e_mean, rmse, rel_rmse, bias, c_cor.
"""

from std.math import sqrt
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from std.python.numpy import from_numpy_array


comptime EPS: Float64 = 1.0e-30


def pair_metrics_f32_into(
    a: PythonObject, b: PythonObject, out7: PythonObject
) raises -> PythonObject:
    var np = Python.import_module("numpy")
    var aa_py = np.ascontiguousarray(a, dtype=np.float32).ravel()
    var bb_py = np.ascontiguousarray(b, dtype=np.float32).ravel()
    var oo_py = np.ascontiguousarray(out7, dtype=np.float64).ravel()
    var n = Int(py=np.size(aa_py))
    var nb = Int(py=np.size(bb_py))
    if nb < n:
        n = nb
    if Int(py=np.size(oo_py)) < 7:
        raise Error("out7 must have length >= 7")

    var aa = from_numpy_array[DType.float32](aa_py)
    var bb = from_numpy_array[DType.float32](bb_py)
    var oo = from_numpy_array[DType.float64](oo_py)
    var ap = aa.unsafe_ptr()
    var bp = bb.unsafe_ptr()
    var op = oo.unsafe_ptr()

    var sum_abs = 0.0
    var sum_diff = 0.0
    var sum_sq = 0.0
    var sum_y_sq = 0.0
    var sum_x = 0.0
    var sum_y = 0.0
    var sum_xy = 0.0
    var e_max = 0.0
    var nfin = 0

    var i = 0
    while i < n:
        var xv = Float64(ap[i])
        var yv = Float64(bp[i])
        if xv == xv and yv == yv:
            var d = xv - yv
            var ad = d if d >= 0.0 else -d
            if ad > e_max:
                e_max = ad
            sum_abs += ad
            sum_diff += d
            sum_sq += d * d
            sum_y_sq += yv * yv
            sum_x += xv
            sum_y += yv
            sum_xy += xv * yv
            nfin += 1
        i += 1

    if nfin == 0:
        var nanv = 0.0 / 0.0
        op[0] = 0.0
        op[1] = nanv
        op[2] = nanv
        op[3] = nanv
        op[4] = nanv
        op[5] = nanv
        op[6] = nanv
        _ = len(oo)
        return PythonObject(None)

    var nf = Float64(nfin)
    var rmse = sqrt(sum_sq / nf)
    var rms_y = sqrt(sum_y_sq / nf)
    var rel = rmse / (rms_y if rms_y > EPS else EPS)
    var mean_x = sum_x / nf
    var mean_y = sum_y / nf
    var cov = sum_xy - nf * mean_x * mean_y
    var vx = 0.0
    var vy = 0.0
    i = 0
    while i < n:
        var xv2 = Float64(ap[i])
        var yv2 = Float64(bp[i])
        if xv2 == xv2 and yv2 == yv2:
            var dx = xv2 - mean_x
            var dy = yv2 - mean_y
            vx += dx * dx
            vy += dy * dy
        i += 1
    var c_cor = 0.0 / 0.0
    if vx > 0.0 and vy > 0.0:
        c_cor = cov / sqrt(vx * vy)

    op[0] = nf
    op[1] = e_max
    op[2] = sum_abs / nf
    op[3] = rmse
    op[4] = rel
    op[5] = sum_diff / nf
    op[6] = c_cor
    _ = len(aa)
    _ = len(bb)
    _ = len(oo)
    return PythonObject(None)


@export
def PyInit_cmc_io_stat_metrics() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("cmc_io_stat_metrics")
        m.def_function[pair_metrics_f32_into]("pair_metrics_f32_into")
        return m.finalize()
    except e:
        abort(String("failed to create cmc_io_stat_metrics: ", e))

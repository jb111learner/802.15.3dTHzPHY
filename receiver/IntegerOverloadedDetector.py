"""Integer modified Gram-Schmidt, observation rotation and exact max-log search."""
import numpy as np
from fixedpoint.array import FixedPointArray
from fixedpoint.format import FixedPointFormat
from fixedpoint import arithmetic as ar
from fixedpoint.kernels.overloaded import checked_distance_differences
from receiver.PolarizedSearch import LEVELS


def _qr(ctx, h, mid):
    h = ctx.quantize(h, mid, role="matrix")
    q = np.empty((2,2),complex)
    r = np.zeros((2,2),complex)
    for column in range(2):
        residual = h[:,column].copy()
        for previous in range(column):
            product = ctx.mul(np.conj(q[:,previous]), residual, mid, role="product", a_role="matrix", b_role="matrix")
            coefficient = ctx.sum(product, mid, role="matrix", input_role="product")
            r[previous,column] = coefficient
            projection = ctx.mul(q[:,previous], coefficient, mid, role="matrix", a_role="matrix", b_role="matrix")
            residual = ctx.add(residual,-projection,mid,role="matrix",a_role="matrix",b_role="matrix")
        squared = ctx.mul(residual,np.conj(residual),mid,role="product",a_role="matrix",b_role="matrix")
        energy = np.real(ctx.sum(squared,mid,role="accumulator",input_role="product"))
        norm = ctx.sqrt(energy,mid,role="matrix",input_role="accumulator")
        if norm <= 0:
            raise np.linalg.LinAlgError("integer joint-detector QR is singular after quantization")
        r[column,column] = norm
        q[:,column] = ctx.div(residual,norm,mid,role="matrix",a_role="matrix",b_role="matrix")
    return q.conj().T, r


def integer_soft_ml(ctx, channel, received, noise_var, mid, cache):
    fmt = ctx.format_for(mid,"search")
    if not fmt.signed or fmt.fractional_length > 29:
        raise ValueError("integer joint-search requires signed search format with at most 29 fractional bits")
    n = len(received)
    r_codes, c_codes = np.empty((n,4),np.int64),np.empty((n,4),np.int64)
    z_codes = np.empty((n,4),np.int64)
    groups = {}
    for i in range(n):
        groups.setdefault(channel[i].tobytes(),[]).append(i)
    for key,indexes in groups.items():
        i = indexes[0]
        if key not in cache:
            qh,r = _qr(ctx, channel[i,:,:2],mid)
            c = ctx.matmul(qh,channel[i,:,2,None],mid,role="matrix",a_role="matrix",b_role="matrix")[:,0]
            rc = ctx.operand(np.array([r[0,0],r[0,1],r[1,1]]),mid,role="search")
            cc = ctx.operand(c,mid,role="search")
            cache[key] = (qh, np.array([rc.real[0],rc.real[1],rc.imag[1],rc.real[2]]),
                          np.array([cc.real[0],cc.imag[0],cc.real[1],cc.imag[1]]))
        qh,rc,cc = cache[key]
        r_codes[indexes],c_codes[indexes] = rc,cc
        rotated = ctx.matmul(qh,received[indexes].T,mid,role="output",a_role="matrix",b_role="input")
        zc = ctx.operand(rotated,mid,role="search")
        # R*constellation products have twice the search fraction length.
        z_codes[indexes] = ar.checked_mul(np.column_stack((zc.real[0],zc.imag[0],zc.real[1],zc.imag[1])),1 << fmt.fractional_length)
    levels = ctx.operand(LEVELS,mid,role="search").real
    # High precision coefficients do not require squaring unbounded products:
    # round residuals at an explicit metric stage before the integer squares.
    metric_fraction = int(ctx.module_config(mid).get("metric_residual_fractional_length",22))
    if not 1 <= metric_fraction <= 29:
        raise ValueError("metric residual fractional length must be in [1,29]")
    shift = max(0,2*fmt.fractional_length-metric_fraction) if fmt.fractional_length > 13 else 0
    rounding = {"nearest_even":0,"nearest_away":1,"toward_zero":2,"floor":3,"ceil":4}[fmt.rounding]
    differences = checked_distance_differences(r_codes,z_codes,c_codes,levels,shift,rounding)
    noise = ctx.operand(noise_var,mid,role="noise")
    # A positive one-LSB noise floor is explicit for noiseless/high-SNR inputs.
    noise = FixedPointArray(np.maximum(noise.real,1),noise.format)
    distance_format = FixedPointFormat(62,4*fmt.fractional_length-2*shift,rounding=fmt.rounding,
                                       saturation=False,overflow_policy="error")
    output = ar.div(FixedPointArray(differences,distance_format),noise,ctx.format_for(mid,"output"),
                    ctx._event(mid+".integer_llr"))
    ctx.record_coverage(mid,"operation","integer QR/rotation/full-precision integer finite-alphabet distances/max-log division; no candidate cap")
    ctx.coverage[mid]["derived_formats"] = {"search_distance":distance_format.to_dict(),
                                           "noise_floor_codes":1,"search_backend":"checked_int64",
                                           "metric_residual_shift":shift,"metric_residual_fractional_length":2*fmt.fractional_length-shift}
    return ctx._result(output,mid,mid+".llr","operation")

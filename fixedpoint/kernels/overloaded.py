"""Exact finite-alphabet max-log search on integer triangular coordinates.

Products retain full precision; squared-distance sums use checked int64 headroom.
No floating QR, distance, square root, candidate cap or floating search fallback.
"""
import numpy as np
try:
    from numba import njit, prange
except ImportError:
    def njit(*args, **kwargs):
        return lambda f: f
    prange = range


@njit(inline="always")
def _square(delta, shift, rounding):
    if shift:
        divisor = 1 << shift
        sign = -1 if delta < 0 else 1
        q, remainder = abs(delta) >> shift, abs(delta) & (divisor-1)
        if rounding == 3:  # floor
            q += sign < 0 and remainder != 0
        elif rounding == 4:  # ceil
            q += sign > 0 and remainder != 0
        elif rounding < 2:
            q += 2*remainder > divisor or (2*remainder == divisor and (rounding == 1 or q%2 != 0))
        delta = sign*q
    return delta*delta


@njit(inline="always")
def _nearest_axis(target, coefficient, levels, bit=-1, value=0, shift=0, rounding=0):
    best, index = 9223372036854775807, 0
    for i in range(16):
        if bit >= 0 and (((i ^ (i >> 1)) >> (3-bit)) & 1) != value:
            continue
        delta = target-coefficient*levels[i]
        distance = _square(delta,shift,rounding)
        if distance < best:
            best, index = distance, i
    return index


@njit(inline="always")
def _update(minima, t1r, t1i, lower, r11, levels, second, third, shift=0, rounding=0):
    # First layer is separable in I/Q because QR diagonals are real positive.
    axis_min = np.full((2,4,2), np.int64(9223372036854775807))
    real_min, imag_min = np.int64(9223372036854775807), np.int64(9223372036854775807)
    for i in range(16):
        er, ei = t1r-r11*levels[i], t1i-r11*levels[i]
        dr, di = _square(er,shift,rounding), _square(ei,shift,rounding)
        real_min, imag_min = min(real_min, dr), min(imag_min, di)
        gray = i ^ (i >> 1)
        for bit in range(4):
            value = (gray >> (3-bit)) & 1
            axis_min[0,bit,value] = min(axis_min[0,bit,value], dr)
            axis_min[1,bit,value] = min(axis_min[1,bit,value], di)
    cost = lower+real_min+imag_min
    for bit in range(4):
        for value in range(2):
            minima[0,bit,value] = min(minima[0,bit,value], lower+axis_min[0,bit,value]+imag_min)
            minima[0,bit+4,value] = min(minima[0,bit+4,value], lower+real_min+axis_min[1,bit,value])
    for stream in range(1,3):
        index = second if stream == 1 else third
        gi, gq = (index//16) ^ ((index//16)>>1), (index%16) ^ ((index%16)>>1)
        for bit in range(4):
            bi, bq = (gi >> (3-bit)) & 1, (gq >> (3-bit)) & 1
            minima[stream,bit,bi] = min(minima[stream,bit,bi], cost)
            minima[stream,bit+4,bq] = min(minima[stream,bit+4,bq], cost)


@njit(cache=True, parallel=True, nogil=True)
def distance_differences(r, z, c, levels, shift=0, rounding=0):
    """r=(N,4): r11,r12.real,r12.imag,r22; z,c=(N,4) interleaved IQ."""
    output = np.empty((len(z),3,8), np.int64)
    for obs in prange(len(z)):
        a,b,d,e = r[obs,0],r[obs,1],r[obs,2],r[obs,3]
        minima = np.full((3,8,2), np.int64(9223372036854775807))
        for third in range(256):
            sr, si = levels[third//16], levels[third%16]
            t1r = z[obs,0]-(c[obs,0]*sr-c[obs,1]*si)
            t1i = z[obs,1]-(c[obs,0]*si+c[obs,1]*sr)
            t2r = z[obs,2]-(c[obs,2]*sr-c[obs,3]*si)
            t2i = z[obs,3]-(c[obs,2]*si+c[obs,3]*sr)
            ir, iq = _nearest_axis(t2r,e,levels,-1,0,shift,rounding), _nearest_axis(t2i,e,levels,-1,0,shift,rounding)
            # Feasible initial points for every constrained set; all bits of the
            # first stream are handled by _update, second-stream bits explicitly.
            for trial in range(9):
                jr, jq = ir, iq
                if trial:
                    bit = (trial-1)%4
                    if trial <= 4:
                        value = 1-(((ir ^ (ir>>1)) >> (3-bit)) & 1)
                        jr = _nearest_axis(t2r,e,levels,bit,value,shift,rounding)
                    else:
                        value = 1-(((iq ^ (iq>>1)) >> (3-bit)) & 1)
                        jq = _nearest_axis(t2i,e,levels,bit,value,shift,rounding)
                vr, vi = levels[jr], levels[jq]
                er, ei = t2r-e*vr,t2i-e*vi
                _update(minima,t1r-(b*vr-d*vi),t1i-(b*vi+d*vr),_square(er,shift,rounding)+_square(ei,shift,rounding),a,levels,jr*16+jq,third,shift,rounding)
        # Enumerate every third/second pair that can improve any bit minimum.
        # The second-layer distance is a rigorous lower bound, not a beam cap.
        upper = np.max(minima)
        for third in range(256):
            sr,si = levels[third//16],levels[third%16]
            t1r = z[obs,0]-(c[obs,0]*sr-c[obs,1]*si)
            t1i = z[obs,1]-(c[obs,0]*si+c[obs,1]*sr)
            t2r = z[obs,2]-(c[obs,2]*sr-c[obs,3]*si)
            t2i = z[obs,3]-(c[obs,2]*si+c[obs,3]*sr)
            for second in range(256):
                vr,vi = levels[second//16],levels[second%16]
                er,ei = t2r-e*vr,t2i-e*vi
                lower = _square(er,shift,rounding)+_square(ei,shift,rounding)
                if lower > upper:
                    continue
                _update(minima,t1r-(b*vr-d*vi),t1i-(b*vi+d*vr),lower,a,levels,second,third,shift,rounding)
                upper = np.max(minima)
        output[obs] = minima[:,:,1]-minima[:,:,0]
    return output


def checked_distance_differences(r, z, c, levels, shift=0, rounding=0):
    """Prove all int64 intermediates fit before entering the compiled kernel."""
    max_r = max(abs(int(x)) for x in np.asarray(r).ravel())
    max_c = max(abs(int(x)) for x in np.asarray(c).ravel())
    max_z = max(abs(int(x)) for x in np.asarray(z).ravel())
    max_s = max(abs(int(x)) for x in levels)
    bound = max_z+(2*max_c+3*max_r)*max_s
    if not 0 <= shift <= 60 or rounding not in range(5):
        raise ValueError("invalid integer distance scaling")
    scaled_bound = (bound+(1 << shift)-1)//(1 << shift)
    if bound >= (1 << 60) or 4*scaled_bound*scaled_bound >= (1 << 60):
        raise OverflowError("integer joint-search distance exceeds 60-bit headroom; reduce search fractional precision")
    if np.any(np.asarray(r)[:,[0,3]] <= 0):
        raise np.linalg.LinAlgError("integer QR has a nonpositive diagonal after quantization")
    if len(np.unique(levels)) != 16:
        raise ValueError("joint-search format must distinguish all 16 QAM axis levels")
    return distance_differences(np.asarray(r,np.int64),np.asarray(z,np.int64),np.asarray(c,np.int64),np.asarray(levels,np.int64),shift,rounding)

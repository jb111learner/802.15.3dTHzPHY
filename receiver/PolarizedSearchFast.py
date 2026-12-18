"""Optional exact-search acceleration ported from the supplied experiment."""
import numpy as np
from numba import njit, prange

@njit(cache=True, parallel=True, nogil=True)
def hard_ml(r, z, c, constellation, scale):
    """精确硬 ML：256个第三路候选和二维有限星座球搜索。"""
    result = np.empty((len(z), 3), dtype=np.complex128)
    for obs in prange(len(z)):
        r11, r12, r22 = r[obs, 0, 0], r[obs, 0, 1], r[obs, 1, 1]
        best = np.inf
        for third in range(256):
            t1 = z[obs, 0] - c[obs, 0] * constellation[third]
            t2 = z[obs, 1] - c[obs, 1] * constellation[third]
            u2 = t2 / r22
            s1 = _slice((t1 - r12 * u2) / r11, 0, 0, False, scale)
            s2 = _slice(u2, 0, 0, False, scale)
            metric = abs(t1 - r11 * s1 - r12 * s2) ** 2 + abs(t2 - r22 * s2) ** 2
            if metric < best:
                best = metric
                result[obs, 0], result[obs, 1], result[obs, 2] = s1, s2, constellation[third]
        tolerance = 1e-12 * (1 + best)
        for third in range(256):
            t1 = z[obs, 0] - c[obs, 0] * constellation[third]
            t2 = z[obs, 1] - c[obs, 1] * constellation[third]
            center = t2 / r22
            radius = np.sqrt(best + tolerance) / abs(r22) * scale / 2
            ci, cq = (center.real * scale + 15) / 2, (center.imag * scale + 15) / 2
            for ii in range(max(0, int(np.ceil(ci - radius))), min(15, int(np.floor(ci + radius))) + 1):
                for qq in range(max(0, int(np.ceil(cq - radius))), min(15, int(np.floor(cq + radius))) + 1):
                    s2 = ((2 * ii - 15) + 1j * (2 * qq - 15)) / scale
                    lower = abs(t2 - r22 * s2) ** 2
                    if lower > best + tolerance:
                        continue
                    s1 = _slice((t1 - r12 * s2) / r11, 0, 0, False, scale)
                    metric = lower + abs(t1 - r11 * s1 - r12 * s2) ** 2
                    if metric < best:
                        best = metric
                        result[obs, 0], result[obs, 1], result[obs, 2] = s1, s2, constellation[third]
    return result


@njit(inline='always')
def _slice_axis(v, bit, value, restricted, scale):
    index = min(15, max(0, int(np.rint((v * scale + 15) / 2))))
    if not restricted:
        return (2 * index - 15) / scale
    best, result = np.inf, 0.0
    for index in range(16):
        gray = index ^ (index >> 1)
        if ((gray >> (3 - bit)) & 1) == value:
            level = (2 * index - 15) / scale
            distance = (v - level) ** 2
            if distance < best:
                best, result = distance, level
    return result


@njit(inline='always')
def _slice(v, bit, value, restricted, scale):
    return (_slice_axis(v.real, bit % 4, value, restricted and bit < 4, scale)
            + 1j * _slice_axis(v.imag, bit % 4, value, restricted and bit >= 4, scale))


@njit(cache=True, parallel=True, nogil=True)
def constrained_llrs(r, z, c, constellation, labels, noise_var, scale):
    """QR 变换由调用方完成；双遍搜索使用同一可行上界及严格距离下界。"""
    n = len(z)
    output = np.empty((n, 3, 8))
    # 全局ML解的每个比特所属集合，其约束最小距离恰好是全局距离；
    # 仅需另搜反比特集合。该等价关系减少一半约束搜索，不近似LLR。
    hard = hard_ml(r, z, c, constellation, scale)
    for observation in prange(n):
        r11, r12, r22 = r[observation, 0, 0], r[observation, 0, 1], r[observation, 1, 1]
        global_metric = (abs(z[observation, 0] - r11 * hard[observation, 0]
                             - r12 * hard[observation, 1] - c[observation, 0] * hard[observation, 2]) ** 2
                         + abs(z[observation, 1] - r22 * hard[observation, 1]
                               - c[observation, 1] * hard[observation, 2]) ** 2)
        for stream in range(3):
            for bit in range(8):
                minima = np.empty(2)
                axis_value = hard[observation, stream].real if bit < 4 else hard[observation, stream].imag
                axis_index = int(np.rint((axis_value * scale + 15) / 2))
                gray = axis_index ^ (axis_index >> 1)
                hard_bit = (gray >> (3 - bit % 4)) & 1
                for value in range(2):
                    if value == hard_bit:
                        minima[value] = global_metric
                        continue
                    best = np.inf
                    # 条件 ZF 为每个约束提供一个合法可行解和全局距离上界。
                    for third in range(256):
                        if stream == 2 and labels[third, bit] != value:
                            continue
                        t1 = z[observation, 0] - c[observation, 0] * constellation[third]
                        t2 = z[observation, 1] - c[observation, 1] * constellation[third]
                        u2 = t2 / r22
                        u1 = (t1 - r12 * u2) / r11
                        s1 = _slice(u1, bit, value, stream == 0, scale)
                        s2 = _slice(u2, bit, value, stream == 1, scale)
                        cost = abs(t1 - r11 * s1 - r12 * s2) ** 2 + abs(t2 - r22 * s2) ** 2
                        best = min(best, cost)
                    tolerance = 1e-12 * (1 + best)
                    for third in range(256):
                        if stream == 2 and labels[third, bit] != value:
                            continue
                        t1 = z[observation, 0] - c[observation, 0] * constellation[third]
                        t2 = z[observation, 1] - c[observation, 1] * constellation[third]
                        u2 = t2 / r22
                        radius = np.sqrt(best + tolerance) / abs(r22)
                        ci, cq = (u2.real * scale + 15) / 2, (u2.imag * scale + 15) / 2
                        rad = radius * scale / 2
                        ilo, ihi = max(0, int(np.ceil(ci - rad))), min(15, int(np.floor(ci + rad)))
                        qlo, qhi = max(0, int(np.ceil(cq - rad))), min(15, int(np.floor(cq + rad)))
                        for ii in range(ilo, ihi + 1):
                            for qq in range(qlo, qhi + 1):
                                if stream == 1:
                                    index = ii if bit < 4 else qq
                                    gray = index ^ (index >> 1)
                                    if ((gray >> (3 - bit % 4)) & 1) != value:
                                        continue
                                s2 = ((2 * ii - 15) + 1j * (2 * qq - 15)) / scale
                                lower = abs(t2 - r22 * s2) ** 2
                                if lower > best + tolerance:
                                    continue
                                s1 = _slice((t1 - r12 * s2) / r11, bit, value, stream == 0, scale)
                                cost = lower + abs(t1 - r11 * s1 - r12 * s2) ** 2
                                best = min(best, cost)
                    minima[value] = best
                output[observation, stream, bit] = (minima[1] - minima[0]) / noise_var
    return output

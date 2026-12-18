"""Exact 256QAM 2x3 search ported from the supplied polarization experiment.

Third-stream enumeration and exact triangular sphere search; no candidate cap.
Optional Numba acceleration implements the same constrained distance minima.
"""
import numpy as np

SCALE = np.sqrt(170.)
LEVELS = (2*np.arange(16)-15)/SCALE
CONSTELLATION = (LEVELS[:,None]+1j*LEVELS[None,:]).ravel()
BITS = ((np.arange(16) ^ (np.arange(16)>>1))[:,None] >> np.arange(3,-1,-1)) & 1
LABELS = np.column_stack((np.repeat(BITS,16,axis=0), np.tile(BITS,(16,1))))
try:
    from receiver.PolarizedSearchFast import constrained_llrs
except ImportError:
    constrained_llrs = None

def slice_qam(values):
    """最近邻方形 256-QAM 硬判决。"""
    i = np.clip(np.rint((values.real * SCALE + 15) / 2), 0, 15)
    q = np.clip(np.rint((values.imag * SCALE + 15) / 2), 0, 15)
    return (2 * i - 15 + 1j * (2 * q - 15)) / SCALE


def _candidate_setup(channel, received):
    """单极化批处理：channel=(N,2,3)，received=(N,2)。"""
    q, r = np.linalg.qr(channel[:, :, :2])
    qh = q.conj().transpose(0, 2, 1)
    z = (qh @ received[..., None])[..., 0]
    c = (qh @ channel[:, :, 2:])[..., 0]
    residual = z[:, None, :] - c[:, None, :] * CONSTELLATION[None, :, None]
    # 条件 ZF：先解三角方程，随后两路分别做硬判决。
    u2 = residual[..., 1] / r[:, None, 1, 1]
    u1 = (residual[..., 0] - r[:, None, 0, 1] * u2) / r[:, None, 0, 0]
    s1, s2 = slice_qam(u1), slice_qam(u2)
    metric = (np.abs(residual[..., 0] - r[:, None, 0, 0] * s1
                     - r[:, None, 0, 1] * s2) ** 2
              + np.abs(residual[..., 1] - r[:, None, 1, 1] * s2) ** 2)
    index = metric.argmin(axis=1)
    row = np.arange(len(received))
    detected = np.column_stack((s1[row, index], s2[row, index], CONSTELLATION[index]))
    return r, residual, detected, metric[row, index]


def conditional_detect(channel, received):
    """枚举第三路，剩余两路条件 ZF 硬判决；QR 保持接收域距离不变。"""
    return _candidate_setup(channel, received)[2]


def ml_detect(channel, received, accelerated=True):
    """精确有限星座 ML，无候选截断；允许任意可逆的前两列信道。

    遍历 s3 后，第二层距离 |z2-r22*s2|² 是总距离的下界。
    仅枚举此下界不超过当前可行解距离的 s2；对每个 s2，s1 的最优解
    恰为 (z1-r12*s2)/r11 的最近 QAM 点。故覆盖所有可能改进的三元组。
    """
    if accelerated:
        try:
            from receiver.PolarizedSearchFast import hard_ml
        except ImportError:
            pass
        else:
            q, r = np.linalg.qr(channel[:, :, :2])
            qh = q.conj().transpose(0, 2, 1)
            z = (qh @ received[..., None])[..., 0]
            c = (qh @ channel[:, :, 2:])[..., 0]
            return hard_ml(r, z, c, CONSTELLATION, SCALE)
    r, residual, detected, best = _candidate_setup(channel, received)
    center = residual[..., 1] / r[:, None, 1, 1]
    # 容差只扩大搜索范围，不排除边界点。
    tolerance = 1e-12 * (1 + best)
    radius = np.sqrt(best + tolerance)[:, None] / np.abs(r[:, None, 1, 1])
    ci = (center.real * SCALE + 15) / 2
    cq = (center.imag * SCALE + 15) / 2
    rad = radius * SCALE / 2
    ilo = np.maximum(0, np.ceil(ci - rad)).astype(int)
    ihi = np.minimum(15, np.floor(ci + rad)).astype(int)
    qlo = np.maximum(0, np.ceil(cq - rad)).astype(int)
    qhi = np.minimum(15, np.floor(cq + rad)).astype(int)
    ni = int(np.maximum(0, ihi - ilo + 1).max())
    nq = int(np.maximum(0, qhi - qlo + 1).max())
    row = np.arange(len(received))
    for di in range(ni):
        ii = ilo + di
        for dq in range(nq):
            qq = qlo + dq
            s2 = (2 * ii - 15 + 1j * (2 * qq - 15)) / SCALE
            lower = np.abs(residual[..., 1] - r[:, None, 1, 1] * s2) ** 2
            valid = ((ii <= ihi) & (qq <= qhi)
                     & (lower <= (best + tolerance)[:, None]))
            if not valid.any():
                continue
            s1 = slice_qam((residual[..., 0] - r[:, None, 0, 1] * s2)
                           / r[:, None, 0, 0])
            metric = lower + np.abs(residual[..., 0] - r[:, None, 0, 0] * s1
                                     - r[:, None, 0, 1] * s2) ** 2
            metric = np.where(valid, metric, np.inf)
            index = metric.argmin(axis=1)
            cost = metric[row, index]
            improve = cost < best
            detected[improve] = np.column_stack((s1[row, index], s2[row, index],
                                                  CONSTELLATION[index]))[improve]
            best = np.minimum(best, cost)
    return detected


def _restricted_slice(values, bit, value):
    """在一个指定 Gray 比特的子星座内作精确最近邻判决。"""
    axis = bit % 4
    levels = LEVELS[BITS[:, axis] == value]
    target = values.real if bit < 4 else values.imag
    restricted = levels[np.abs(target[..., None] - levels).argmin(axis=-1)]
    sliced = slice_qam(values)
    return restricted + 1j * sliced.imag if bit < 4 else sliced.real + 1j * restricted


def _constrained_metric(r, residual, stream, bit, value):
    """一个比特约束下的精确最小距离；未作候选数量截断。"""
    third = CONSTELLATION
    if stream == 2:
        allowed = LABELS[:, bit] == value
        residual, third = residual[:, allowed], third[allowed]
    u2 = residual[..., 1] / r[:, None, 1, 1]
    u1 = (residual[..., 0] - r[:, None, 0, 1] * u2) / r[:, None, 0, 0]
    s1 = _restricted_slice(u1, bit, value) if stream == 0 else slice_qam(u1)
    s2 = _restricted_slice(u2, bit, value) if stream == 1 else slice_qam(u2)
    cost = (np.abs(residual[..., 0] - r[:, None, 0, 0] * s1 - r[:, None, 0, 1] * s2) ** 2
            + np.abs(residual[..., 1] - r[:, None, 1, 1] * s2) ** 2)
    best = cost.min(axis=1)
    tolerance = 1e-12 * (1 + best)
    radius = np.sqrt(best + tolerance)[:, None] / np.abs(r[:, None, 1, 1])
    ci, cq = (u2.real * SCALE + 15) / 2, (u2.imag * SCALE + 15) / 2
    rad = radius * SCALE / 2
    ilo = np.maximum(0, np.ceil(ci - rad)).astype(int)
    ihi = np.minimum(15, np.floor(ci + rad)).astype(int)
    qlo = np.maximum(0, np.ceil(cq - rad)).astype(int)
    qhi = np.minimum(15, np.floor(cq + rad)).astype(int)
    for di in range(int(np.maximum(0, ihi - ilo + 1).max())):
        ii = ilo + di
        for dq in range(int(np.maximum(0, qhi - qlo + 1).max())):
            qq = qlo + dq
            s2 = (2 * ii - 15 + 1j * (2 * qq - 15)) / SCALE
            lower = np.abs(residual[..., 1] - r[:, None, 1, 1] * s2) ** 2
            valid = ((ii <= ihi) & (qq <= qhi) & (lower <= (best + tolerance)[:, None]))
            if stream == 1:
                axis_index = ii if bit < 4 else qq
                valid &= BITS[np.clip(axis_index, 0, 15), bit % 4] == value
            if not valid.any():
                continue
            center1 = (residual[..., 0] - r[:, None, 0, 1] * s2) / r[:, None, 0, 0]
            s1 = _restricted_slice(center1, bit, value) if stream == 0 else slice_qam(center1)
            metric = lower + np.abs(residual[..., 0] - r[:, None, 0, 0] * s1
                                     - r[:, None, 0, 1] * s2) ** 2
            best = np.minimum(best, np.where(valid, metric, np.inf).min(axis=1))
    return best


def soft_ml_detect(channel, received, noise_var, accelerated=True):
    """精确比特约束 max-log LLR：log P(0)/P(1)，输出 (N,3,8)。"""
    if noise_var <= 0 or not np.isfinite(noise_var):
        raise ValueError('noise_var 必须为有限正数')
    q, r = np.linalg.qr(channel[:, :, :2])
    qh = q.conj().transpose(0, 2, 1)
    z = (qh @ received[..., None])[..., 0]
    c = (qh @ channel[:, :, 2:])[..., 0]
    if accelerated and constrained_llrs is not None:
        return constrained_llrs(r, z, c, CONSTELLATION, LABELS, noise_var, SCALE)
    residual = z[:, None] - c[:, None] * CONSTELLATION[None, :, None]
    llr = np.empty((len(received), 3, 8))
    for stream in range(3):
        for bit in range(8):
            d0 = _constrained_metric(r, residual, stream, bit, 0)
            d1 = _constrained_metric(r, residual, stream, bit, 1)
            llr[:, stream, bit] = (d1 - d0) / noise_var
    return llr

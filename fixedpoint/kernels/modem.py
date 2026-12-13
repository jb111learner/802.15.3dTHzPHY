"""Integer constellation lookup, quarter-turn rotation and max-log demapping.

Floating point is used only to generate configuration-dependent ROM constants.
Signal arithmetic uses code values with explicit target formats.
"""
import numpy as np

from .. import arithmetic as ar
from ..array import FixedPointArray


def constellation(params):
    k = int(params.get("NCBPS"))
    labels = ((np.arange(1 << k)[:, None] >> np.arange(k - 1, -1, -1)) & 1)
    c = 2 * labels - 1
    mcs = int(params.get("MCS"))
    if mcs == 0:
        if k != 1:
            raise ValueError("DBPSK requires NCBPS=1")
        table = c[:, 0].astype(complex)
    elif mcs == 2:
        rings = params.get("APSK_RINGS")
        offsets = params.get("APSK_PHASE_OFFSETS")
        if rings is None or offsets is None:
            defaults = {16: [(4, 1.), (12, 2.85)],
                        32: [(4, 1.), (12, 2.84), (16, 5.27)],
                        64: [(4, 1.), (12, 2.73), (20, 4.52), (28, 6.31)]}
            rings = defaults.get(1 << k)
            if rings is None:
                raise ValueError("custom APSK requires rings and phase offsets")
            offsets = [0.] * len(rings)
        if len(rings) != len(offsets) or sum(int(n) for n, _ in rings) != 1 << k:
            raise ValueError("invalid APSK ROM configuration")
        raw = np.concatenate([r * np.exp(1j * (p + 2 * np.pi * np.arange(n) / n))
                              for (n, r), p in zip(rings, offsets)])
        raw /= np.sqrt(np.mean(abs(raw) ** 2))
        indexes = np.arange(1 << k)
        table = raw[indexes ^ (indexes >> 1)]
    elif k == 1:
        table = c[:, 0].astype(complex)
    elif k == 2:
        table = (c[:, 0] + 1j * c[:, 1]) / np.sqrt(2)
        if params.get("qpsk_pi4_compensation", True):
            table *= np.exp(-1j * np.pi / 4)
    elif k == 3:
        a, b, d = labels.T
        table = np.exp(1j * np.pi * (a - 3*b - d - 2*a*b + 2*b*d + 2*a*d + 4*a*b*d + 4) / 4)
    elif k in (4, 6):
        def pam(bits):
            if bits.shape[1] == 2:
                a, b = bits.T
                return 2*a - a*b
            a, b, d = bits.T
            return 4*a - 2*a*b + a*b*d
        table = (pam(c[:, :k//2]) + 1j * pam(c[:, k//2:])) / np.sqrt({4: 10, 6: 42}[k])
    elif k == 8:
        def pam(bits):
            g = bits @ (1 << np.arange(3, -1, -1))
            b = g.copy()
            for shift in (1, 2, 4):
                b ^= b >> shift
            return 2*b - 15
        table = (pam(labels[:, :4]) + 1j * pam(labels[:, 4:])) / np.sqrt(170)
    else:
        raise ValueError("unsupported fixed constellation")
    return table, labels


def quarter_turn(value, inverse=False, event=None):
    turns = np.arange(value.real.size) % 4
    if inverse:
        turns = (-turns) % 4
    i = value.real
    q = np.zeros_like(i) if value.imag is None else value.imag
    real = np.select([turns == 0, turns == 1, turns == 2], [i, -q, -i], default=q)
    imag = np.select([turns == 0, turns == 1, turns == 2], [q, i, -q], default=-i)
    return ar.from_scaled(real, imag, value.format.fractional_length, value.format, event)


def modulate(bits, params, ctx, module="tx.modulator"):
    cfg = ctx.module_config(module)
    event = lambda node: ctx._event(module + "." + node)
    table, _ = constellation(params)
    rom = ar.quantize(table, cfg.format("output"), event("rom"))
    k = int(params.get("NCBPS"))
    labels = np.asarray(bits, dtype=np.int64).reshape(-1, k)
    indexes = labels @ (1 << np.arange(k - 1, -1, -1))
    if int(params.get("MCS")) == 0:
        # Differential state consists only of {-1,+1}; no numeric multiplication.
        signs = np.where(np.bitwise_xor.accumulate(1 - labels[:, 0]), -1, 1)
        result = FixedPointArray(rom.real[(signs > 0).astype(int)], rom.format)
    else:
        result = FixedPointArray(rom.real[indexes], rom.format, rom.imag[indexes])
        if params.get("pi2_rotation", True):
            result = quarter_turn(result, event=event("rotation"))
    return ctx._result(result, module, module + ".output", "operation")


def demodulate(samples, sigma, params, ctx, noise_variance=None, module="rx.demodulator"):
    cfg = ctx.module_config(module)
    fmt = cfg.format
    event = lambda node: ctx._event(module + "." + node)
    y = ar.quantize(np.asarray(samples, dtype=complex), fmt("input"), event("input"))
    if noise_variance is None:
        if sigma is None or not np.isfinite(sigma) or sigma < 0:
            raise ValueError("sigma must be finite and nonnegative")
        s = ar.quantize(sigma, fmt("noise"), event("sigma"))
        variance = ar.mul(s, s, fmt("noise"), event("variance"))
    else:
        if not np.isfinite(noise_variance) or noise_variance < 0:
            raise ValueError("noise variance must be finite and nonnegative")
        variance = ar.shift(ar.quantize(noise_variance, fmt("noise"), event("noise")),
                            -1, fmt("noise"), event("variance"))
    # An explicit one-LSB floor represents the smallest resolvable noise power.
    floored = int(np.count_nonzero(variance.real <= 0))
    variance = FixedPointArray(np.maximum(variance.real, 1), variance.format)
    if int(params.get("MCS")) == 0:
        n0 = ar.shift(variance, -5, fmt("denominator"), event("dbpsk_n0"))
        half = ar.shift(n0, -1, n0.format, event("dbpsk_half"))
        denominator = ar.add(n0, ar.mul(half, half, n0.format, event("dbpsk_square")),
                             n0.format, event("dbpsk_denominator"))
        denominator = FixedPointArray(np.maximum(denominator.real, 1), denominator.format)
        previous = FixedPointArray(y.real[:-1], y.format, y.imag[:-1])
        current_conj = ar.from_scaled(y.real[1:], -y.imag[1:], y.format.fractional_length,
                                     fmt("difference"), event("conjugate"))
        correlation = ar.mul(current_conj, previous, fmt("product"), event("correlation"))
        real = FixedPointArray(correlation.real, correlation.format)
        tail = ar.div(ar.shift(real, 1, real.format, event("double")), denominator,
                      fmt("output"), event("llr"))
        first = ar.requantize(FixedPointArray(y.real[:1], y.format), fmt("output"), event("first"))
        llr = ar.negate(FixedPointArray(np.concatenate([first.real, tail.real]), first.format),
                        event=event("sign"))
    else:
        if params.get("pi2_rotation", True):
            y = quarter_turn(y, inverse=True, event=event("rotation"))
        table, labels = constellation(params)
        rom = ar.quantize(table, fmt("coefficient"), event("rom"))
        pieces = []
        # Bound temporary storage for 256QAM and large simulation frames.
        for start in range(0, y.real.size, 512):
            block = FixedPointArray(y.real[start:start+512, None], y.format,
                                    y.imag[start:start+512, None])
            delta = ar.add(block, ar.negate(rom, event=event("rom_sign")),
                           fmt("difference"), event("difference"))
            di, dq = FixedPointArray(delta.real, delta.format), FixedPointArray(delta.imag, delta.format)
            distances = ar.add(ar.mul(di, di, fmt("product"), event("distance_i")),
                               ar.mul(dq, dq, fmt("product"), event("distance_q")),
                               fmt("accumulator"), event("distance"))
            columns = []
            for bit in range(labels.shape[1]):
                d1 = FixedPointArray(np.min(distances.real[:, labels[:, bit] == 1], axis=1), distances.format)
                d0 = FixedPointArray(np.min(distances.real[:, labels[:, bit] == 0], axis=1), distances.format)
                difference = ar.add(d1, ar.negate(d0, event=event("distance_sign")),
                                    fmt("accumulator"), event("llr_difference"))
                columns.append(ar.div(difference, variance, fmt("output"), event("llr")).real)
            pieces.append(np.stack(columns, axis=1).reshape(-1))
        llr = FixedPointArray(np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int64), fmt("output"))
    if np.isclose(params.get("Rate"), 13/16):
        llr = ar.shift(llr, -1, llr.format, event("rate_scale"))
    ctx.record_coverage(module, "operation", "integer ROM/quarter-turn/distance/minimum/division; one-LSB noise floor")
    ctx.coverage[module]["noise_floor_count"] = ctx.coverage[module].get("noise_floor_count", 0) + floored
    return ctx._result(llr, module, module + ".output", "operation")

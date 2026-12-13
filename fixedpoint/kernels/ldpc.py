"""Flooding Min-Sum LDPC with bounded integer messages and per-add saturation."""
import numpy as np

from .. import arithmetic as ar
from ..array import FixedPointArray


def decode_block(coder, llrs, ctx, module="ldpc.decoder"):
    cfg = ctx.module_config(module)
    fmt = cfg.format
    if any(not fmt(role).signed for role in ("input", "message", "posterior", "accumulator")):
        raise ValueError("LDPC LLR, messages and accumulator formats must be signed")
    event = lambda node: ctx._event(module + "." + node)
    llr = ar.quantize(llrs, fmt("input"), event("input"))
    if llr.imag is not None or llr.real.size != coder.n:
        raise ValueError("fixed LDPC requires one real codeword of LLRs")
    ctx.observe(module + ".input", llr)
    clip = (ar.quantize(coder.llr_clip, fmt("posterior"), event("clip_constant"))
            if coder.llr_clip > 0 else None)
    alpha = ar.quantize(coder.min_sum_alpha if coder.decode_algorithm == "normalized_min_sum" else 1,
                        fmt("coefficient"), event("alpha"))
    if np.any(alpha.real < 0):
        raise ValueError("LDPC normalization coefficient must be nonnegative")

    def limit(value, role):
        if clip is not None:
            # A clipping constant outside a narrow message range must not itself
            # overflow, or shrink the representable negative endpoint (-128).
            shift = value.format.fractional_length - clip.format.fractional_length
            threshold = (int(clip.real) << shift if shift >= 0 else
                         int(ar.round_ratio(clip.real, 1 << -shift, value.format.rounding)))
            threshold = min(threshold, 1 << 62)
            value = FixedPointArray(np.clip(value.real, -threshold, threshold), value.format)
        return ar.requantize(value, fmt(role), event(role))

    llr = limit(llr, "input")
    posterior = ar.requantize(llr, fmt("posterior"), event("posterior"))
    v2c = limit(FixedPointArray(llr.real[coder.edge_var], llr.format), "message")
    edge_count = coder.edge_var.size
    max_check = max((len(edges) for edges in coder.check_edges), default=0)
    max_var = max((len(edges) for edges in coder.var_edges), default=0)
    checks = np.full((coder.r, max_check), edge_count, dtype=np.int64)
    variables = np.full((coder.n, max_var), edge_count, dtype=np.int64)
    for row, edges in enumerate(coder.check_edges):
        checks[row, :len(edges)] = edges
    for row, edges in enumerate(coder.var_edges):
        variables[row, :len(edges)] = edges
    degrees = np.array([len(edges) for edges in coder.check_edges])
    hard = (posterior.real < 0).astype(np.uint8)
    used = 0
    success = bool(np.all(coder.syndrome(hard) == 0))
    while not success and used < coder.max_iter:
        used += 1
        magnitude = ar.abs_real(v2c, event("absolute"))
        padded_abs = np.concatenate([magnitude.real, [v2c.format.max_code]])
        padded_signs = np.concatenate([np.where(v2c.real < 0, -1, 1), [1]])
        if max_check:
            mags = padded_abs[checks]
            first_index = np.argmin(mags, axis=1)
            first = mags[np.arange(coder.r), first_index]
            remaining = mags.copy()
            remaining[np.arange(coder.r), first_index] = v2c.format.max_code
            second = np.min(remaining, axis=1)
            second = np.where(degrees == 1, first, second)
            outgoing = np.broadcast_to(first[:, None], checks.shape).copy()
            outgoing[np.arange(coder.r), first_index] = second
            signs = padded_signs[checks]
            outgoing *= np.prod(signs, axis=1)[:, None] * signs
            codes = np.empty(edge_count, dtype=np.int64)
            valid = checks != edge_count
            codes[checks[valid]] = outgoing[valid]
        else:
            codes = np.empty(0, dtype=np.int64)
        c2v = limit(ar.mul(FixedPointArray(codes, v2c.format), alpha,
                           fmt("message"), event("check_normalization")), "message")
        padded = np.concatenate([c2v.real, [0]])
        accumulator = ar.requantize(llr, fmt("accumulator"), event("accumulator_input"))
        for column in range(max_var):
            term = FixedPointArray(padded[variables[:, column]], c2v.format)
            accumulator = ar.add(accumulator, term, fmt("accumulator"), event("variable_add"))
        # Extrinsic messages use the pre-clipped sum, then apply their own limit.
        edge_sum = FixedPointArray(accumulator.real[coder.edge_var], accumulator.format)
        extrinsic = ar.add(edge_sum, ar.negate(c2v, fmt("accumulator"), event("subtract_sign")),
                           fmt("accumulator"), event("extrinsic"))
        v2c = limit(extrinsic, "message")
        posterior = limit(accumulator, "posterior")
        hard = (posterior.real < 0).astype(np.uint8)
        success = bool(np.all(coder.syndrome(hard) == 0))
    ctx.observe(module + ".posterior", posterior)
    ctx.record_coverage(module, "operation", "integer flooding Min-Sum; zero has positive sign; per-add overflow handling; GF(2) early stop")
    return hard, posterior.dequantize(), used, success

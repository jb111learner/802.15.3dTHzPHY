"""Detection for the four research presets; LLR signs use log P(0)/P(1)."""
from contextlib import contextmanager
from time import perf_counter
import numpy as np

from receiver.FixedReceiverSupport import FixedReceiverMixin
from receiver.PolarizedSearch import SCALE, BITS, ml_detect, soft_ml_detect, conditional_detect


@contextmanager
def bounded_numba_threads(enabled):
    if not enabled:
        yield
        return
    try:
        import numba
    except ImportError:
        yield
        return
    previous = numba.get_num_threads()
    numba.set_num_threads(min(6, previous))
    try:
        yield
    finally:
        numba.set_num_threads(previous)


def hard_llrs(symbols):
    """Finite hard-decision LLRs for the explicitly uncoded MMSE/ML presets."""
    i = np.clip(np.rint((symbols.real*SCALE+15)/2), 0, 15).astype(int)
    q = np.clip(np.rint((symbols.imag*SCALE+15)/2), 0, 15).astype(int)
    bits = np.concatenate((BITS[i], BITS[q]), axis=-1)
    return 1.-2.*bits


class PolarizedDetector(FixedReceiverMixin):
    def __init__(self, params):
        self._init_fixed(params, "mimo.rx.polarized_detector")
        self.params = params

    def detect(self, received, channel, precoder, noise_var):
        """received=(frame,tone,port,symbol), outputs the same logical ordering."""
        ctx, mid = self.fixed_context, self.fixed_module_id
        integer = self.enable_fixed and ctx.arithmetic_level(mid) == "operation"
        if integer and self.params.get("mimo_detector") != "soft_ml":
            raise NotImplementedError("integer overloaded detection currently supports soft_ml")
        if not integer:
            self._boundary_only("floating search in boundary mode")
        received = self._fq(received, role="input")
        effective = (np.stack([ctx.matmul(h,precoder,mid,role="matrix",a_role="matrix",b_role="coefficient") for h in channel])
                     if integer else np.einsum("kij,jl->kil", channel, precoder))
        from utils.PolarizedMIMO import is_singlepol, singlepol_channel_and_precoder
        singlepol = is_singlepol(self.params)
        if singlepol:
            combiner = singlepol_channel_and_precoder(self.params)[3]
            if integer:
                frames,tones,ports,symbols = received.shape
                received = np.stack([ctx.matmul(combiner,frame.transpose(1,0,2).reshape(ports,-1),mid,
                                                role="output",a_role="coefficient",b_role="input").reshape(ports,tones,symbols).transpose(1,0,2)
                                     for frame in received])
                effective = np.stack([ctx.matmul(combiner,h,mid,role="matrix",a_role="coefficient",b_role="matrix") for h in effective])
            else:
                received = np.einsum("ij,fkjt->fkit", combiner, received)
                effective = np.einsum("ij,kjl->kil", combiner, effective)
        effective = self._fq(effective, role="matrix", node=self.fixed_module_id+".effective_channel")
        frames, tones, _, symbols = received.shape
        streams = precoder.shape[1]
        estimates = np.empty((frames, tones, streams, symbols), complex)
        llrs = np.empty((frames, tones, symbols, streams, 8))
        method = self.params.get("mimo_detector")
        variance = max(float(noise_var), 1e-12)
        accelerated = bool(self.params.get("mimo_use_numba", True))
        batch = int(self.params.get("mimo_observation_batch", 128))
        started = perf_counter()
        if method == "mmse":
            ah = effective.conj().transpose(0, 2, 1)
            weights = np.linalg.solve(ah@effective + variance*np.eye(streams), ah)
            gains = np.diagonal(weights@effective, axis1=1, axis2=2)
            if np.any(np.abs(gains) < 1e-14):
                raise np.linalg.LinAlgError("MMSE gain correction is singular")
            estimates[:] = np.einsum("kij,fkjt->fkit", weights, received)/gains[None, :, :, None]
            llrs[:] = hard_llrs(estimates.transpose(0, 1, 3, 2))
        else:
            if streams != 6:
                raise ValueError("精确联合检测要求六路逻辑流")
            half = 3
            with bounded_numba_threads(accelerated or integer):
                for pol in range(2):
                    ports = [2*pol, 2*pol+1] if singlepol else [pol, pol+2]
                    ids = np.arange(pol*half, (pol+1)*half)
                    local = effective[:, ports][:, :, ids]
                    if not integer and np.any(np.linalg.matrix_rank(local[:, :, :2]) < 2):
                        raise np.linalg.LinAlgError("polarized search requires full-rank first two columns")
                    observations = received[:, :, ports, :].transpose(0, 1, 3, 2).reshape(-1, 2)
                    logical = np.empty((len(observations), half), complex)
                    soft = np.empty((len(observations), half, 8))
                    qr_cache = {}
                    for start in range(0, len(observations), batch):
                        stop = min(start+batch, len(observations))
                        tone_index = (np.arange(start, stop)//symbols) % tones
                        h, y = local[tone_index], observations[start:stop]
                        if method == "soft_ml":
                            if integer:
                                from receiver.IntegerOverloadedDetector import integer_soft_ml
                                soft[start:stop] = integer_soft_ml(ctx,h,y,variance,mid,qr_cache)
                            else:
                                soft[start:stop] = soft_ml_detect(h, y, variance, accelerated)
                            # Hard constellation estimates are diagnostics only; decoder consumes joint LLRs.
                            bits = soft[start:stop] < 0
                            gi = bits[..., :4] @ np.array([8, 4, 2, 1])
                            gq = bits[..., 4:] @ np.array([8, 4, 2, 1])
                            bi, bq = gi.copy(), gq.copy()
                            for shift in (1, 2, 4):
                                bi ^= bi >> shift
                                bq ^= bq >> shift
                            logical[start:stop] = (2*bi-15+1j*(2*bq-15))/SCALE
                        elif method == "ml":
                            logical[start:stop] = ml_detect(h, y, accelerated)
                            soft[start:stop] = hard_llrs(logical[start:stop])
                        elif method == "conditional":
                            logical[start:stop] = conditional_detect(h, y)
                            soft[start:stop] = hard_llrs(logical[start:stop])
                        else:
                            raise ValueError("未知双极化联合检测算法")
                    estimates[:, :, ids, :] = logical.reshape(frames, tones, symbols, half).transpose(0, 1, 3, 2)
                    llrs[:, :, :, ids, :] = soft.reshape(frames, tones, symbols, half, 8)
        self.fixed_context.record_coverage(self.fixed_module_id, "operation" if integer else "boundary" if self.enable_fixed else "float",
                                           "bit-constrained max-log; unitary LOS spatial modes" if singlepol else
                                           "unbiased MMSE / exact QR ML / bit-constrained max-log; independent ideal H/V")
        return estimates, llrs, {"detection_seconds": perf_counter()-started,
            "mean_condition_number": float(np.mean(np.linalg.cond(channel))),
            "detector": method, "llr_kind": "joint_max_log" if method == "soft_ml" else "hard_decision",
            "search_candidate_cap": None, "num_physical_ports": 4, "num_logical_streams": streams,
            "spatial_positions": 4 if singlepol else 2, "polarizations": 1 if singlepol else 2}

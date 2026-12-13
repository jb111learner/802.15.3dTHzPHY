"""Integer modem/decoder correctness, quantization limits and no-fallback tests."""
import numpy as np
import pytest

from fixedpoint.context import FixedPointContext
from params.PHYParams import PHYParams
from receiver.DeModulator import THzDemodulator
from transmitter.Modulator import THzModulator
from utils.Coder import LDPCCoder


def params(k=4, mcs=1, **values):
    p = PHYParams()
    if mcs == 2:
        values.setdefault("APSK_RINGS", None)
        values.setdefault("APSK_PHASE_OFFSETS", None)
    p.update(NCBPS=k, MCS=mcs, **values)
    return p


def data(values, k=1):
    return dict(signal_stream=values, sample_rate_Hz=len(values), duration_seconds=1.,
                signal_length=len(values), padding_bit_num=0, frame_bit_num=len(values), frame_num=1)


def config(**modules):
    return {"enable_fixed": True, "modules": {name: dict(arithmetic_level="operation", **opts)
                                               for name, opts in modules.items()}}


@pytest.mark.parametrize("k,mcs", [(1, 0), (1, 1), (2, 1), (3, 1), (4, 1), (6, 1), (8, 1), (4, 2), (5, 2), (6, 2)])
@pytest.mark.parametrize("rotate", [True, False])
def test_integer_modulation_matches_existing_mapping(k, mcs, rotate):
    rng = np.random.default_rng(6201)
    bits = rng.integers(0, 2, k*256, dtype=np.uint8)
    p = params(k, mcs, pi2_rotation=rotate)
    reference = THzModulator(p).modulate(data(bits))["signal_stream"]
    p.update(fixed_point=config(**{"tx.modulator": {}}))
    actual = THzModulator(p).modulate(data(bits))["signal_stream"]
    np.testing.assert_allclose(actual, reference, atol=4e-4)


@pytest.mark.parametrize("k,mcs", [(1, 0), (1, 1), (2, 1), (3, 1), (4, 1), (6, 1), (8, 1), (4, 2), (5, 2), (6, 2)])
def test_integer_soft_demapping_matches_float_llr(k, mcs):
    rng = np.random.default_rng(103)
    p = params(k, mcs)
    bits = rng.integers(0, 2, k*72, dtype=np.uint8)
    symbols = THzModulator(p).modulate(data(bits))["signal_stream"]
    symbols += .1*(rng.normal(size=len(symbols))+1j*rng.normal(size=len(symbols)))
    reference = THzDemodulator(p).demodulate(data(symbols), .5)["signal_stream"]
    p.update(fixed_point=config(**{"rx.demodulator": {}}))
    actual = THzDemodulator(p).demodulate(data(symbols), .5)["signal_stream"]
    np.testing.assert_allclose(actual, reference, atol=.025, rtol=.005)


def test_noise_floor_and_invalid_noise_are_explicit():
    p = params(fixed_point=config(**{"rx.demodulator": {}}))
    rx = THzDemodulator(p)
    llr = rx.demodulate(data(np.ones(4, complex)), None, noise_variance=0)["signal_stream"]
    assert np.all(np.isfinite(llr))
    assert rx.fixed_context.coverage["rx.demodulator"]["noise_floor_count"] == 1
    with pytest.raises(ValueError, match="noise variance"):
        rx.demodulate(data(np.ones(4, complex)), None, noise_variance=-1)
    rx.demodulate(data(np.ones(4)), None, noise_variance=.1)


def test_integer_modem_honors_no_rotation_and_square_qpsk():
    p = params(2, 1, pi2_rotation=False, qpsk_pi4_compensation=False,
               fixed_point=config(**{"tx.modulator": {}, "rx.demodulator": {}}))
    bits = np.tile([0, 0, 0, 1, 1, 0, 1, 1], 4)
    symbols = THzModulator(p).modulate(data(bits))["signal_stream"]
    llr = THzDemodulator(p).demodulate(data(symbols), .2)["signal_stream"]
    np.testing.assert_array_equal(llr < 0, bits)


@pytest.mark.parametrize("algorithm", ["min_sum", "normalized_min_sum"])
def test_integer_ldpc_corrects_errors_without_float_fallback(algorithm, monkeypatch):
    p = params(code_type="LDPC", ldpc_matrix_type="engineering", ldpc_n=96, ldpc_k=48,
               ldpc_col_weight=3, ldpc_max_iter=30, ldpc_decode_algorithm=algorithm)
    coder = LDPCCoder(p)
    bits = np.random.default_rng(31).integers(0, 2, 48, dtype=np.uint8)
    code = coder.encode(bits)
    llr = np.where(code == 0, 8., -8.)
    llr[3] *= -.25
    expected, _ = coder.decode(llr, input_is_soft=True)
    ctx = FixedPointContext(config(**{"ldpc.decoder": {}}))
    def no_float(*args, **kwargs):
        raise AssertionError("floating LDPC iteration invoked")
    monkeypatch.setattr(coder, "_decode_block", no_float)
    actual, debug = coder.decode(llr, input_is_soft=True, fixed_context=ctx)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual, bits)
    assert debug["iterations"][0] > 0
    assert debug["ldpc_internal_arithmetic"] == "operation"
    assert ctx.coverage["ldpc.decoder"]["levels"] == ["operation"]


def test_ldpc_narrow_accumulator_records_overflow():
    coder = LDPCCoder(params(code_type="LDPC", ldpc_matrix_type="engineering", ldpc_n=12, ldpc_k=6, ldpc_col_weight=2,
                             ldpc_max_iter=3))
    ctx = FixedPointContext(config(**{"ldpc.decoder": {
        "accumulator_format": {"word_length": 4, "fractional_length": 0}}}))
    # A corrupted hard decision forces actual iterations; large positive sums saturate.
    coder.decode(np.array([-2.] + [7.]*11), input_is_soft=True, fixed_context=ctx)
    assert sum(d["overflow_count"] for d in ctx.report()["diagnostics"].values()) > 0


def test_ldpc_integer_overflow_errors_and_unsigned_formats_are_rejected():
    coder = LDPCCoder(params(code_type="LDPC", ldpc_matrix_type="engineering", ldpc_n=12, ldpc_k=6,
                             ldpc_col_weight=2, ldpc_max_iter=3))
    cfg = config(**{"ldpc.decoder": {
        "accumulator_format": {"word_length": 4, "fractional_length": 0, "saturation": False}}})
    with pytest.raises(OverflowError):
        coder.decode(np.array([-2.] + [7.]*11), input_is_soft=True, fixed_context=FixedPointContext(cfg))
    cfg["modules"]["ldpc.decoder"]["formats"] = {"message": {"signed": False}}
    with pytest.raises(ValueError, match="signed"):
        coder.decode(np.ones(12), input_is_soft=True, fixed_context=FixedPointContext(cfg))


def test_boundary_ldpc_keeps_floating_iteration(monkeypatch):
    coder = LDPCCoder(params(code_type="LDPC", ldpc_matrix_type="engineering", ldpc_n=12, ldpc_k=6))
    calls = []
    original = coder._decode_block
    def observed(llr):
        calls.append(True)
        return original(llr)
    monkeypatch.setattr(coder, "_decode_block", observed)
    _, debug = coder.decode(np.ones(12), input_is_soft=True,
                            fixed_context=FixedPointContext({"enable_fixed": True}))
    assert calls and debug["ldpc_internal_arithmetic"] == "float"


def test_narrow_ldpc_input_does_not_overflow_on_clip_constant():
    coder = LDPCCoder(params(code_type="LDPC", ldpc_matrix_type="engineering", ldpc_n=12, ldpc_k=6))
    ctx = FixedPointContext(config(**{"ldpc.decoder": {
        "input_format": {"word_length": 4, "fractional_length": 0, "saturation": False}}}))
    _, debug = coder.decode(np.ones(12), input_is_soft=True, fixed_context=ctx)
    assert debug["decode_success"]


@pytest.mark.parametrize("rate", ["14/15", "11/15"])
def test_standard_ldpc_integer_iteration(rate):
    coder = LDPCCoder(params(code_type="LDPC", ldpc_matrix_type="ieee802153d_1440",
                             ldpc_standard_rate=rate, ldpc_max_iter=10))
    bits = np.random.default_rng(41).integers(0, 2, coder.k, dtype=np.uint8)
    code = coder.encode(bits)
    llr = np.where(code == 0, 8., -8.)
    llr[7] *= -.125
    decoded, debug = coder.decode(llr, input_is_soft=True,
                                  fixed_context=FixedPointContext(config(**{"ldpc.decoder": {}})))
    np.testing.assert_array_equal(decoded, bits)
    assert debug["iterations"][0] > 0

"""整数 IQ 算法与原浮点参考的独立信号恢复验证。"""
from types import SimpleNamespace

import numpy as np
import pytest

from receiver.IQCompensatorOFDM import (
    OFDMWidelyLinearIQCompensator, BlindRXIQWhiteningCompensator, ConfiguredRXIQCompensator,
)
from receiver.RxOFDMProcesser import RxOFDMProcesser
from simulation.fixedpoint_config_bridge import map_numeric_ui_parameters


def fixed_params(**overrides):
    config = map_numeric_ui_parameters({"仿真数值模式": "定点", "链路模式": "SISO-OFDM", "IQ补偿": "是"})
    return dict(config, iq_ofdm_response_taps=0, iq_ofdm_estimation_ridge=0.0,
                iq_ofdm_equalizer_ridge=0.0, **overrides)


def no_float(*args, **kwargs):
    raise AssertionError("integer IQ unexpectedly called a floating-point signal solver")


@pytest.mark.parametrize("n,taps", [(16, 0), (16, 3), (15, 3)])
@pytest.mark.parametrize("mode", ["per_frame", "first_frame"])
def test_integer_widely_linear_recovers_frequency_selective_mirror_pairs(n, taps, mode, monkeypatch):
    rng = np.random.default_rng(503)
    pilots = [0, 3, 6]
    sequence = rng.choice([-1., 1.], n)
    references = np.array([1, 1j, 1])[:, None] * sequence
    params = fixed_params(iq_compensation_mode=mode)
    params["iq_ofdm_response_taps"] = taps
    comp = OFDMWidelyLinearIQCompensator(params, pilots, references, n)
    sent = (rng.choice([-1., 1.], (n, 16)) + 1j * rng.choice([-1., 1.], (n, 16))) / 2
    for frame in range(2):
        sent[:, np.array(pilots) + frame * 8] = references.T
    direct = np.fft.fft([.9 + .1j, .1 - .04j], n)
    image = np.fft.fft([.12 - .04j, .02 + .01j], n)
    received = direct[:, None] * sent + image[:, None] * np.conj(sent[comp.mirror_indexes])
    monkeypatch.setattr(np.linalg, "solve", no_float)
    monkeypatch.setattr(np.linalg, "pinv", no_float)
    monkeypatch.setattr(np.fft, "fft", no_float)
    monkeypatch.setattr(np.fft, "ifft", no_float)
    output, direct_est, image_est, diagnostics = comp.compensate(received, 2)
    np.testing.assert_allclose(output, sent, atol=.004)
    np.testing.assert_allclose(direct_est[0], direct, atol=.003)
    np.testing.assert_allclose(image_est[0], image, atol=.003)
    assert diagnostics["frames"][0]["fallback_pair_count"] == 0
    assert "operation" in comp.fixed_context.coverage["ofdm.rx.iq"]["levels"]


def test_integer_iq_singular_matrix_does_not_fall_back(monkeypatch):
    refs = np.array([np.ones(8), 1j * np.ones(8)])
    comp = OFDMWidelyLinearIQCompensator(fixed_params(), [0, 1], refs, 8)
    monkeypatch.setattr(np.linalg, "solve", no_float)
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        comp._equalize_frame(np.ones((8, 3), complex), np.ones(8), np.ones(8))


def test_quantization_mode_keeps_float_iq_algorithm():
    refs = np.array([np.ones(8), 1j * np.ones(8)])
    config = map_numeric_ui_parameters({"仿真数值模式": "量化仿真",
              "_fixed_point": fixed_params()["fixed_point"]})
    comp = OFDMWidelyLinearIQCompensator(dict(config, iq_ofdm_response_taps=0), [0, 1], refs, 8)
    grid = np.full((8, 4), .5 + .5j)
    grid[:, :2] = refs.T
    quantized_input = comp._fq(grid, role="input")
    expected = comp._fq(comp._compensate_float(quantized_input, 1)[0])
    actual = comp.compensate(grid, 1)[0]
    np.testing.assert_array_equal(actual, expected)
    assert "operation" not in comp.fixed_context.coverage["ofdm.rx.iq"]["levels"]


def test_integer_phase_regression_unwraps_and_handles_large_symbol_indexes(monkeypatch):
    params = fixed_params(enable_iq_compensation=True, subwave_num=8,
                          subframe_ofdm_num=48, pilot_block_indexes=[0, 16, 32],
                          gi_length=2, oversampling=1, enable_channel_equalization=True)
    refs = np.array([np.ones(8), 1j * np.ones(8), np.ones(8)])
    tx = SimpleNamespace(params=params, preamble=np.zeros(8),
                         ofdm_processer=SimpleNamespace(pilot_seq=refs[0], pilot_sequences=refs))
    rx = RxOFDMProcesser(tx)
    rx.frame_num = 2
    sent = np.full((8, 96), .5 + .5j)
    for frame in range(2):
        sent[:, np.array([0, 16, 32]) + frame * 48] = refs.T
    phase = 2.9 + .01 * np.tile(np.arange(48), 2)
    grid = sent * np.exp(1j * phase)
    monkeypatch.setattr(np, "polyfit", no_float)
    monkeypatch.setattr(np, "unwrap", no_float)
    monkeypatch.setattr(np, "angle", no_float)
    output = rx._track_equalized_common_phase(grid)
    np.testing.assert_allclose(output, sent, atol=.004)


def signal_dict(signal):
    return {"signal_stream": signal, "sample_rate_Hz": 1., "signal_length": len(signal),
            "duration_seconds": float(len(signal))}


@pytest.mark.parametrize("method,cfo", [("auto", False), ("auto", True), ("configured_inverse", False)])
def test_float_mode_never_calls_integer_iq_even_with_saved_operation_config(method, cfo, monkeypatch):
    from simulation.fixedpoint_cli import demo_params
    from transmitter.THzTransmitter import THzTransmitter
    from channel.THzChannel import THzChannel
    from receiver.THzReceiver import THzReceiver
    from receiver import FixedOFDMIntegration as integer_iq
    from fixedpoint import arithmetic
    from thz_sim_ui.services.backend import BackendService

    saved = fixed_params()["fixed_point"]
    mapped = BackendService.map_ui_params_to_phy_params({
        "仿真数值模式": "浮点", "链路模式": "SISO-OFDM", "IQ补偿": "是", "_fixed_point": saved,
    })
    assert mapped["fixed_point"]["enable_fixed"] is False
    assert mapped["fixed_point"]["modules"]["ofdm.rx.iq"]["arithmetic_level"] == "operation"
    # 保留 operation 配置但关闭顶层开关；任何整数 IQ 或量化计算被调用都会立即失败。
    for name in ("estimate_frame", "equalize_frame", "smooth_response", "track_common_phase", "blind_whiten"):
        monkeypatch.setattr(integer_iq, name, no_float)
    monkeypatch.setattr(ConfiguredRXIQCompensator, "_compensate_fixed", no_float)
    monkeypatch.setattr(arithmetic, "quantize", no_float)

    params = demo_params("ofdm", snr=40.)
    params.update(subframe_ofdm_num=8, pilot_block_indexes=[0, 3, 6], gi_length=8,
                  oversampling=1, sample_length=128, enable_iq_compensation=True,
                  enable_iq_imbalance=True, iq_imbalance_position="rx",
                  rx_iq_gain_imbalance_db=2., rx_iq_phase_imbalance_deg=5.,
                  iq_compensation_method=method, enable_cfo=cfo, enable_cfo_compensation=cfo,
                  ppm=1., enable_phase_noise=False)
    def run(config):
        current = params.clone()
        current.update(fixed_point=config)
        np.random.seed(541)
        tx = THzTransmitter(current)
        sent = tx.run()
        received = THzChannel(current).run(sent)
        rx = THzReceiver(current, tx)
        decoded = rx.run(received)
        assert rx.fixed_context.diagnostics == {}
        assert all("operation" not in row["levels"] for row in rx.fixed_context.coverage.values())
        return rx.rx_equalized["signal_stream"], decoded["signal_stream"]
    clean = run({})
    switched = run(mapped["fixed_point"])
    for reference, actual in zip(clean, switched):
        np.testing.assert_array_equal(actual, reference)


def test_integer_blind_whitening_matches_float_spd_solution(monkeypatch):
    params = fixed_params(enable_iq_imbalance=True, iq_imbalance_position="rx")
    rng = np.random.default_rng(94)
    signal = 1.15 * rng.normal(0, .3, 2048) + 1j * rng.normal(0, .3, 2048)
    signal = signal.real + 1j * (.8 * signal.imag + .15 * signal.real)
    reference = BlindRXIQWhiteningCompensator(dict(params, fixed_point={})).compensate(signal_dict(signal))
    comp = BlindRXIQWhiteningCompensator(params)
    monkeypatch.setattr(np.linalg, "eigh", no_float)
    monkeypatch.setattr(np.linalg, "solve", no_float)
    result = comp.compensate(signal_dict(signal))
    np.testing.assert_allclose(result["signal_stream"], reference["signal_stream"], atol=.004)
    assert result["iq_blind_diagnostics"]["arithmetic"] == "operation"


def test_integer_blind_whitening_rejects_degenerate_signal():
    params = fixed_params(enable_iq_imbalance=True, iq_imbalance_position="rx")
    with pytest.raises(np.linalg.LinAlgError):
        BlindRXIQWhiteningCompensator(params).compensate(signal_dict(np.ones(32, complex)))


@pytest.mark.parametrize("normalize", [False, True])
def test_integer_configured_iq_inverse(normalize):
    from channel.IQImbalance import IQImbalance
    params = fixed_params(enable_iq_imbalance=True, iq_imbalance_position="rx", iq_imbalance_model="fid",
                          iq_power_normalize=normalize, rx_iq_gain_imbalance_db=2., rx_iq_phase_imbalance_deg=5.)
    rng = np.random.default_rng(64)
    sent = rng.normal(0, .3, 128) + 1j * rng.normal(0, .3, 128)
    _, _, mu, nu = IQImbalance.compute_fid_coefficients(2., 5.)
    if normalize:
        gain = np.sqrt(abs(mu)**2 + abs(nu)**2)
        mu, nu = mu / gain, nu / gain
    comp = ConfiguredRXIQCompensator(params)
    result = comp.compensate(signal_dict(mu * sent + nu * np.conj(sent)))
    np.testing.assert_allclose(result["signal_stream"], sent, atol=.001)
    assert result["iq_configured_diagnostics"]["arithmetic"] == "operation"


@pytest.mark.parametrize("position,model,cfo", [("rx", "fid", False), ("both", "fd", False), ("rx", "fid", True)])
def test_integer_iq_full_ofdm_link(position, model, cfo):
    from simulation.fixedpoint_cli import demo_params
    from simulation.fixedpoint_comparison import run_float_fixed_comparison
    params = demo_params("ofdm", snr=45.)
    params.update(subwave_num=512, subframe_ofdm_num=8, pilot_block_indexes=[0, 3, 6],
                  gi_length=8, oversampling=1, sample_length=128,
                  enable_iq_compensation=True, enable_iq_imbalance=True,
                  iq_imbalance_position=position, iq_imbalance_model=model,
                  rx_iq_gain_imbalance_db=2., rx_iq_phase_imbalance_deg=5.,
                  tx_iq_gain_imbalance_db=1., tx_iq_phase_imbalance_deg=3.,
                  tx_iq_gI_taps=[1., .04], tx_iq_gQ_taps=[1., -.03],
                  rx_iq_gI_taps=[1., .02], rx_iq_gQ_taps=[1., -.02],
                  enable_cfo=cfo, enable_cfo_compensation=cfo, ppm=1.,
                  enable_phase_noise=False)
    config = fixed_params()["fixed_point"]
    result = run_float_fixed_comparison(params, config, {"seed": 2026, "range_analysis": False})
    assert result["float"]["ber"] == 0
    assert result["fixed"]["ber"] == 0
    assert not result["fixed"]["length_mismatch"]
    coverage = result["fixed_report"]["coverage"]
    for mid in ("ofdm.rx.iq", "ofdm.rx.channel_estimation", "ofdm.rx.equalizer"):
        assert "operation" in coverage[mid]["levels"]
    if cfo:
        assert "operation" in coverage["rx.iq.blind"]["levels"]

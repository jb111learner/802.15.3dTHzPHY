"""Power, stream order, exact constrained search and platform execution tests."""
import contextlib
import io
import numpy as np
import pytest

from params.PHYParams import PHYParams
from utils.PolarizedMIMO import SCHEMES, preset, channel_and_precoder, nominal_rate
from receiver.PolarizedSearch import CONSTELLATION, LABELS, soft_ml_detect, ml_detect, constrained_llrs
from simulation.SimulationManager import SimulationManager


def small_params(scheme, **changes):
    p = PHYParams()
    settings = preset(scheme)
    settings.update(subwave_num=2, gi_length=1, subframe_ofdm_num=15,
                    duration=None, sample_length=16, SNRdB=70., enable_awgn=False,
                    random_seed=908, seed_strategy="固定种子", scramble=True, mimo_use_numba=False)
    settings.update(changes)
    p.update(**settings)
    return p


@pytest.mark.parametrize("scheme", SCHEMES)
def test_geometry_port_order_and_total_power(scheme):
    p = small_params(scheme)
    h, precoder, spacing = channel_and_precoder(p)
    assert h.shape == (2, 4, 4)
    assert np.sum(abs(precoder)**2) == pytest.approx(1.)
    if scheme.startswith("singlepol"):
        from utils.PolarizedMIMO import singlepol_channel_and_precoder
        combiner = singlepol_channel_and_precoder(p)[3]
        assert spacing == pytest.approx(np.sqrt(3e8/1e12*10/4))
        assert np.all(abs(h) > 0)
        np.testing.assert_allclose(combiner@combiner.conj().T, np.eye(4), atol=1e-12)
        effective = np.einsum("ij,kjl,lm->kim", combiner, h, precoder)
        np.testing.assert_allclose(effective[:, :2, 3:], 0, atol=1e-12)
        np.testing.assert_allclose(effective[:, 2:, :3], 0, atol=1e-12)
        return
    assert spacing == pytest.approx(np.sqrt(3e8/1e12*10/2))
    np.testing.assert_array_equal(h[:, ::2, 1::2], 0)
    np.testing.assert_array_equal(h[:, 1::2, ::2], 0)
    np.testing.assert_allclose(h[:, ::2, ::2], h[:, 1::2, 1::2])
    half = precoder.shape[1]//2
    np.testing.assert_array_equal(precoder[::2, half:], 0)
    np.testing.assert_array_equal(precoder[1::2, :half], 0)


def exhaustive(channel, received, noise):
    pair = np.column_stack((np.repeat(CONSTELLATION, 256), np.tile(CONSTELLATION, 256)))
    partial = pair @ channel[:, :2].T
    minima = np.full((3, 8, 2), np.inf)
    best, solution = np.inf, None
    for index, third in enumerate(CONSTELLATION):
        distances = np.sum(abs(received-partial-channel[:, 2]*third)**2, axis=1)
        candidate = int(np.argmin(distances))
        if distances[candidate] < best:
            best, solution = distances[candidate], np.r_[pair[candidate], third]
        grid = distances.reshape(256, 256)
        first, second = grid.min(axis=1), grid.min(axis=0)
        for bit in range(8):
            for value in (0, 1):
                mask = LABELS[:, bit] == value
                minima[0, bit, value] = min(minima[0, bit, value], first[mask].min())
                minima[1, bit, value] = min(minima[1, bit, value], second[mask].min())
            value = LABELS[index, bit]
            minima[2, bit, value] = min(minima[2, bit, value], distances.min())
    return (minima[..., 1]-minima[..., 0])/noise, solution


def test_exact_joint_soft_and_hard_search_against_full_256_cubed_enumeration():
    spatial = np.array([[1, .6+.1j], [.2j, 1]])
    precoder = np.array([[1, 0, 1/np.sqrt(2)], [0, 1, 1j/np.sqrt(2)]])/np.sqrt(6)
    h = spatial@precoder
    received = h@CONSTELLATION[[35, 98, 211]] + [.017+.025j, -.031j]
    expected, symbols = exhaustive(h, received, .001)
    actual = soft_ml_detect(h[None], received[None], .001, accelerated=False)[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(ml_detect(h[None], received[None], accelerated=False)[0], symbols)
    if constrained_llrs is not None:
        from receiver.PolarizedDetector import bounded_numba_threads
        with bounded_numba_threads(True):
            accelerated = soft_ml_detect(h[None], received[None], .001, accelerated=True)[0]
            accelerated_symbols = ml_detect(h[None], received[None], accelerated=True)[0]
        np.testing.assert_allclose(accelerated, expected, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(accelerated_symbols, symbols)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_platform_noiseless_presets_and_valid_bit_mapping(scheme, tmp_path):
    p = small_params(scheme)
    progress = []
    with contextlib.redirect_stdout(io.StringIO()):
        output = SimulationManager(p, output_dir=tmp_path, save_plots=False).run_once(progress_callback=progress.append)
    result = output["result"]
    assert result["tx_signal"]["signal_stream"].shape[0] == 4
    assert result["comparison_metrics"]["bits"] == 128
    assert result["comparison_metrics"]["length_mismatch"] is False
    assert result["synchronization_performed"] is False
    assert result["simulation_domain"] == "frequency_equivalent"
    assert output["metrics"]["logical_streams"] == (4 if "4stream" in scheme else 6)
    assert progress == [5, 35, 55, 90, 98]
    if scheme != "dualpol_6stream_mmse":
        assert result["ber"] == 0
    else:
        assert result["ber"] > 0  # Overloaded linear MMSE cannot separate the discrete streams exactly.


def test_original_nominal_rates_include_cp_and_coding():
    for scheme in SCHEMES:
        rate = 1.303272727273 if scheme.endswith("soft_ldpc") else 1.396363636364
        p = PHYParams(); p.update(**preset(scheme))
        assert nominal_rate(p)/1e12 == pytest.approx(rate)


def test_multiple_frames_scrambling_and_soft_decoder_block_mapping(tmp_path):
    p = small_params("dualpol_6stream_soft_ldpc", sample_length=336)
    with contextlib.redirect_stdout(io.StringIO()):
        result = SimulationManager(p, output_dir=tmp_path, save_plots=False).run_once()["result"]
    assert result["comparison_metrics"]["bits"] == 2688
    assert result["comparison_metrics"]["blocks"] == 2
    assert result["ber"] == 0


def test_noise_and_payload_reproduce_without_global_rng_dependency(tmp_path):
    p = small_params("dualpol_6stream_soft_ldpc", enable_awgn=True, SNRdB=30)
    manager = SimulationManager(p, output_dir=tmp_path, save_plots=False)
    with contextlib.redirect_stdout(io.StringIO()):
        a = manager.run_once()["result"]
        np.random.standard_normal(73)
        b = manager.run_once()["result"]
        c = manager.run_once(dict(random_seed=909))["result"]
    np.testing.assert_array_equal(a["rx_signal"]["frequency_grid"], b["rx_signal"]["frequency_grid"])
    np.testing.assert_array_equal(a["information_bits"], b["information_bits"])
    assert not np.array_equal(a["rx_signal"]["frequency_grid"], c["rx_signal"]["frequency_grid"])


@pytest.mark.parametrize("scheme,awgn", [("dualpol_6stream_soft_ldpc", False), ("dualpol_6stream_soft_ldpc", True),
                                       ("singlepol_6stream_soft_ldpc", True)])
def test_new_frequency_path_supports_paired_fixed_point_reports(scheme, awgn):
    from simulation.fixedpoint_comparison import run_float_fixed_comparison
    from simulation.fixedpoint_config_bridge import map_numeric_ui_parameters
    p = small_params(scheme, enable_awgn=awgn)
    cfg = map_numeric_ui_parameters({"仿真数值模式": "定点"}, p._params)["fixed_point"]
    with contextlib.redirect_stdout(io.StringIO()):
        result = run_float_fixed_comparison(p, cfg, {"seed": 104, "range_analysis": False})
    assert result["float"]["ber"] == result["fixed"]["ber"] == 0
    assert (result["stimulus"]["noise_sha256"] is not None) == awgn
    assert "operation" in result["fixed_report"]["coverage"]["tx.modulator"]["levels"]
    assert "operation" in result["fixed_report"]["coverage"]["mimo.rx.polarized_detector"]["levels"]
    if scheme.endswith("soft_ldpc"):
        assert "operation" in result["fixed_report"]["coverage"]["ldpc.decoder"]["levels"]


@pytest.mark.parametrize("change", [dict(num_spatial_streams=8), dict(pi2_rotation=True),
                                     dict(enable_cfo=True), dict(oversampling=2), dict(code_type="RS"),
                                     dict(subframe_ofdm_num=16), dict(ldpc_standard_rate="11/15")])
def test_incompatible_research_parameters_are_rejected(change):
    with pytest.raises(ValueError):
        small_params("dualpol_6stream_soft_ldpc", **change)

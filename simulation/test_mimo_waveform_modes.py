import contextlib
import io
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import pytest
from params.PHYParams import PHYParams
from simulation.SimulationManager import SimulationManager
from simulation.test_mimo_integration import _integration_params
from simulation.test_polarized_mimo import small_params
from utils.PolarizedMIMO import UI_SCHEMES


def params_for(scheme, **changes):
    if scheme.endswith("soft_ldpc"):
        p = small_params(scheme, subwave_num=8, gi_length=4, sample_length=336,
                         mimo_waveform_mode=True, mimo_csi_mode="estimated", mimo_use_numba=True,
                         scramble=False)
    else:
        ports = 4 if scheme == "spatial_4stream" else 2
        p = _integration_params(num_tx=ports, num_rx=ports, num_spatial_streams=ports)
    p.update(**changes)
    return p


def run(p, tmp_path):
    with contextlib.redirect_stdout(io.StringIO()):
        return SimulationManager(p, output_dir=tmp_path, save_plots=False).run_once()["result"]


@pytest.mark.parametrize("scheme", UI_SCHEMES)
@pytest.mark.parametrize("iq", [False, True])
def test_time_sync_cfo_and_iq_compensation(scheme, iq, tmp_path):
    p = params_for(scheme, enable_cfo=True, enable_cfo_compensation=True,
                   fc=1e12, ppm=.1, enable_iq_imbalance=iq, enable_iq_compensation=iq,
                   rx_iq_gain_imbalance_db=1.5, rx_iq_phase_imbalance_deg=7.)
    if not scheme.endswith("soft_ldpc"):
        p.update(fc=1e9, ppm=.05)
    r = run(p, tmp_path)
    assert r["synchronization_performed"]
    assert r["ber"] == 0
    assert r["rx_equalized"]["estimated_cfo_Hz"] == pytest.approx(p.get("fc")*p.get("ppm")*1e-6, abs=1e-5)
    assert r["rx_equalized"]["mimo_sync_offset"] >= 0


@pytest.mark.parametrize("scheme", ["dualpol_6stream_soft_ldpc", "singlepol_6stream_soft_ldpc"])
def test_soft_multipath_and_cfo_compensation_switch(scheme, tmp_path):
    p = params_for(scheme, enable_cfo=True, enable_cfo_compensation=True,
                   ppm=2., fc=1e12, enable_multipath=True, mimo_num_taps=3)
    corrected = run(p, tmp_path)
    assert corrected["ber"] == 0
    p.update(enable_cfo_compensation=False)
    uncorrected = run(p, tmp_path)
    assert uncorrected["ber"] > 0


def test_soft_direct_transmitter_receiver_entrypoint():
    from simulation.test_mimo_integration import _run_link
    p = params_for("dualpol_6stream_soft_ldpc", enable_cfo=True, enable_cfo_compensation=True, ppm=.02)
    tx, _, rx, decoded = _run_link(p)
    np.testing.assert_array_equal(decoded["signal_stream"], tx.data_bits_dict["signal_stream"])
    assert rx.llr_dict["input_is_soft"]


@pytest.mark.parametrize("scheme", UI_SCHEMES)
@pytest.mark.parametrize("impairment", ["noise", "phase", "pa"])
def test_channel_noise_phase_and_pa_switches_reach_waveform(scheme, impairment, tmp_path):
    p = params_for(scheme)
    clean = run(p, tmp_path)
    p.update(enable_awgn=impairment == "noise", SNRdB=60,
             enable_phase_noise=impairment == "phase", phase_noise_std=.0001,
             enable_pa=impairment == "pa")
    impaired = run(p, tmp_path)
    assert not np.array_equal(clean["rx_signal"]["signal_stream"], impaired["rx_signal"]["signal_stream"])
    assert (impaired["rx_signal"]["noise_power"] > 0) == (impairment == "noise")
    if impairment == "pa":
        assert impaired["rx_signal"]["pa_diagnostics"]["pa_model"] == "modified_rapp"


@pytest.mark.parametrize("scheme", UI_SCHEMES)
def test_ui_only_three_choices_and_roundtrip(scheme):
    from PySide6.QtWidgets import QApplication
    from thz_sim_ui.pages.parameter_config_page import ParameterConfigPage
    from thz_sim_ui.services.backend import BackendService
    app = QApplication.instance() or QApplication([])
    page = ParameterConfigPage()
    page.set_all_parameters({"链路模式": "MIMO-OFDM", "MIMO传输方案": UI_SCHEMES[scheme]})
    assert page.mimo_scheme.count() == 3
    assert page._mimo_group.layout().rowCount() == 1
    saved = page.get_all_parameters()
    page.set_all_parameters(saved)
    saved = page.get_all_parameters()
    saved["_channel_params"] = dict(enable_cfo=True, enable_phase_noise=True, enable_iq_imbalance=True, enable_pa=True)
    mapped = BackendService.map_ui_params_to_phy_params(saved)
    p = PHYParams(); p.update(**{k:v for k,v in mapped.items() if k in p._params})
    assert p.get("num_tx") == (2 if scheme == "spatial_multiplexing" else 4)
    assert all(p.get(k) for k in saved["_channel_params"])
    assert page.enable_cfo_comp.isEnabled() and page.enable_iq_comp.isEnabled()
    if scheme.endswith("soft_ldpc"):
        assert p.get("mimo_waveform_mode") and p.get("mimo_csi_mode") == "estimated"
    page.close()


@pytest.mark.parametrize("scheme", ["spatial_4stream", "dualpol_4stream_mmse", "4×4 四流 MIMO"])
def test_removed_four_stream_configuration_is_rejected(scheme):
    from utils.PolarizedMIMO import scheme_from_ui
    with pytest.raises(ValueError, match="四流方案已删除"):
        scheme_from_ui({"MIMO传输方案": scheme})


def test_singlepol_center_channel_gain_and_all_port_coupling():
    from utils.PolarizedMIMO import channel_and_precoder
    dual = params_for("dualpol_6stream_soft_ldpc")
    single = params_for("singlepol_6stream_soft_ldpc")
    hd, pd, _ = channel_and_precoder(dual)
    hs, ps, _ = channel_and_precoder(single)
    np.testing.assert_allclose(np.sum(abs(hd)**2, axis=(1,2)), 8.)
    np.testing.assert_allclose(np.sum(abs(hs)**2, axis=(1,2)), 8.)
    assert np.all(abs(hs) > 0) and np.count_nonzero(hd == 0) > 0
    assert np.all(np.linalg.norm(ps, axis=1) > 0)
    assert np.linalg.matrix_rank(ps) == 4

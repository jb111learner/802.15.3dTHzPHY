"""Independent integer-search reference, actual DSP coverage and UI integration."""
import contextlib
import io
import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
import numpy as np
import pytest
from fixedpoint.kernels.overloaded import checked_distance_differences
from receiver.PolarizedSearch import LEVELS, LABELS
from utils.PolarizedMIMO import UI_SCHEMES
from simulation.test_mimo_waveform_modes import params_for
from simulation.fixedpoint_config_bridge import map_numeric_ui_parameters
from simulation.fixedpoint_comparison import run_float_fixed_comparison


def integer_exhaustive(r,z,c,levels):
    """Independently enumerate all 256**3 transmitted tuples in receive coordinates."""
    axes = np.column_stack((np.repeat(levels,16),np.tile(levels,16)))
    first,second = np.repeat(axes,256,axis=0),np.tile(axes,(256,1))
    predictions = np.column_stack((r[0]*first[:,0]+r[1]*second[:,0]-r[2]*second[:,1],
                                   r[0]*first[:,1]+r[1]*second[:,1]+r[2]*second[:,0],
                                   r[3]*second[:,0],r[3]*second[:,1]))
    minima = np.full((3,8,2),np.iinfo(np.int64).max,dtype=np.int64)
    for third in range(256):
        sr,si = axes[third]
        contribution = np.array([c[0]*sr-c[1]*si,c[0]*si+c[1]*sr,c[2]*sr-c[3]*si,c[2]*si+c[3]*sr])
        residual = z-predictions-contribution
        distances = np.sum(residual*residual,axis=1).reshape(256,256)
        for bit in range(8):
            for value in (0,1):
                mask = LABELS[:,bit] == value
                minima[0,bit,value] = min(minima[0,bit,value],distances[mask].min())
                minima[1,bit,value] = min(minima[1,bit,value],distances[:,mask].min())
            value = LABELS[third,bit]
            minima[2,bit,value] = min(minima[2,bit,value],distances.min())
    return minima[:,:,1]-minima[:,:,0]


def test_integer_bit_minima_match_full_256_cubed_reference():
    levels = np.rint(LEVELS*256).astype(np.int64)
    r = np.array([181,47,-33,201],np.int64)
    c = np.array([61,-39,43,80],np.int64)
    z = np.array([-15837,33481,17884,-14627],np.int64)
    expected = integer_exhaustive(r,z,c,levels)
    from receiver.PolarizedDetector import bounded_numba_threads
    with bounded_numba_threads(True):
        actual = checked_distance_differences(r[None],z[None],c[None],levels)[0]
    np.testing.assert_array_equal(actual,expected)


def test_integer_search_rejects_overflow_and_collapsed_constellation():
    levels = np.rint(LEVELS*256).astype(np.int64)
    with pytest.raises(OverflowError):
        checked_distance_differences(np.full((1,4),1<<40),np.zeros((1,4),np.int64),np.ones((1,4),np.int64),levels)
    with pytest.raises(ValueError,match="distinguish"):
        checked_distance_differences(np.ones((1,4),np.int64),np.zeros((1,4),np.int64),np.ones((1,4),np.int64),np.zeros(16,np.int64))


@pytest.mark.parametrize("scheme",UI_SCHEMES)
def test_waveform_paired_integer_profile_and_coverage(scheme):
    p = params_for(scheme,sample_length=168 if scheme.endswith("soft_ldpc") else 22,
                   enable_cfo=True,enable_cfo_compensation=True,ppm=.02)
    if not scheme.endswith("soft_ldpc"):
        p.update(fc=1e9,ppm=.05)
    config = map_numeric_ui_parameters({"仿真数值模式":"定点"},p._params)["fixed_point"]
    with contextlib.redirect_stdout(io.StringIO()):
        result = run_float_fixed_comparison(p,config,{"seed":104,"range_analysis":False})
    assert result["float"]["ber"] == result["fixed"]["ber"] == 0
    coverage = result["fixed_report"]["coverage"]
    modules = ["tx.modulator","mimo.tx.ifft","mimo.rx.synchronization","mimo.rx.cfo",
               "mimo.rx.fft","mimo.rx.channel_estimation"]
    if scheme.endswith("soft_ldpc"):
        modules += ["mimo.tx.polarized_precoder","mimo.rx.polarized_detector","ldpc.decoder"]
    else:
        modules += ["mimo.rx.detector"]
    for module in modules:
        assert "operation" in coverage[module]["levels"],module


@pytest.mark.parametrize("scheme",[k for k in UI_SCHEMES if k.endswith("soft_ldpc")])
def test_integer_detector_never_calls_float_search_or_qr(scheme,monkeypatch,tmp_path):
    import receiver.PolarizedDetector as module
    from simulation.SimulationManager import SimulationManager
    def forbidden(*args,**kwargs):
        raise AssertionError("floating detector called during integer mode")
    monkeypatch.setattr(module,"soft_ml_detect",forbidden)
    monkeypatch.setattr(np.linalg,"qr",forbidden)
    p = params_for(scheme,sample_length=168)
    p.update(fixed_point=map_numeric_ui_parameters({"仿真数值模式":"定点"},p._params)["fixed_point"])
    with contextlib.redirect_stdout(io.StringIO()):
        result = SimulationManager(p,output_dir=tmp_path,save_plots=False).run_once()["result"]
    assert result["ber"] == 0


@pytest.mark.parametrize("scheme",UI_SCHEMES)
def test_ui_integer_mode_roundtrip_for_all_mimo_schemes(scheme):
    from PySide6.QtWidgets import QApplication
    from thz_sim_ui.pages.parameter_config_page import ParameterConfigPage
    from thz_sim_ui.services.backend import BackendService
    app = QApplication.instance() or QApplication([])
    page = ParameterConfigPage()
    page.set_all_parameters({"链路模式":"MIMO-OFDM","MIMO传输方案":UI_SCHEMES[scheme],"仿真数值模式":"定点"})
    page.set_all_parameters(page.get_all_parameters())
    mapped = BackendService.map_ui_params_to_phy_params(page.get_all_parameters())
    names = ["mimo.tx.ifft","mimo.rx.synchronization","mimo.rx.fft"]
    if scheme.endswith("soft_ldpc"):
        names += ["mimo.tx.polarized_precoder","mimo.rx.polarized_detector"]
    assert all(mapped["fixed_point"]["modules"][name]["arithmetic_level"] == "operation" for name in names)
    page.numeric_mode.setCurrentText("量化仿真")
    mapped = BackendService.map_ui_params_to_phy_params(page.get_all_parameters())
    assert all(v["arithmetic_level"] == "boundary" for v in mapped["fixed_point"]["modules"].values())
    page.close()

"""Scheme selection, project round trips, physical rate and backend routing."""
import json
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from params.PHYParams import PHYParams
from utils.PolarizedMIMO import SCHEMES, UI_SCHEMES, LEGACY_LABEL
from thz_sim_ui.pages.parameter_config_page import ParameterConfigPage, PRESET_TABLE
from thz_sim_ui.services.backend import BackendService, _execute_batch_point
from thz_sim_ui.services.result_utils import compute_theoretical_phy_rate


@pytest.mark.parametrize("scheme", ["dualpol_6stream_soft_ldpc", "singlepol_6stream_soft_ldpc"])
def test_research_profile_ui_roundtrip_and_model_contract(scheme):
    app = QApplication.instance() or QApplication([])
    page = ParameterConfigPage()
    page.set_all_parameters({"mimo_scheme": scheme})
    saved = page.get_all_parameters()
    assert saved["链路模式"] == "MIMO-OFDM"
    assert saved["调制方式"] == "256QAM"
    page.set_all_parameters(saved)
    mapped = BackendService.map_ui_params_to_phy_params(page.get_all_parameters())
    p = PHYParams(); p.update(**{k:v for k,v in mapped.items() if k in p._params})
    assert p.get("num_tx") == p.get("num_rx") == 4
    assert p.get("num_spatial_streams") == (4 if "4stream" in scheme else 6)
    assert p.get("mimo_scheme") == scheme
    assert p.get("pi2_rotation") is False
    assert p.get("code_type") == ("LDPC" if scheme.endswith("soft_ldpc") else "NONE")
    assert page._collect_params()["polarized"]
    rate = page._collect_params()["rs"]*8*p.get("num_spatial_streams")*page._collect_params()["eta"]
    assert rate == pytest.approx(compute_theoretical_phy_rate(p))
    assert page.enable_cfo_comp.isEnabled()
    page.close()


def test_all_templates_and_legacy_dual_stream_are_available():
    app = QApplication.instance() or QApplication([])
    page = ParameterConfigPage()
    for index, row in enumerate(PRESET_TABLE.values()):
        if "MIMO方案" in row:
            page.preset_mode.setCurrentIndex(index)
            assert page._scheme_id() == row["MIMO方案"]
            assert page.link_mode.currentText() == "MIMO-OFDM"
    page.mimo_scheme.setCurrentText(UI_SCHEMES["spatial_multiplexing"])
    mapped = BackendService.map_ui_params_to_phy_params(page.get_all_parameters())
    assert mapped["num_tx"] == mapped["num_rx"] == mapped["num_spatial_streams"] == 2
    assert mapped["mimo_scheme"] == "spatial_multiplexing"
    page.close()


def test_batch_worker_uses_new_scheme_and_independent_runs():
    progress = []
    ui = {"链路模式": "MIMO-OFDM", "MIMO传输方案": SCHEMES["dualpol_6stream_soft_ldpc"],
          "OFDM子载波数": "64", "单帧OFDM符号数": 1, "CP长度": 4,
          "_mimo_params": {"mimo_use_numba": False}}
    from simulation.PolarizedLink import run_batch_point
    from simulation.test_mimo_waveform_modes import params_for
    result = run_batch_point(params_for("dualpol_6stream_soft_ldpc"), 80., 2, 2, 0,
                             lambda runs, errors: progress.append(runs))
    assert result["simulation_domain"] == "time_domain"
    assert result["logical_streams"] == 6 and result["physical_ports"] == 4
    assert result["total_frames"] == 2
    assert result["BER"] == 0
    assert progress == [1, 2]


def test_research_metrics_save_model_scope(tmp_path):
    params = PHYParams()
    from utils.PolarizedMIMO import preset, MODEL_NOTE
    params.update(**preset("dualpol_6stream_soft_ldpc"))
    output = {"params": params, "metrics": {"ber": 0., "simulation_domain": "frequency_equivalent",
              "mimo_scheme": params.get("mimo_scheme"), "model_assumptions": MODEL_NOTE,
              "physical_ports": 4, "logical_streams": 4}}
    BackendService._save_metrics_json(output, tmp_path)
    metrics = json.loads((tmp_path/"metrics.json").read_text(encoding="utf-8"))
    assert metrics["simulation_domain"] == "frequency_equivalent"
    assert metrics["physical_ports"] == 4
    assert "SNR=" in metrics["model_assumptions"]


def test_main_window_run_plots_and_result_page_research_metadata(tmp_path):
    import contextlib
    import io
    from PySide6.QtWidgets import QLabel
    from thz_sim_ui.main_window import MainWindow
    from thz_sim_ui.services.backend import BatchCompareThread
    from simulation.SimulationManager import SimulationManager
    from simulation.test_polarized_mimo import small_params
    app = QApplication.instance() or QApplication([])
    backend = BackendService()
    window = MainWindow(backend)
    with contextlib.redirect_stdout(io.StringIO()):
        output = SimulationManager(small_params("dualpol_6stream_soft_ldpc"),
                                   output_dir=tmp_path, save_plots=False).run_once()
        backend.save_simulation_plots([output], tmp_path)
        # Research mode has no matched filter; batch plotting must still show detection.
        batch = BatchCompareThread({}, str(tmp_path))
        batch._batch_save_matched_filter_plots(output["result"], tmp_path/"receiver")
    assert (tmp_path/"transmitter/transmitter_time.png").exists()
    assert (tmp_path/"channel/channel_constellation.png").exists()
    assert (tmp_path/"receiver/rx_eq_constellation.png").exists()
    assert not (tmp_path/"receiver/rx_mf_spectrum.png").exists()
    window.current_project_folder = str(tmp_path)
    page = window.pages["result_analysis"]
    page.load_task_results()
    texts = " ".join(label.text() for label in page.findChildren(QLabel))
    assert "频域等效" in texts
    assert "6 路逻辑流" in texts
    metrics = json.loads((tmp_path/"metrics.json").read_text(encoding="utf-8"))
    assert metrics["ber"] == 0
    assert metrics["mimo_ldpc_profile"] == "platform_standard"
    assert metrics["total_bits"] == 128
    window.close()

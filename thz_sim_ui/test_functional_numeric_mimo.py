import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("NUMBA_NUM_THREADS", "2")

import numpy as np
import pytest


def test_precision_and_rate_ui_routes_and_constraints():
    from PySide6.QtWidgets import QApplication, QLabel
    from thz_sim_ui.pages.functional_test_page import FunctionalTestPage
    from thz_sim_ui.services.functional_phy import PRECISION_MODES
    app = QApplication.instance() or QApplication([])
    page = FunctionalTestPage()
    try:
        assert page.test_radios[4].text() == "浮/定点精度验证"
        assert all("接口已预留" not in label.toolTip() for label in page.param_stack.findChildren(QLabel))
        assert [page.prec_mode.itemText(i) for i in range(page.prec_mode.count())] == list(PRECISION_MODES)
        assert not page.prec_format.isEnabled()
        page.prec_numeric_mode.setCurrentText("定点")
        page.prec_mode.setCurrentIndex(2)
        payload = page._build_payload("precision")
        assert payload["link_mode"] == "2X2MIMO-OFDM"
        assert payload["numeric_mode"] == "定点"
        assert payload["word_length"] == 24 and payload["fractional_length"] == 18
        assert not page.prec_polarization.isEnabled()
        assert not page.prec_duration.isEnabled()
        page.prec_mode.setCurrentIndex(3)
        page.prec_polarization.setCurrentIndex(1)
        page.prec_mode.setCurrentIndex(2)
        assert page._build_payload("precision")["polarization"] == "single"
        page.prec_format.setCurrentIndex(3)
        page.prec_word_length.setValue(12)
        assert page.prec_fractional_length.value() <= 11
        page.total_rate_mimo.setCurrentIndex(1)
        page.total_rate_precoding.setCurrentIndex(1)
        rate = page._build_payload("total_phy_rate")
        assert rate["overload_precoding"] and rate["mimo_configuration"] == "4x4"
        assert rate["modulation"] == "256QAM" and rate["ldpc_rate"] == "14/15"
        page.total_rate_polarization.setCurrentIndex(1)
        page.total_rate_mimo.setCurrentIndex(0)
        assert not page._build_payload("total_phy_rate")["overload_precoding"]
        assert page._build_payload("total_phy_rate")["polarization"] == "single"
        for key in ("tbps1_dualpol", "tbps1_singlepol"):
            page.ber_config_combo.setCurrentIndex(page.ber_config_combo.findData(key))
            p = page._build_payload("ber")
            assert p["snr_min"] == 44 and p["snr_max"] == 56 and p["snr_step"] == 2
            assert p["quick_max_bits"] == 100000000 and p["zero_error_bits"] == 40000000
            assert "1.0273 Tbps" in page.ber_link_config.toPlainText()
        app.processEvents()
    finally:
        page.close()


@pytest.mark.parametrize("mode", ["SC", "SISO-OFDM", "2X2MIMO-OFDM", "4X4MIMO-OFDM（预编码）"])
@pytest.mark.parametrize("numeric_mode", ["浮点", "定点"])
def test_precision_runs_real_selected_link(mode, numeric_mode):
    from thz_sim_ui.services.functional_test_service import run_precision_test
    result = run_precision_test(mode, duration=1e-7, SNRdB=60., numeric_mode=numeric_mode)
    assert result["ok"], result["checks"]
    assert result["table"]["rows"]
    assert result["table"]["columns"] == ["模块", "输出信号", "数据类型", "字节数", "判定"]
    assert all("." not in row[0] and row[0] != "链路数值处理" for row in result["table"]["rows"])
    assert result["data"]["numeric_mode"] == numeric_mode
    if mode == "2X2MIMO-OFDM":
        p = result["data"]["phy_params"]
        assert p["num_tx"] == p["num_rx"] == p["num_spatial_streams"] == 2
        assert p["mimo_scheme"] == "spatial_multiplexing" and not p["mimo_waveform_mode"]
    if numeric_mode == "定点":
        assert any("整数内核已执行" in c["name"] and c["ok"] for c in result["checks"])
        assert any("W/F=" in row[2] for row in result["table"]["rows"])
        assert all(len(row) == 5 for row in result["table"]["rows"])
    elif "MIMO" in mode:
        names = {row[0] for row in result["table"]["rows"]}
        assert len(names) >= 12
        assert names >= {"TX 调制", "TX 空间流映射", "TX 插入循环前缀", "TX 同步与正交训练前导",
            "RX 同步相关", "RX 帧同步对齐", "RX 去除循环前缀", "RX OFDM 处理（FFT）", "RX 信道估计",
            "RX 空间均衡与检测", "RX 空间流解映射", "RX LLR 软信息", "噪声方差"}
        assert ("TX 六流过载预编码" in names) == mode.startswith("4X4")


@pytest.mark.parametrize("mode", ["2X2MIMO-OFDM", "4X4MIMO-OFDM（预编码）"])
def test_mimo_precision_detects_reduced_fft_output_precision(monkeypatch, mode):
    from receiver.MIMOReceiverProcessor import MIMOReceiverProcessor
    from thz_sim_ui.services.functional_test_service import run_precision_test
    original = MIMOReceiverProcessor._extract_fft_blocks
    def reduced(self, *args, **kwargs):
        return original(self, *args, **kwargs).astype(np.complex64)
    monkeypatch.setattr(MIMOReceiverProcessor, "_extract_fft_blocks", reduced)
    result = run_precision_test(mode, SNRdB=60.)
    row = next(r for r in result["table"]["rows"] if r[0] == "RX OFDM 处理（FFT）")
    assert not result["ok"] and row[2] == "complex64" and row[-1] == "失败"


@pytest.mark.parametrize("overload", [False, True])
@pytest.mark.parametrize("numeric_mode", ["浮点", "定点"])
def test_precision_observation_preserves_actual_link_arrays(overload, numeric_mode):
    from thz_sim_ui.services.functional_phy import mimo_params, numeric_config, run_numeric_link
    p = mimo_params("4x4" if overload else "2x2", overload, nfft=64,
        symbols=15 if overload else 90, bandwidth_ghz=30., ldpc_rate="14/15")
    p.update(SNRdB=60., fixed_point=numeric_config(p, numeric_mode))
    original = run_numeric_link(p.clone())
    observed = run_numeric_link(p.clone(), collect_precision_stages=True)
    assert observed["precision_stages"]
    assert observed["metrics"] == original["metrics"]
    np.testing.assert_array_equal(observed["decoded"], original["decoded"])
    for name, array in original["stages"].items():
        np.testing.assert_array_equal(observed["stages"][name], array)


def test_fixed_precision_presentation_keeps_integer_coverage_failure():
    from thz_sim_ui.services.precision_table import fixed_precision_table
    rows, checks, modules = fixed_precision_table({"mimo.rx.fft": dict(enabled=True,
        requested_level="operation", levels=["boundary"],
        resolved_formats=dict(output=dict(word_length=24, fractional_length=18)))})
    assert modules == ["mimo.rx.fft"] and rows[0][0] == "RX MIMO-OFDM 傅里叶变换"
    assert rows[0][-1] == "失败" and not checks[0]["ok"]


def test_fixed_precision_table_uses_noise_role_instead_of_waveform_format():
    from thz_sim_ui.services.precision_table import fixed_precision_table
    rows, _, _ = fixed_precision_table({"mimo.rx.noise_estimator": dict(enabled=True,
        requested_level="operation", levels=["operation"], resolved_formats=dict(
            output=dict(word_length=24, fractional_length=18), noise=dict(word_length=40, fractional_length=32)))})
    assert rows[0][1:4] == ["noise_var", "定点 W/F=40/32", "5 / 实数分量"]


@pytest.mark.parametrize("size,overload,polarization,streams", [
    ("2x2", False, "single", 2), ("4x4", False, "single", 4),
    ("4x4", True, "single", 6), ("4x4", True, "dual", 6)])
def test_configurable_rate_measures_real_waveform(size, overload, polarization, streams):
    from thz_sim_ui.services.functional_test_service import run_total_phy_rate_test
    result = run_total_phy_rate_test(.001, size, overload, bandwidth_ghz=30.,
                                   ldpc_rate="14/15", polarization=polarization)
    d = result["data"]
    assert result["ok"] and d["logical_streams"] == streams
    assert d["actual_rate_bps"] == d["information_bits"]/d["waveform_duration_seconds"]
    if overload:
        assert d["actual_rate_bps"] >= 1e12
    else:
        assert d["polarization"] == "single" and not d["overload_precoding"]
    assert d["phy_params"]["bandwidth"] == d["phy_params"]["sample_rate"] == 30e9


def test_invalid_overload_does_not_silently_change_phy():
    from thz_sim_ui.services.functional_phy import mimo_params
    with pytest.raises(ValueError, match="2x2"):
        mimo_params("2x2", True)
    with pytest.raises(ValueError, match="256QAM"):
        mimo_params("4x4", True, modulation="64QAM", ldpc_rate="14/15")


@pytest.mark.parametrize("key", ["tbps1_dualpol", "tbps1_singlepol"])
def test_tbps_ber_defaults_and_real_float_fixed_frames(key):
    from thz_sim_ui.services.ber_test_service import BER_CONFIG_OPTIONS, build_ber_option_config, build_ber_params, run_ber_frame
    for option in BER_CONFIG_OPTIONS:
        lo, hi, step = option["snr_default"]
        assert 5 <= len(np.arange(lo, hi+step/2, step)) <= 7
    config = build_ber_option_config(key, 44, 56, 2)
    assert len(config["snr_values"]) == 7
    params = build_ber_params(config, 56., 20261215)
    assert params.get("mimo_waveform_mode") and params.get("num_spatial_streams") == 6
    for mode in ("浮点", "定点"):
        cfg = dict(config, numeric_mode=mode, word_length=24, fractional_length=18)
        high = run_ber_frame(cfg, 56., 20261215)
        assert high["information_rate_bps"] >= 1e12
        assert high["bits"] == 86016 and high["missing_bits"] == high["extra_bits"] == 0
        assert high["errors"] == 0
    low = run_ber_frame(dict(config, numeric_mode="浮点"), 44., 20261215)
    assert low["errors"] > 0


def test_quality_sampling_persists_trials_and_does_not_stop_at_first_errors(tmp_path):
    from thz_sim_ui.services.ber_test_service import run_ber_test
    config = dict(key="fake", label="sample", snr_values=(0., 1., 2.))
    def frame(config, snr, seed):
        return dict(bits=100, errors=100 if snr == 0 else 1 if snr == 1 else 0, EbN0_dB=snr-1.)
    result = run_ber_test(config=config, quick_max_bits=10000, quick_min_errors=500,
        min_point_bits=1000, min_point_runs=20, min_error_frames=20, zero_error_bits=4000,
        output_root=str(tmp_path), frame_runner=frame)
    points = result["data"]["results"][0]["points"]
    assert [p["total_bits"] for p in points] == [2000, 10000, 4000]
    assert [p["stop_reason"] for p in points] == ["error_target", "bit_cap", "zero_error_limit"]
    from pathlib import Path
    saved = Path(result["data"]["artifact_paths"]["result_json"])
    doc = json.loads(saved.read_text(encoding="utf-8"))
    assert doc["active_point"] is None and doc["sampling"]["max_bits"] == 10000
    trials = [json.loads(p.read_text(encoding="utf-8")) for p in saved.parent.glob("trials/*/trial_*.json")]
    assert sum(t["bits"] for t in trials) == sum(p["total_bits"] for p in points)


def test_quality_sampling_cancellation_saves_partial_point(tmp_path):
    from thz_sim_ui.services.ber_test_service import run_ber_test
    counter = [0]
    def frame(config, snr, seed):
        counter[0] += 1
        return dict(bits=100, errors=0, EbN0_dB=snr)
    result = run_ber_test(config=dict(key="fake", label="cancel", snr_values=(0., 1.)),
        quick_max_bits=10000, min_point_bits=1000, zero_error_bits=4000, min_point_runs=20,
        output_root=str(tmp_path), frame_runner=frame, should_cancel=lambda: counter[0] >= 3)
    assert result["cancelled"] and not result["ok"]
    p = result["data"]["results"][0]["points"][0]
    assert p["total_bits"] == 300 and p["stop_reason"] == "cancelled"


@pytest.mark.parametrize("mod,code", [("QPSK", "LDPC"), ("16QAM", "RS"), ("64QAM", "NONE")])
def test_rate_modulation_coding_and_bandwidth_are_used(mod, code):
    from thz_sim_ui.services.functional_test_service import run_total_phy_rate_test
    a = run_total_phy_rate_test(.001, "2x2", modulation=mod, code_type=code, bandwidth_ghz=15.)
    b = run_total_phy_rate_test(.001, "2x2", modulation=mod, code_type=code, bandwidth_ghz=30.)
    assert a["data"]["phy_params"]["code_type"] == code
    assert b["data"]["actual_rate_bps"] == pytest.approx(2*a["data"]["actual_rate_bps"])
    assert b["data"]["information_bits"] == a["data"]["information_bits"]


def test_real_fixed_ber_trial_archives_arrays_and_keeps_target_status_honest(tmp_path):
    from pathlib import Path
    from thz_sim_ui.services.ber_test_service import run_ber_test
    result = run_ber_test(config_key="tbps1_singlepol", snr_min=56., snr_max=56.,
        numeric_mode="定点", quick_max_bits=86016, min_point_bits=86016,
        min_point_runs=1, zero_error_bits=86016, output_root=str(tmp_path))
    root = Path(result["data"]["artifact_paths"]["trial_directory"])/"snr_56.0000"
    trial = json.loads((root/"trial_000000.json").read_text(encoding="utf-8"))
    assert trial["bits"] == 86016 and trial["errors"] == 0
    params = json.loads((root/"parameters.json").read_text(encoding="utf-8"))["phy"]
    assert params["fixed_point"]["enable_fixed"]
    with np.load(root/"first_stages.npz", allow_pickle=False) as arrays:
        assert "tx.waveform" in arrays and "rx.llr" in arrays
    meta = json.loads((root/"first_stages_metadata.json").read_text(encoding="utf-8"))
    assert meta["seed"] == trial["seed"] and meta["index"] == 0
    assert any("尚未覆盖" in str(item["value"]) for item in result["summary"])
    assert not result["ok"] and result["data"]["completed_scan"]

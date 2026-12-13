import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication
import pytest

from thz_sim_ui.pages.parameter_config_page import ParameterConfigPage
from thz_sim_ui.services.backend import BackendService


def test_three_modes_and_project_numeric_roundtrip():
    app = QApplication.instance() or QApplication([])
    page = ParameterConfigPage()
    assert [page.numeric_mode.itemText(i) for i in range(page.numeric_mode.count())] == ["浮点", "量化仿真", "定点"]
    page.set_all_parameters({"链路模式": "SISO-OFDM", "IQ补偿": "否",
                             "仿真数值模式": "定点", "定点字长": 18, "定点小数位": 14,
                             "范围统计": "启用", "_fixed_point": {"modules": {"ofdm.tx.ifft": {"arithmetic_level": "operation"}}}})
    exported = page.get_all_parameters()
    mapped = BackendService.map_ui_params_to_phy_params(exported)
    assert mapped["fixed_point"]["enable_fixed"]
    assert mapped["fixed_point"]["default_format"]["fractional_length"] == 14
    assert mapped["fixed_point"]["modules"]["ofdm.tx.ifft"]["arithmetic_level"] == "operation"
    assert mapped["fixed_point"]["modules"]["ofdm.rx.fft"]["arithmetic_level"] == "operation"
    assert mapped["range_analysis"]["enabled"]
    page.set_all_parameters({"链路模式": "SC"})
    assert page.numeric_mode.currentText() == "浮点"
    page.close()


def test_numeric_visibility_and_quantization_roundtrip():
    app = QApplication.instance() or QApplication([])
    page = ParameterConfigPage()
    editors = (page.fixed_word_length, page.fixed_fractional_length,
               page.fixed_rounding, page.fixed_saturation)
    for mode in ("定点", "浮点", "量化仿真"):
        page.numeric_mode.setCurrentText(mode)
        for editor in editors:
            assert editor.isHidden() == (mode == "浮点")
            assert page._numeric_form.labelForField(editor).isHidden() == (mode == "浮点")
        assert not page.range_statistics.isHidden()
    page.fixed_word_length.setValue(18)
    saved = page.get_all_parameters()
    page.set_all_parameters({"链路模式": "SC"})
    assert page.fixed_word_length.isHidden()
    page.set_all_parameters(saved)
    assert page.numeric_mode.currentText() == "量化仿真"
    assert not page.fixed_word_length.isHidden()
    assert page.fixed_word_length.value() == 18
    page.set_all_parameters({"fixed_point": {"enable_fixed": True}})
    assert page.numeric_mode.currentText() == "量化仿真"
    page.close()


def test_fractional_bits_follow_word_length():
    app = QApplication.instance() or QApplication([])
    page = ParameterConfigPage()
    page.fixed_word_length.setValue(8)
    assert page.fixed_fractional_length.value() <= 7
    page.close()


def test_integer_iq_mode_roundtrip():
    app = QApplication.instance() or QApplication([])
    page = ParameterConfigPage()
    page.set_all_parameters({"仿真数值模式": "定点", "链路模式": "SISO-OFDM", "IQ补偿": "是"})
    config = BackendService.map_ui_params_to_phy_params(page.get_all_parameters())["fixed_point"]
    assert config["modules"]["ofdm.rx.iq"]["arithmetic_level"] == "operation"
    page.close()


@pytest.mark.parametrize("link", ["SC", "SISO-OFDM", "MIMO-OFDM"])
def test_integer_modem_decoder_profile_survives_ui_roundtrip(link):
    app = QApplication.instance() or QApplication([])
    page = ParameterConfigPage()
    page.set_all_parameters({"仿真数值模式": "定点", "链路模式": link})
    saved = page.get_all_parameters()
    page.set_all_parameters(saved)
    modules = BackendService.map_ui_params_to_phy_params(page.get_all_parameters())["fixed_point"]["modules"]
    for module in ("tx.modulator", "rx.demodulator", "ldpc.decoder"):
        assert modules[module]["arithmetic_level"] == "operation"
    page.numeric_mode.setCurrentText("量化仿真")
    mapped = BackendService.map_ui_params_to_phy_params(page.get_all_parameters())
    assert all(value["arithmetic_level"] == "boundary" for value in mapped["fixed_point"]["modules"].values())
    page.close()

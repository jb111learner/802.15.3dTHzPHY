"""界面/项目数值配置的纯函数映射，不依赖 Qt。"""
from copy import deepcopy


COMMON_OPERATION_MODULES = ("tx.modulator", "rx.demodulator", "ldpc.decoder")

OPERATION_MODULES = {
    "ofdm": ("ofdm.tx.ifft", "ofdm.rx.fft", "ofdm.rx.channel_estimation", "ofdm.rx.equalizer",
             "sc.rx.coarse_sync", "sc.rx.fine_sync", "sc.rx.cfo", "rx.noise_estimator"),
    "sc-fde": ("sc.tx.pulse_shaping", "sc.rx.matched_filter", "sc.rx.coarse_sync",
               "sc.rx.fine_sync", "sc.rx.channel_estimation", "sc.rx.equalizer", "sc.rx.cfo", "rx.noise_estimator"),
    "mimo": ("mimo.tx.ifft", "mimo.rx.fft", "mimo.rx.channel_estimation", "mimo.rx.detector",
             "mimo.rx.synchronization", "mimo.rx.cfo", "mimo.rx.iq", "mimo.rx.layer_scale",
             "mimo.rx.noise_estimator"),
}
OPERATION_MODULES = {link: COMMON_OPERATION_MODULES + modules for link, modules in OPERATION_MODULES.items()}


def numeric_mode_from_config(config):
    """没有界面模式字段的旧配置按实际模块等级恢复。"""
    if not config.get("enable_fixed", False):
        return "浮点"
    from fixedpoint.config import FixedPointConfig
    parsed = FixedPointConfig.from_dict(config)
    return "定点" if any(parsed.module_config(name).arithmetic_level == "operation"
                         for name in parsed.modules) else "量化仿真"


def map_numeric_ui_parameters(ui_params, phy_params=None):
    keys = {"仿真数值模式", "定点字长", "定点小数位", "定点舍入", "定点饱和",
            "范围统计", "_fixed_point", "fixed_point", "range_analysis"}
    if not keys.intersection(ui_params):
        return {}
    from fixedpoint.config import FixedPointConfig
    config = deepcopy(ui_params.get("_fixed_point", ui_params.get("fixed_point", {})))
    if "仿真数值模式" in ui_params:
        mode = str(ui_params["仿真数值模式"])
        if mode not in {"浮点", "量化仿真", "定点"}:
            raise ValueError("仿真数值模式仅支持浮点、量化仿真或定点")
        config["enable_fixed"] = mode != "浮点"
        # 先验证并转换配置副本，保留各角色格式和模块选项。
        config = FixedPointConfig.from_dict(config).to_dict()
        modules = config["modules"]
        if mode == "量化仿真":
            for name in modules:
                modules[name]["arithmetic_level"] = "boundary"
        elif mode == "定点":
            phy = phy_params or {}
            link_ui = ui_params.get("链路模式", "")
            if phy.get("enable_mimo", ui_params.get("enable_mimo", False)) or link_ui == "MIMO-OFDM":
                link = "mimo"
            else:
                link = str(phy.get("link_mode", ui_params.get("link_mode", "ofdm"))).lower()
                link = {"SC": "sc-fde", "SISO-OFDM": "ofdm"}.get(link_ui, link)
            if link not in OPERATION_MODULES:
                raise ValueError("定点模式不支持此链路：" + link)
            iq_enabled = phy.get("enable_iq_compensation", ui_params.get("enable_iq_compensation", True))
            if "IQ补偿" in ui_params:
                iq_enabled = ui_params["IQ补偿"] == "是"
            from utils.PolarizedMIMO import SCHEMES
            frequency_polarized = link == "mimo" and phy.get("mimo_scheme", ui_params.get("mimo_scheme")) in SCHEMES
            selected_modules = ("tx.modulator", "ldpc.decoder") if frequency_polarized else OPERATION_MODULES[link]
            if frequency_polarized and str(phy.get("mimo_scheme",ui_params.get("mimo_scheme", ""))).endswith("soft_ldpc"):
                selected_modules += ("mimo.tx.polarized_precoder", "mimo.rx.polarized_detector")
                if phy.get("mimo_waveform_mode", False):
                    selected_modules += ("mimo.tx.ifft", "mimo.rx.fft", "mimo.rx.channel_estimation",
                                         "mimo.rx.synchronization", "mimo.rx.cfo", "mimo.rx.iq", "mimo.rx.noise_estimator")
            for name in selected_modules:
                modules.setdefault(name, {}).update(enabled=True, arithmetic_level="operation")
            if link == "ofdm" and iq_enabled:
                for name in ("ofdm.rx.iq", "rx.iq.blind", "rx.iq.configured"):
                    modules.setdefault(name, {}).update(enabled=True, arithmetic_level="operation")
    fmt = config.setdefault("default_format", {})
    for ui_key, field in (("定点字长", "word_length"), ("定点小数位", "fractional_length")):
        if ui_key in ui_params:
            fmt[field] = int(ui_params[ui_key])
    if "定点舍入" in ui_params:
        fmt["rounding"] = str(ui_params["定点舍入"])
    if "定点饱和" in ui_params:
        fmt["saturation"] = str(ui_params["定点饱和"]) == "启用"
    FixedPointConfig.from_dict(config)
    result = {"fixed_point": config}
    if "range_analysis" in ui_params:
        result["range_analysis"] = deepcopy(ui_params["range_analysis"])
    if "范围统计" in ui_params:
        result.setdefault("range_analysis", {})["enabled"] = str(ui_params["范围统计"]) == "启用"
    return result

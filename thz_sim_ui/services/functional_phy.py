"""Shared PHY construction for functional precision, rate and BER tests."""
from __future__ import annotations

import math
import numpy as np

MODULATIONS = {"QPSK": 2, "16QAM": 4, "64QAM": 6, "256QAM": 8}
PRECISION_MODES = ("SC", "SISO-OFDM", "2X2MIMO-OFDM", "4X4MIMO-OFDM（预编码）")
FIXED_FORMATS = (("16/12", 16, 12), ("20/16", 20, 16), ("24/18（高精度）", 24, 18))


def numeric_config(params, numeric_mode="浮点", word_length=24, fractional_length=18):
    from simulation.fixedpoint_config_bridge import map_numeric_ui_parameters
    from fixedpoint.config import FixedPointConfig
    if numeric_mode not in {"浮点", "定点"}:
        raise ValueError("数值模式仅支持浮点 / 定点")
    cfg = map_numeric_ui_parameters({"仿真数值模式": "定点", "定点字长": int(word_length),
                                    "定点小数位": int(fractional_length)}, params._params)["fixed_point"]
    if (int(word_length), int(fractional_length)) == (24, 18):
        for name, module in cfg["modules"].items():
            if not name.startswith("ldpc"):
                module["formats"] = dict(matrix=dict(word_length=40, fractional_length=24),
                    coefficient=dict(word_length=28, fractional_length=24), state=dict(word_length=32, fractional_length=22),
                    noise=dict(word_length=40, fractional_length=32))
        if "mimo.rx.polarized_detector" in cfg["modules"]:
            cfg["modules"]["mimo.rx.polarized_detector"]["formats"].update(
                search=dict(word_length=24, fractional_length=18), output=dict(word_length=40, fractional_length=20))
        cfg["modules"]["ldpc.llr"] = dict(output_format=dict(word_length=12, fractional_length=5))
        cfg["modules"]["ldpc.decoder"]["formats"] = {
            k: dict(word_length=24 if k in {"posterior", "accumulator", "output"} else 12, fractional_length=5)
            for k in ("input", "message", "posterior", "accumulator", "output")}
        cfg["modules"]["ldpc.decoder"]["formats"]["coefficient"] = dict(word_length=28, fractional_length=24)
    cfg["enable_fixed"] = numeric_mode == "定点"
    FixedPointConfig.from_dict(cfg)
    return cfg


def mimo_params(mimo_configuration="2x2", overload_precoding=False, modulation="256QAM",
                bandwidth_ghz=60., code_type="LDPC", ldpc_rate="11/15", polarization="single",
                nfft=1024, symbols=None, seed=7):
    from params.PHYParams import PHYParams
    from transmitter.DataProcesser import BitStreamProcessor
    from utils.PolarizedMIMO import preset
    size = str(mimo_configuration).lower().replace("×", "x").replace("mimo", "")
    if size not in {"2x2", "4x4"}:
        raise ValueError("MIMO 配置仅支持 2x2 / 4x4")
    if overload_precoding and size != "4x4":
        raise ValueError("2x2 为双流单极化空间复用，不支持过载预编码")
    if polarization not in {"single", "dual"}:
        raise ValueError("物理结构仅支持 single / dual")
    if not math.isfinite(float(bandwidth_ghz)) or float(bandwidth_ghz) <= 0:
        raise ValueError("带宽必须为有限正数")
    mod, code = str(modulation).upper(), str(code_type).upper()
    if mod not in MODULATIONS or code not in {"NONE", "LDPC", "RS"}:
        raise ValueError("不支持的调制或编码配置")
    if overload_precoding and (mod != "256QAM" or code != "LDPC" or ldpc_rate != "14/15"):
        raise ValueError("六流过载软检测需要 256QAM + LDPC(1440,1344) 14/15")
    p = PHYParams()
    if overload_precoding:
        values = preset(("dualpol" if polarization == "dual" else "singlepol")+"_6stream_soft_ldpc")
        values.update(mimo_waveform_mode=True, subframe_ofdm_num=int(symbols or 30))
    else:
        ports = 2 if size == "2x2" else 4
        values = dict(enable_mimo=True, link_mode="ofdm", num_tx=ports, num_rx=ports,
            num_spatial_streams=ports, mimo_scheme="spatial_multiplexing", mimo_waveform_mode=False,
            mimo_detector="mmse", mimo_channel_model="identity", subframe_ofdm_num=int(symbols or 180))
    values.update(NCBPS=MODULATIONS[mod], code_type=code, ldpc_matrix_type="ieee802153d_1440",
        ldpc_standard_rate=ldpc_rate, rs_nsym=4, rs_c_exp=4, rs_packet_size=11,
        subwave_num=int(nfft), gi_length=max(1, int(nfft)//16), pilot_block_indexes=[],
        sample_rate=float(bandwidth_ghz)*1e9, bandwidth=float(bandwidth_ghz)*1e9,
        oversampling=1,
        mimo_csi_mode="estimated", mimo_num_taps=1, random_seed=int(seed), seed_strategy="固定种子",
        data_source="PRBS", duration=None, sample_length=1, scramble=False, ldpc_fast_decode=True,
        enable_awgn=True, enable_multipath=False, enable_cfo=False, enable_cfo_compensation=False,
        enable_iq_imbalance=False, enable_iq_compensation=False, enable_phase_noise=False, enable_pa=False)
    p.update(**values)
    frame_bits = BitStreamProcessor(p).frame_bit_num
    if frame_bits % int(p.get("NCBPS")):
        raise ValueError("帧信息比特数必须与调制位数对齐")
    p.update(sample_length=frame_bits//int(p.get("NCBPS")))
    return p


def run_numeric_link(params, collect_precision_stages=False):
    """Reuse the platform link, valid-bit counting and fixed-point coverage report."""
    from simulation.fixedpoint_comparison import ComparisonStimulus, _run_link
    observer = None
    if collect_precision_stages:
        from thz_sim_ui.services.precision_table import precision_context
        observer = precision_context(params)
        params._fixed_context = observer
    seed = int(params.get("random_seed", 2026))
    state = np.random.get_state()
    try:
        np.random.seed(seed % 2**32)
        result = _run_link(params, ComparisonStimulus(seed), bool(params.get("fixed_point", {}).get("enable_fixed")))
        if observer is not None:
            result["precision_stages"] = observer.precision_stages
        return result
    finally:
        np.random.set_state(state)

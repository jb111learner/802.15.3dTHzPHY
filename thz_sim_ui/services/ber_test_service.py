"""功能测试页的全链路 BER 扫描服务。"""
from __future__ import annotations

import io
import csv
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path
from statistics import NormalDist
from typing import Callable, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np


TARGET_BER = 1e-6
CONFIDENCE = 0.95
VERIFICATION_BITS = math.ceil(-math.log(1.0 - CONFIDENCE) / TARGET_BER)

# 顺序与需求保持一致。界面沿用项目的 (k,n) 标法。
BER_CONFIGS = (
    {"key": "64qam_ofdm", "label": "64QAM OFDM LDPC(1056,1440)", "mode": "ofdm", "ncbps": 6, "code_type": "LDPC",
     "snr_values": tuple(range(14, 21))},
    {"key": "16qam_ofdm", "label": "16QAM OFDM LDPC(1056,1440)", "mode": "ofdm", "ncbps": 4, "code_type": "LDPC",
     "snr_values": tuple(range(9, 15))},
    {"key": "64qam_sc", "label": "64QAM SC LDPC(1056,1440)", "mode": "sc-fde", "ncbps": 6, "code_type": "LDPC",
     "snr_values": tuple(range(12, 19))},
    {"key": "16qam_sc", "label": "16QAM SC LDPC(1056,1440)", "mode": "sc-fde", "ncbps": 4, "code_type": "LDPC",
     "snr_values": tuple(range(8, 14))},
    {"key": "64qam_ofdm_rs", "label": "64QAM OFDM RS(11,15)", "mode": "ofdm", "ncbps": 6, "code_type": "RS",
     "rs_nsym": 4, "rs_c_exp": 4, "rs_packet_size": 11,
     "snr_values": tuple(range(19, 27))},
    {"key": "64qam_sc_rs", "label": "64QAM SC RS(192,255)", "mode": "sc-fde", "ncbps": 6, "code_type": "RS",
     "rs_nsym": 63, "rs_c_exp": 8, "rs_packet_size": 192,
     "snr_values": tuple(range(16, 23))},
)

# 单次扫描所选链路，包含原有配置和两种1Tbps六流配置。
# 全部SNR点均运行；质量采样门限只控制每点数据量，不提前结束整个扫描。
BER_CONFIG_OPTIONS = (
    {"key": "64qam_ofdm", "label": "64QAM OFDM LDPC(1056,1440)", "mode": "ofdm",
     "ncbps": 6, "code_type": "LDPC", "snr_default": (14.0, 20.0, 1.0)},
    {"key": "16qam_ofdm", "label": "16QAM OFDM LDPC(1056,1440)", "mode": "ofdm",
     "ncbps": 4, "code_type": "LDPC", "snr_default": (9.0, 14.0, 1.0)},
    {"key": "64qam_sc", "label": "64QAM SC LDPC(1056,1440)", "mode": "sc-fde",
     "ncbps": 6, "code_type": "LDPC", "snr_default": (12.0, 18.0, 1.0)},
    {"key": "16qam_sc", "label": "16QAM SC LDPC(1056,1440)", "mode": "sc-fde",
     "ncbps": 4, "code_type": "LDPC", "snr_default": (8.0, 13.0, 1.0)},
    {"key": "64qam_ofdm_rs", "label": "64QAM OFDM RS(11,15)", "mode": "ofdm",
     "ncbps": 6, "code_type": "RS", "rs_nsym": 4, "rs_c_exp": 4,
     "rs_packet_size": 11, "snr_default": (20.0, 26.0, 1.0)},
    {"key": "64qam_sc_rs", "label": "64QAM SC RS(192,255)", "mode": "sc-fde",
     "ncbps": 6, "code_type": "RS", "rs_nsym": 63, "rs_c_exp": 8,
     "rs_packet_size": 192, "snr_default": (16.0, 22.0, 1.0)},
    {"key": "tbps05", "label": "256QAM MIMO OFDM LDPC（0.5Tbps）",
     "single": "256QAM_MIMO_OFDM_AWGN_LDPC", "keep_channel": True,
     "snr_default": (30.0, 34.0, 1.0)},
    {"key": "tbps1_dualpol", "label": "256QAM_双极化六流_LDPC(1344,1440)_1Tbps",
     "mimo_scheme": "dualpol_6stream_soft_ldpc", "mode": "ofdm", "ncbps": 8,
     "code_type": "LDPC", "quality_sampling": True, "snr_default": (44.0, 56.0, 2.0)},
    {"key": "tbps1_singlepol", "label": "256QAM_单极化六流_LDPC(1344,1440)_1Tbps",
     "mimo_scheme": "singlepol_6stream_soft_ldpc", "mode": "ofdm", "ncbps": 8,
     "code_type": "LDPC", "quality_sampling": True, "snr_default": (44.0, 56.0, 2.0)},
)

_PROJECTS_ROOT = Path(__file__).resolve().parents[2] / "projects"

# 0.5Tbps 配置的 MIMO 信道口径：实测确定性回放。逐试次原样回放实测 2×2 CIR，
# 使各 SNR 点只对噪声做统计平均；pdp_rayleigh 会在每次试次间引入额外的
# 信道随机实现，不利于定点 BER 评估。
BER_MEASURED_CHANNEL_MODE = "deterministic"


def _apply_ber_channel_policy(config: dict) -> dict:
    """按 BER 测试口径修正保留工程信道的链路：实测信道固定为确定性回放。"""
    channel = config.get("_channel_params")
    if isinstance(channel, dict) and channel.get("enable_multipath") \
            and str(channel.get("multipath_source", "")).lower() == "measured":
        channel["measured_channel_mode"] = BER_MEASURED_CHANNEL_MODE
    return config


def get_ber_option(option_key: str) -> dict:
    """按 key 返回误码率测试配置选择项。"""
    for option in BER_CONFIG_OPTIONS:
        if option["key"] == str(option_key):
            return option
    raise ValueError(f"未知误码率测试配置：{option_key}")


def load_ber_project_config(project_name: str) -> dict:
    """加载 single 工程的 config.json。"""
    path = _PROJECTS_ROOT / "single" / str(project_name) / "config.json"
    if not path.exists():
        raise FileNotFoundError(f"关联工程配置不存在：{path}")
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def ber_option_snr_default(option_key: str) -> tuple:
    """返回配置选择项的默认 SNR 扫描范围 (min, max, step)。"""
    return tuple(get_ber_option(option_key)["snr_default"])


def ber_option_link_text(option_key: str) -> str:
    """返回配置选择项的链路配置说明文本（界面「链路配置显示」用）。"""
    option = get_ber_option(option_key)
    if str(option_key).startswith("tbps1_"):
        p = build_ber_params(option, 56., 2026)
        # Frame metadata determines the exact duration without running RX.
        bits = int(p.get("sample_length"))*8
        samples = 2*int(p.get("mimo_guard_samples", 32))+(2+4+30)*(64+4)
        rate = bits*float(p.get("sample_rate"))/samples
        geometry = "2空间位置×双极化，4物理端口" if option_key.endswith("dualpol") else "4空间位置×单极化，4物理端口"
        return (f"链路配置：{option['label']}\n  物理结构：{geometry}；过载预编码承载6流\n"
            f"  256QAM，平台LDPC(1440,1344) 14/15，FFT64、CP4、每帧30个数据符号\n"
            f"  带宽/采样率30GHz；完整同步、训练LS、六流联合软检测；固定LOS + AWGN\n"
            f"  实际帧信息率约 {rate/1e12:.4f} Tbps（含尾保护），每次独立试验 {bits:,} 信息比特\n"
            "  默认7个SNR点：44～56dB，步进2dB；尾部最多1亿比特，零误码至少4000万比特。")
    if option_key == "tbps05":
        config = _apply_ber_channel_policy(load_ber_project_config(option["single"]))
        channel_cfg = config.get("_channel_params") or {}
        lines = [f"[配置] {config.get('工程名称', '-')}"]
        lines.append(
            f"  链路模式：{config.get('链路模式', '-')}"
            f"    带宽：{config.get('带宽', '-')} GHz"
            f"    载频：{config.get('载频', '-')} GHz")
        lines.append(
            f"  数据源：{config.get('数据源配置', '-')}"
            f"    调制方式：{config.get('调制方式', '-')}"
            f"    信道编码：{config.get('信道编码类型', '-')}")
        lines.append(
            f"  CP长度：{config.get('CP长度', '-')}"
            f"    OFDM子载波数：{config.get('OFDM子载波数', '-')}"
            f"    单帧OFDM符号数：{config.get('单帧OFDM符号数', '-')}")
        lines.append(
            f"  采样率：{config.get('采样率', '-')} Msps"
            f"    时长：{config.get('时长', '-')} ms"
            f"    信道估计与均衡：{config.get('信道估计与均衡', '-')}")
        lines.append(
            f"  信道：{channel_cfg.get('multipath_source', '-')} 实测 PDP"
            f"（{channel_cfg.get('measured_channel_mode', '-')} / "
            f"{channel_cfg.get('measured_channel_scenario', '-')}）+ AWGN")
        lines.append(
            f"  默认 SNR 扫描范围：{option['snr_default'][0]:.0f}～"
            f"{option['snr_default'][1]:.0f} dB，步进 {option['snr_default'][2]:.0f} dB")
        return "\n".join(lines)
    code_text = ("LDPC(1056,1440)，码率 11/15" if option.get("code_type") == "LDPC"
                 else f"RS({option['rs_packet_size']},{option['rs_packet_size'] + option['rs_nsym']})，硬译码")
    mode_text = ("OFDM，512 子载波，CP 32，导频 [0, 16, 32]"
                 if option["mode"] == "ofdm"
                 else "SC-FDE，子帧 480 × 51，CP 32")
    return (
        f"链路配置：{option['label']}\n"
        f"  链路模式：{mode_text}\n"
        f"  信道编码：{code_text}\n"
        f"  信道：仅 AWGN（BER 扫描口径）\n"
        f"  默认 SNR 扫描范围：{option['snr_default'][0]:.0f}～"
        f"{option['snr_default'][1]:.0f} dB，步进 {option['snr_default'][2]:.0f} dB"
    )


def map_ber_project_config(config: dict, keep_channel: bool = False) -> dict:
    """把工程 config.json 映射为 PHYParams 键值。

    keep_channel=False 时信道段统一替换为仅 AWGN（对比方式口径）；
    keep_channel=True 时保留工程原信道设置（如 0.5Tbps 的实测确定性回放）。
    """
    from thz_sim_ui.services.backend import BackendService

    normalized = dict(config)
    if not keep_channel:
        normalized["_channel_params"] = {
            "enable_awgn": True, "SNRdB": 42.0,
            "noise_temperature": None, "noise_figure_db": None,
            "enable_multipath": False, "multipath_source": "simulated",
            "enable_cfo": False, "ppm": 1.0,
            "enable_phase_noise": False, "enable_iq_imbalance": False,
            "enable_pa": False,
        }
    else:
        normalized["_channel_params"] = dict(normalized.get("_channel_params") or {})
        _apply_ber_channel_policy(normalized)
    return BackendService.map_ui_params_to_phy_params(normalized)


def _scan_snr_values(snr_min: float, snr_max: float, snr_step: float) -> tuple:
    """按扫描范围生成 SNR 点序列。"""
    snr_min, snr_max, snr_step = float(snr_min), float(snr_max), float(snr_step)
    if snr_step <= 0:
        raise ValueError("SNR 步长必须大于 0")
    if snr_max < snr_min:
        raise ValueError("SNR 最大值不能小于最小值")
    values = [round(v, 4) for v in
              np.arange(snr_min, snr_max + snr_step / 2.0, snr_step)]
    if not values:
        raise ValueError("SNR 扫描范围内至少需要一个扫描点")
    return tuple(values)


def build_ber_option_config(option_key: str, snr_min: float, snr_max: float,
                            snr_step: float) -> dict:
    """按配置选择项与 SNR 扫描范围构造单条链路的扫描配置。"""
    option = get_ber_option(option_key)
    config = {key: value for key, value in option.items()
              if key not in ("snr_default", "single", "keep_channel")}
    config["snr_values"] = _scan_snr_values(snr_min, snr_max, snr_step)
    if option_key == "tbps05":
        project = _apply_ber_channel_policy(load_ber_project_config(option["single"]))
        config["mapped"] = map_ber_project_config(project, keep_channel=True)
        config["keep_channel"] = True
    return config


def required_zero_error_bits(target_ber: float = TARGET_BER,
                             confidence: float = CONFIDENCE) -> int:
    """零误码时使单侧置信上限不超过目标 BER 所需的样本数。"""
    if not 0.0 < float(target_ber) < 1.0:
        raise ValueError("目标 BER 必须位于 (0, 1) 内")
    if not 0.0 < float(confidence) < 1.0:
        raise ValueError("置信度必须位于 (0, 1) 内")
    return math.ceil(-math.log(1.0 - float(confidence)) / float(target_ber))


def one_sided_ber_upper(errors: int, bits: int,
                        confidence: float = CONFIDENCE) -> float:
    """计算 BER 单侧上限；零误码用精确式，非零误码用 Wilson 上限。"""
    errors, bits = int(errors), int(bits)
    if bits <= 0 or errors < 0 or errors > bits:
        return float("nan")
    if errors == 0:
        return -math.log(1.0 - float(confidence)) / bits
    p = errors / bits
    z = NormalDist().inv_cdf(float(confidence))
    z2 = z * z
    centre = p + z2 / (2.0 * bits)
    radius = z * math.sqrt(p * (1.0 - p) / bits + z2 / (4.0 * bits * bits))
    return min(1.0, (centre + radius) / (1.0 + z2 / bits))


def _build_ber_base_params(config: dict, snr_db: float, seed: int):
    """构造一条无额外损伤的 AWGN 链路。

    工程方式（含 mapped 字段）：以 batch/single 工程的 config.json 映射结果
    为基础，仅叠加 AWGN 与扫描 SNR；旧六模式（mode/ncbps/code_type 字段）
    保持原有构造逻辑。
    """
    from params.PHYParams import PHYParams

    params = PHYParams()
    mapped = config.get("mapped")
    if mapped:
        valid_keys = set(params._params) | PHYParams._LEGACY_MULTIPATH_KEYS
        params._params.update({
            key: value for key, value in mapped.items()
            if value is not None and key in valid_keys
        })
        keep_channel = bool(config.get("keep_channel", False))
        overrides = dict(
            data_source="PRBS", sample_length=None,
            random_seed=int(seed), seed_strategy="固定种子",
            SNRdB=float(snr_db),
            enable_awgn=True, enable_phase_noise=False,
            enable_cfo=False, enable_cfo_compensation=False,
            enable_iq_imbalance=False, enable_iq_compensation=False,
            enable_pa=False, enable_channel_equalization=True,
        )
        if not keep_channel:
            # 仅 AWGN 口径：关闭多径；MIMO 使用恒等信道；固定短时长保证
            # 每次试次仅组装一帧，进度粒度细且可随时停止（与旧六模式的
            # 扫描口径一致）。
            overrides["enable_multipath"] = False
            overrides["duration"] = 1e-7
        # keep_channel（0.5Tbps 方式）：duration 沿用工程配置的时长
        # （256QAM_MIMO_OFDM_AWGN_LDPC 为 0.04 ms），每次试次的数据量
        # 与单方案运行一致。
        params.update(**overrides)
        if params.get("enable_mimo") and not keep_channel:
            params.update(mimo_channel_model="identity")
        return params

    code_type = str(config.get("code_type", "LDPC")).upper()
    coding = ({
        "code_type": "RS", "rs_nsym": int(config["rs_nsym"]),
        "rs_c_exp": int(config["rs_c_exp"]),
        "rs_packet_size": int(config["rs_packet_size"]), "decode_mode": "hard",
    } if code_type == "RS" else {
        "code_type": "LDPC", "ldpc_matrix_type": "ieee802153d_1440",
        "ldpc_standard_rate": "11/15", "ldpc_n": 1440, "ldpc_k": 1056,
    })
    params.update(
        data_source="PRBS", duration=1e-7, sample_length=None,
        random_seed=int(seed), seed_strategy="固定种子",
        link_mode=config["mode"], NCBPS=int(config["ncbps"]), MCS=1,
        SNRdB=float(snr_db),
        enable_awgn=True, enable_multipath=False, enable_phase_noise=False,
        enable_cfo=False, enable_cfo_compensation=False,
        enable_iq_imbalance=False, enable_iq_compensation=False,
        enable_pa=False, enable_channel_equalization=True, **coding,
    )
    return params


def build_ber_params(config: dict, snr_db: float, seed: int):
    from thz_sim_ui.services.functional_phy import mimo_params, numeric_config
    if str(config.get("key", "")).startswith("tbps1_"):
        p = mimo_params("4x4", True, bandwidth_ghz=30., ldpc_rate="14/15",
            polarization="dual" if config["mimo_scheme"].startswith("dualpol") else "single",
            nfft=64, symbols=30, seed=seed)
        p.update(SNRdB=float(snr_db))
    else:
        p = _build_ber_base_params(config, snr_db, seed)
    if "numeric_mode" in config:
        p.update(fixed_point=numeric_config(p, config["numeric_mode"], config.get("word_length", 24),
                                            config.get("fractional_length", 18)))
    return p


def run_ber_frame(config: dict, snr_db: float, seed: int) -> dict:
    """运行一个独立全链路帧并返回可累计统计量。"""
    from thz_sim_ui.services.functional_phy import run_numeric_link
    params = build_ber_params(config, snr_db, seed)
    started = time.perf_counter()
    import contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        link = run_numeric_link(params)
    counts = link["metrics"]
    bits, errors = counts["bits"], counts["bit_errors"]
    sample_rate = float(params.get("sample_rate"))*(1 if params.get("enable_mimo") else float(params.get("oversampling", 1)))
    waveform_duration = np.asarray(link["stages"]["tx.waveform"]).shape[-1]/sample_rate
    raw_rate = bits / waveform_duration if waveform_duration > 0 else float("nan")
    bandwidth = float(params.get("bandwidth") or 0.0)
    spectral_efficiency = raw_rate / bandwidth if bandwidth > 0 else float("nan")
    ebn0 = (float(snr_db) - 10.0 * math.log10(spectral_efficiency)
            if spectral_efficiency > 0 else float("nan"))
    return {
        "bits": bits, "errors": errors, "elapsed_seconds": time.perf_counter() - started,
        "waveform_duration_seconds": waveform_duration, "EbN0_dB": ebn0,
        "frame_errors": counts["frame_errors"], "frames": counts["frames"],
        "missing_bits": counts["missing_bits"], "extra_bits": counts["extra_bits"],
        "information_rate_bps": raw_rate,
        "_arrays": link["stages"], "_params": params._params.copy(), "_coverage": link["report"]["coverage"],
        "overflow_counts": {k: v["overflow_count"] for k, v in link["report"]["diagnostics"].items() if v["overflow_count"]},
    }


def _point(config: dict, snr_db: float, base_seed: int,
           stop: Callable[[int, int, int, int], bool],
           progress_callback: Optional[Callable[[dict], None]],
           should_cancel: Optional[Callable[[], bool]], config_index: int,
           phase: str,
           frame_runner: Callable[[dict, float, int], dict], trial_callback=None) -> tuple[dict, bool]:
    """在单个 SNR 点按停止条件逐试次累计实测统计量，返回点数据与取消标志。"""
    total_bits = total_errors = runs = error_frames = 0
    elapsed = 0.0
    ebn0_values: List[float] = []
    while stop(total_bits, total_errors, runs, error_frames):
        if should_cancel is not None and should_cancel():
            break
        trial_seed = int(base_seed) + config_index * 1_000_000 + int(round(snr_db * 1000)) * 100 + runs
        trial = frame_runner(config, snr_db, trial_seed)
        if int(trial["bits"]) <= 0 or not 0 <= int(trial["errors"]) <= int(trial["bits"]):
            raise ValueError("链路试验必须返回有效的比特数与误码计数")
        total_bits += int(trial["bits"])
        total_errors += int(trial["errors"])
        error_frames += int(trial.get("frame_errors", int(trial["errors"] > 0)))
        if trial_callback is not None:
            trial_callback(snr_db, runs, trial_seed, trial)
        elapsed += float(trial.get("elapsed_seconds", 0.0))
        ebn0_values.append(float(trial.get("EbN0_dB", float("nan"))))
        runs += 1
        if progress_callback is not None:
            progress_callback({
                "config_index": config_index, "config_label": config["label"],
                "total_configs": int(config.get("_total_configs", 1)),
                "phase": phase, "snr_db": float(snr_db), "total_bits": total_bits,
                "total_errors": total_errors, "independent_runs": runs,
                "error_frames": error_frames,
                "point_index": int(config.get("_point_index", 0)),
                "point_count": int(config.get("_point_count", 1)),
                "point_max_bits": int(config.get("_point_max_bits", 1)),
            })
    cancelled = should_cancel is not None and should_cancel()
    ber = total_errors / total_bits if total_bits else float("nan")
    return ({
        "SNRdB": float(snr_db),
        "EbN0_dB": float(np.nanmean(ebn0_values)) if ebn0_values else float("nan"),
        "BER": ber, "total_bits": total_bits,
        "total_errors": total_errors, "independent_runs": runs,
        "error_frames": error_frames,
        "elapsed_seconds": elapsed, "phase": phase,
        "_ebn0_values": ebn0_values,
    }, cancelled)


def _serializable_results(results: list[dict]) -> list[dict]:
    clean = []
    for config in results:
        item = {key: value for key, value in config.items() if key != "points"}
        item["points"] = [
            {key: value for key, value in point.items() if not key.startswith("_")}
            for point in config.get("points", [])
        ]
        clean.append(item)
    return clean


def _write_checkpoint(path: Path, document: dict) -> None:
    from simulation.fixedpoint_report import _json_value
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(_json_value(document), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _plot_results(results: list[dict], target_ber: float,
                  x_key: str = "SNRdB",
                  xlabel: str = "SNR (dB)",
                  title: Optional[str] = None) -> tuple[bytes, object]:
    plt.rcParams.update({
        "font.sans-serif": ["SimHei", "DejaVu Sans", "Arial Unicode MS"],
        "axes.unicode_minus": False, "axes.linewidth": 0.8,
        "xtick.direction": "in", "ytick.direction": "in",
        "grid.alpha": 0.25, "grid.linestyle": "--", "grid.linewidth": 0.4,
    })
    fig, ax = plt.subplots(figsize=(8.4, 5.5))
    colors = ["#2C68B4", "#D95F02", "#3A9D3A", "#9467BD", "#00A6A6", "#8C6B4F"]
    markers = ["o", "s", "^", "D", "P", "X"]
    zero_level = float(target_ber) * 0.15  # 0 误码点空心圆所在高度
    zero_label_used = False
    for result, color, marker in zip(results, colors, markers):
        points = sorted(result.get("points", []),
                        key=lambda value: float(value.get(x_key, float("nan"))))
        if not points:
            continue
        x = np.asarray([point[x_key] for point in points], dtype=float)
        # 每个点绘制其实测 BER；0 误码点不连线，在曲线下方直接标注「无误码」。
        y = np.asarray([
            point["BER"] if point["total_errors"] else np.nan
            for point in points
        ], dtype=float)
        ax.semilogy(x, y, color=color, marker=marker, lw=1.4, ms=5.5,
                    label=comparison_title([result["label"]]))
        zero = np.asarray([point["total_errors"] == 0 for point in points])
        if np.any(zero):
            ax.semilogy(x[zero], np.full(int(zero.sum()), zero_level),
                        linestyle="none", marker=marker, fillstyle="full",
                        color=color, ms=6,
                        label="无误码点" if not zero_label_used else None)
            zero_label_used = True
            for x_value in x[zero]:
                ax.annotate("无误码", (x_value, zero_level),
                            xytext=(0, 10), textcoords="offset points",
                            ha="center", va="bottom", fontsize=7, color=color)
    ax.axhline(target_ber, color="#E5484D", ls="--", lw=1.2,
               label=f"目标 BER = {target_ber:.0e}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("BER")
    if title is None:
        title = comparison_title([item.get("label") for item in results])
    ax.set_title(title)
    ax.grid(True, which="both")
    ax.set_ylim(zero_level / 1.5, 0.5)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0e}"))
    ax.legend(fontsize=8, ncol=2)
    ax.text(0.01, 0.018, "注：无误码点以「无误码」标注，不参与连线",
            transform=ax.transAxes, fontsize=8, color="#596579")
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=300, bbox_inches="tight", facecolor="white")
    return buffer.getvalue(), fig


def comparison_title(labels) -> str:
    """从结果标签推导「对比的量」标题。

    单链路直接使用链路标签；多链路先去掉标签中的编码维度括号（如
    (1056,1440)、(11,15)），再按下划线分段取公共前后缀，把各标签独有的
    中间差异段按「(A vs B)」拼接，例如 64QAM_LDPC_(OFDM vs SC)、
    (64QAM vs 16QAM)_LDPC_OFDM、64QAM_(LDPC vs RS)_OFDM。
    标签中的 AWGN 字样一律剔除：0.5Tbps 方式实际使用实测确定性回放信道，
    工程名残留的 AWGN 会误导图题（如 256QAM_MIMO_OFDM_LDPC）。
    """
    import re

    labels = [str(label).strip() for label in labels if str(label).strip()]
    if not labels:
        return "全链路 BER 曲线"
    parts = [
        [part for part in re.sub(r"\([^()]*\)", "", label).split("_")
         if part.upper() != "AWGN"]
        for label in labels
    ]
    parts = [part for part in parts if part]
    if not parts:
        return "全链路 BER 曲线"
    if len(parts) == 1:
        return "_".join(parts[0])

    prefix: List[str] = []
    for group in zip(*parts):
        if len(set(group)) == 1:
            prefix.append(group[0])
        else:
            break
    suffix: List[str] = []
    for group in zip(*(part[len(prefix):][::-1] for part in parts)):
        if len(set(group)) == 1:
            suffix.append(group[0])
        else:
            break
    suffix.reverse()

    diffs = []
    for part in parts:
        middle = part[len(prefix):]
        middle = middle[:-len(suffix)] if suffix else middle
        diffs.append("_".join(middle))
    if not any(diffs):
        return "多链路 BER 曲线对比"
    pieces = []
    if prefix:
        pieces.append("_".join(prefix))
    pieces.append("(" + " vs ".join(diffs) + ")")
    if suffix:
        pieces.append("_".join(suffix))
    return "_".join(pieces)


def generate_saved_curves(result_json_path) -> List[str]:
    """根据已保存的 ber_results.json 重画两幅 BER 曲线并保存 PNG。

    输出到 JSON 同目录下的 ber_curves.png（SNR 横轴）与
    ber_curves_ebn0.png（Eb/N0 横轴）；两图标题统一为对比的量
    （由各链路标签推导），纵轴统一为 BER。返回输出文件路径列表。
    """
    path = Path(result_json_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    results = document.get("results") or []
    target_ber = float(document.get("target_BER", TARGET_BER))
    outputs = []
    for name, x_key, xlabel in (
        ("ber_curves.png", "SNRdB", "SNR (dB)"),
        ("ber_curves_ebn0.png", "EbN0_dB", "Eb/N0 (dB)"),
    ):
        _, figure = _plot_results(results, target_ber,
                                  x_key=x_key, xlabel=xlabel)
        output = path.with_name(name)
        figure.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(figure)
        outputs.append(str(output))
    return outputs


def run_ber_test(random_seed: int = 2026, quick_max_bits: Optional[int] = None,
                 quick_min_errors: Optional[int] = None, target_ber: float = TARGET_BER,
                 output_root: Optional[str] = None,
                 save_artifacts: bool = True,
                 progress_callback: Optional[Callable[[dict], None]] = None,
                 should_cancel: Optional[Callable[[], bool]] = None,
                 config: Optional[dict] = None,
                 config_key: Optional[str] = None,
                 snr_min: Optional[float] = None,
                 snr_max: Optional[float] = None,
                 snr_step: Optional[float] = None,
                 numeric_mode: str = "浮点", word_length: int = 24, fractional_length: int = 18,
                 min_point_bits: Optional[int] = None, min_point_runs: Optional[int] = None,
                 min_error_frames: Optional[int] = None, zero_error_bits: Optional[int] = None,
                 frame_runner: Callable[[dict, float, int], dict] = run_ber_frame) -> dict:
    """按所选配置严格扫描全部 SNR 点。

    质量采样同时限制比特数、独立试验数和出错帧数，深尾部受最大比特数约束。
    零误码单独累计，不伪造为非零BER，也不连线。每次运行一条链路配置，
    保存逐次统计和代表性阶段数组，产出SNR与Eb/N0两张现有格式的曲线图。
    """
    if config is None:
        option = get_ber_option(config_key or "64qam_ofdm")
        config = build_ber_option_config(
            option["key"],
            float(option["snr_default"][0] if snr_min is None else snr_min),
            float(option["snr_default"][1] if snr_max is None else snr_max),
            float(option["snr_default"][2] if snr_step is None else snr_step))
    config = dict(config)
    if numeric_mode not in {"浮点", "定点"}:
        raise ValueError("数值模式仅支持浮点 / 定点")
    config.update(numeric_mode=numeric_mode, word_length=int(word_length), fractional_length=int(fractional_length))
    quality = bool(config.get("quality_sampling")) or any(v is not None for v in
        (min_point_bits, min_point_runs, min_error_frames, zero_error_bits))
    tbps = str(config.get("key", "")).startswith("tbps1_")
    quick_max_bits = int(quick_max_bits if quick_max_bits is not None else 100000000 if tbps else 40000000 if quality else 300000)
    quick_min_errors = int(quick_min_errors if quick_min_errors is not None else 500 if quality else 100)
    min_point_bits = int(min_point_bits if min_point_bits is not None else 1000000 if quality else 0)
    min_point_runs = int(min_point_runs if min_point_runs is not None else 20 if quality else 1)
    min_error_frames = int(min_error_frames if min_error_frames is not None else 20 if quality else 0)
    zero_error_bits = int(zero_error_bits if zero_error_bits is not None else 40000000 if tbps else 10000000 if quality else quick_max_bits)
    if quick_max_bits <= 0 or quick_min_errors <= 0 or min_point_runs < 1 or min_error_frames < 0 or min_point_bits < 0:
        raise ValueError("采样门限无效")
    if quality and not (0 < zero_error_bits <= quick_max_bits and min_point_bits <= quick_max_bits):
        raise ValueError("最少比特数、零误码比特数不能超过每点最大比特数")
    if not 0 < float(target_ber) < 1:
        raise ValueError("目标 BER 必须位于 (0,1)")
    config["label"] += "_"+numeric_mode+(f"W{word_length}F{fractional_length}" if numeric_mode == "定点" else "")
    config["_total_configs"] = 1
    started = time.perf_counter()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    root = Path(output_root) if output_root else Path(__file__).resolve().parents[2] / "simulation_results" / "functional_ber"
    run_dir = root / timestamp
    results = [{"key": config["key"], "label": config["label"], "points": []}]
    cancelled = False
    active = {}
    error_samples = set()
    sampling = dict(quality_sampling=quality, max_bits=quick_max_bits, min_bits=min_point_bits,
        min_runs=min_point_runs, target_errors=quick_min_errors, min_error_frames=min_error_frames,
        zero_error_bits=zero_error_bits)

    def checkpoint() -> None:
        if save_artifacts:
            _write_checkpoint(run_dir / "ber_results.json", {
                "target_BER": target_ber, "cancelled": cancelled,
                "results": _serializable_results(results),
                "config": config, "sampling": sampling, "active_point": active or None,
                "interval_note": "零误码上界使用独立比特模型；编码误码可能按帧聚集，不能替代严格置信保证。",
            })

    def save_trial(snr, index, seed, trial):
        if not save_artifacts:
            return
        directory = run_dir/"trials"/f"snr_{snr:.4f}"
        record = {key: value for key, value in trial.items() if not key.startswith("_")}
        record.update(seed=seed, index=index, SNRdB=float(snr))
        _write_checkpoint(directory/f"trial_{index:06d}.json", record)
        arrays = trial.get("_arrays")
        if index == 0:
            _write_checkpoint(directory/"parameters.json", dict(phy=trial.get("_params"), coverage=trial.get("_coverage")))
            active.clear()
            active.update(SNRdB=float(snr), total_bits=0, total_errors=0, independent_runs=0)
        if arrays and (index == 0 or (trial["errors"] > 0 and snr not in error_samples)):
            name = "first_stages.npz" if index == 0 else "error_stages.npz"
            temporary = directory/(name+".tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, **arrays)
            temporary.replace(directory/name)
            _write_checkpoint(directory/(name.replace(".npz", "_metadata.json")),
                dict(index=index, seed=seed, checkpoint=f"trial_{index:06d}.json"))
            if trial["errors"] > 0:
                error_samples.add(snr)
        active["total_bits"] += int(trial["bits"])
        active["total_errors"] += int(trial["errors"])
        active["independent_runs"] += 1
        checkpoint()

    point_count = len(config["snr_values"])
    for point_index, snr_db in enumerate(config["snr_values"]):
        config.update(_point_index=point_index, _point_count=point_count, _point_max_bits=quick_max_bits)
        def stop(bits, errors, runs, error_frames):
            if bits >= quick_max_bits:
                return False
            if not quality:
                return errors < quick_min_errors
            if bits < min_point_bits or runs < min_point_runs:
                return True
            if errors == 0:
                return bits < zero_error_bits
            return errors < quick_min_errors or error_frames < min_error_frames
        point, cancelled = _point(
            config, snr_db, int(random_seed), stop, progress_callback,
            should_cancel, 0, "扫描", frame_runner, trial_callback=save_trial)
        active.clear()
        if point["total_bits"] == 0:
            checkpoint()
            break
        if quality:
            point["ber_upper_95"] = one_sided_ber_upper(point["total_errors"], point["total_bits"])
            point["stop_reason"] = ("cancelled" if cancelled else "bit_cap" if point["total_bits"] >= quick_max_bits
                else "zero_error_limit" if point["total_errors"] == 0 else "error_target")
        results[0]["points"].append(point)
        if progress_callback is not None:
            progress_callback({
                "config_index": 0, "config_label": config["label"],
                "total_configs": 1, "phase": "完成扫描点",
                "snr_db": float(snr_db),
                "point_index": point_index + 1, "point_count": point_count,
                "total_bits": point["total_bits"],
                "total_errors": point["total_errors"],
                "independent_runs": point["independent_runs"], "error_frames": point["error_frames"],
            })
        checkpoint()
        if cancelled:
            break

    png, figure = _plot_results(results, target_ber)
    ebn0_png, ebn0_figure = _plot_results(results, target_ber,
                                          x_key="EbN0_dB", xlabel="Eb/N0 (dB)")
    artifact_paths = {}
    if save_artifacts:
        run_dir.mkdir(parents=True, exist_ok=True)
        image_path = run_dir / "ber_curves.png"
        figure.savefig(image_path, dpi=300, bbox_inches="tight", facecolor="white")
        ebn0_path = run_dir / "ber_curves_ebn0.png"
        ebn0_figure.savefig(ebn0_path, dpi=300, bbox_inches="tight", facecolor="white")
        artifact_paths = {"result_json": str(run_dir / "ber_results.json"),
                          "curve_png": str(image_path),
                          "ebn0_curve_png": str(ebn0_path), "trial_directory": str(run_dir/"trials")}
        csv_path = run_dir/"ber_points.csv"
        with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["SNRdB", "EbN0_dB", "BER", "total_bits", "total_errors",
                "independent_runs", "error_frames", "stop_reason", "ber_upper_95"], extrasaction="ignore")
            writer.writeheader()
            writer.writerows(_serializable_results(results)[0]["points"])
        artifact_paths["counts_csv"] = str(csv_path)
        checkpoint()
    plt.close(figure)
    plt.close(ebn0_figure)

    rows = []
    for point in sorted(results[0]["points"], key=lambda value: value["SNRdB"]):
        ber_text = "0（无误码）" if point["total_errors"] == 0 else f"{point['BER']:.3e}"
        row = [
            f"{point['SNRdB']:.1f}", f"{point['EbN0_dB']:.3f}",
            str(point["total_errors"]), f"{point['total_bits']:,}",
            ber_text, str(point["independent_runs"]),
        ]
        if quality:
            row += [str(point["error_frames"]), {"bit_cap": "比特上限", "error_target": "误码门限",
                "zero_error_limit": "零误码采样门限", "cancelled": "已停止"}[point["stop_reason"]]]
        rows.append(row)
    completed = len(results[0]["points"]) == point_count and not cancelled
    scanned_min = min(float(p["SNRdB"]) for p in results[0]["points"]) \
        if results[0]["points"] else float("nan")
    scanned_max = max(float(p["SNRdB"]) for p in results[0]["points"]) \
        if results[0]["points"] else float("nan")
    summary = [
        {"label": "测试配置", "value": config["label"]},
        {"label": "目标 BER", "value": f"{target_ber:.0e}（图中红色虚线）"},
        {"label": "扫描范围", "value": f"{scanned_min:.1f}～{scanned_max:.1f} dB，"
                                      f"已完成 {len(results[0]['points'])}/{point_count} 点"},
    ]
    reached = zero_bound = False
    if quality:
        cap_points = sum(p.get("stop_reason") == "bit_cap" for p in results[0]["points"])
        reached = any(0 < p["BER"] <= target_ber for p in results[0]["points"])
        zero_bound = any(p["total_errors"] == 0 and p.get("ber_upper_95", 1.) <= target_ber for p in results[0]["points"])
        summary += [dict(label="目标覆盖", value="已有非零实测点达到目标" if reached else
                        "零误码模型上界低于目标" if zero_bound else "当前扫描尚未覆盖目标，需提高SNR或增加样本"),
                    dict(label="采样统计", value=f"{cap_points}点达到比特上限；尾部需结合出错帧数评估不确定性")]
    if cancelled:
        summary.append({"label": "状态", "value": "已停止，已完成点已保存"})
    if artifact_paths:
        summary.append({"label": "结果目录", "value": str(run_dir)})
    return {
        "test_type": "ber", "ok": completed and (not quality or reached or zero_bound),
        "cancelled": cancelled, "elapsed_ms": (time.perf_counter() - started) * 1000.0,
        "summary": summary, "checks": ([] if not quality else [
            dict(name="完成全部SNR点", ok=completed, detail=f"{len(results[0]['points'])}/{point_count}"),
            dict(name="覆盖目标BER", ok=reached or zero_bound,
                 detail="非零实测值达到目标" if reached else "零误码独立比特模型上界低于目标" if zero_bound else "尚未覆盖或统计不足")]),
        "plots": [
            {"title": "BER 曲线（SNR）", "png": png},
            {"title": "BER 曲线（Eb/N0）", "png": ebn0_png},
        ],
        "table": {"columns": ["SNR/dB", "Eb/N0/dB", "误码数", "比特数",
                              "实测 BER", "运行次数"]+(["出错帧", "采样停止原因"] if quality else []), "rows": rows},
        "data": {"target_BER": target_ber,
                 "sampling": sampling,
                 "completed_scan": completed, "observed_target_reached": reached,
                 "zero_error_upper_below_target": zero_bound,
                 "results": _serializable_results(results),
                 "artifact_paths": artifact_paths},
    }

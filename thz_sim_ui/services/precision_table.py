"""Precision-test presentation and read-only metadata from real DSP outputs."""
import math
import numpy as np


PRECISION_COLUMNS = ["模块", "输出信号", "数据类型", "字节数", "判定"]
MODULE_NAMES = {
    "tx.data": "TX 数据组帧", "tx.scrambler": "TX 扰码", "tx.header": "TX 帧头生成",
    "tx.modulator": "TX 调制", "tx.encoder": "TX 信道编码",
    "tx.gi": "TX 插入保护间隔", "tx.preamble": "TX 插入同步前导",
    "ldpc.encoder": "TX LDPC 编码", "ldpc.decoder": "RX LDPC 译码", "ldpc.llr": "RX LLR 软信息量化",
    "ofdm.tx.ifft": "TX OFDM 逆傅里叶变换", "ofdm.tx.pulse_shaping": "TX OFDM 波形输出",
    "sc.tx.pulse_shaping": "TX 脉冲成型", "channel.rx_samples": "信道输出采样量化",
    "channel.awgn": "信道加性白噪声", "channel.mimo": "MIMO 信道传播",
    "mimo.tx.ifft": "TX MIMO-OFDM 逆傅里叶变换", "mimo.tx.layer_mapping": "TX 空间流映射",
    "mimo.tx.polarized_precoder": "TX 六流过载预编码", "mimo.rx.synchronization": "RX MIMO 帧同步",
    "mimo.rx.cfo": "RX MIMO 频偏估计", "mimo.rx.iq": "RX MIMO IQ 补偿",
    "mimo.rx.fft": "RX MIMO-OFDM 傅里叶变换", "mimo.rx.channel_estimation": "RX MIMO 信道估计",
    "mimo.rx.noise_estimator": "RX MIMO 噪声方差估计", "mimo.rx.detector": "RX MIMO 空间均衡与检测",
    "mimo.rx.polarized_detector": "RX 六流联合软检测", "mimo.rx.layer_scale": "RX 空间流幅度恢复",
    "mimo.rx.layer_demap": "RX 空间流解映射", "sc.rx.matched_filter": "RX 匹配滤波",
    "sc.rx.coarse_sync": "RX 粗同步", "sc.rx.fine_sync": "RX 精同步", "sc.rx.cfo": "RX 频偏估计与补偿",
    "sc.rx.channel_estimation": "RX 单载波信道估计", "sc.rx.equalizer": "RX 单载波频域均衡",
    "rx.downsampler": "RX 下采样", "rx.noise_estimator": "RX 噪声方差估计",
    "rx.demodulator": "RX 软解调", "rx.descrambler": "RX 解扰", "rx.uncoded_decision": "RX 比特判决",
    "ofdm.rx.fft": "RX OFDM 傅里叶变换", "ofdm.rx.channel_estimation": "RX OFDM 信道估计",
    "ofdm.rx.equalizer": "RX OFDM 频域均衡", "ofdm.rx.iq": "RX OFDM IQ 补偿",
    "rx.iq.blind": "RX 盲 IQ 补偿", "rx.iq.configured": "RX 配置式 IQ 补偿",
}


def module_name(module):
    return MODULE_NAMES.get(module, "链路数值处理")


# MIMO has its own synchronization/training chain; list the stages that actually run.
MIMO_STAGES = (
    ("TX 调制", "mimo.tx.modulated", "complex128", "signal_stream"),
    ("TX 空间流映射", "mimo.tx.layers", "complex128", "signal_stream"),
    ("TX 六流过载预编码", "mimo.tx.precoded", "complex128", "signal_stream"),
    ("TX OFDM 处理（IFFT）", "mimo.tx.time_blocks", "complex128", "signal_stream"),
    ("TX 插入循环前缀", "mimo.tx.cp_blocks", "complex128", "signal_stream"),
    ("TX 同步与正交训练前导", "mimo.tx.preamble", "complex128", "signal_stream"),
    ("TX 发射波形", "tx.waveform", "complex128", "signal_stream"),
    ("信道输出", "channel.output", "complex128", "signal_stream"),
    ("RX 同步相关", "mimo.rx.sync_metric", "float64", "sync_metric"),
    ("RX 帧同步对齐", "mimo.rx.frame_aligned", "complex128", "signal_stream"),
    ("RX 频偏估计", "mimo.rx.cfo_estimate", "float64", "estimated_cfo_Hz"),
    ("RX 频偏补偿", "mimo.rx.cfo_compensated", "complex128", "signal_stream"),
    ("RX 去除循环前缀", "mimo.rx.cp_removed", "complex128", "signal_stream"),
    ("RX OFDM 处理（FFT）", "mimo.rx.data_fft", "complex128", "signal_stream"),
    ("RX 信道估计", "mimo.rx.channel_estimation.H", "complex128", "channel_freq_response"),
    ("RX 空间均衡与检测", "mimo.rx.detected", "complex128", "signal_stream"),
    ("RX 空间流解映射", "mimo.rx.demapped", "complex128", "signal_stream"),
    ("RX LLR 软信息", "rx.llr", "float64", "signal_stream"),
    ("噪声方差", "mimo.rx.noise_variance", "float64", "noise_var"),
)


def array_metadata(value):
    array = np.asarray(value)
    return dict(dtype=str(array.dtype), itemsize=int(array.dtype.itemsize), shape=list(array.shape), size=int(array.size))


def precision_context(params):
    from fixedpoint.context import FixedPointContext
    from fixedpoint.array import FixedPointArray
    wanted = {node for _, node, _, _ in MIMO_STAGES}

    class PrecisionContext(FixedPointContext):
        def __init__(self):
            super().__init__(params.get("fixed_point", {}), params.get("range_analysis", {}))
            self.precision_stages = {}

        def observe(self, node, value):
            super().observe(node, value)
            if node in wanted:
                if isinstance(value, FixedPointArray):
                    value = value.dequantize()
                record = array_metadata(value)
                seen = self.precision_stages.setdefault(node, [])
                if record not in seen:
                    seen.append(record)

    return PrecisionContext()


def mimo_float_table(link, params):
    metadata = dict(link["precision_stages"])
    for node, value in link["stages"].items():
        metadata[node] = [array_metadata(value)]
    rows, checks, details = [], [], []
    for label, node, expected, signal in MIMO_STAGES:
        if node == "mimo.tx.precoded" and not params.get("mimo_waveform_mode", False):
            continue
        if node == "mimo.rx.cfo_compensated" and not params.get("enable_cfo_compensation", False):
            continue
        samples = metadata.get(node, [])
        ok = bool(samples) and all(s["dtype"] == expected and s["size"] > 0 for s in samples)
        dtype = " / ".join(dict.fromkeys(s["dtype"] for s in samples)) if samples else "未产生输出"
        byte_count = " / ".join(dict.fromkeys(str(s["itemsize"]) for s in samples)) if samples else "—"
        rows.append([label, signal, dtype, byte_count, "通过" if ok else "失败"])
        details.append(f"{label}：dtype={dtype}，shape={[s['shape'] for s in samples]}，期望 {expected}")
        checks.append(dict(name=label, ok=ok, detail=details[-1]))
    return rows, checks, details, metadata


def fixed_precision_table(coverage):
    rows, checks, modules = [], [], []
    for module, entry in coverage.items():
        levels = entry["levels"]
        requested = entry["enabled"] and entry["requested_level"] == "operation"
        ok = "unsupported" not in levels and (not requested or "operation" in levels)
        checks.append(dict(name=module_name(module), ok=ok, detail="通过" if ok else "未按配置执行整数内核"))
        # Environmental coefficient/noise generation remains in the full report.
        if not any(level in levels for level in ("operation", "boundary", "bit_exact", "unsupported")):
            continue
        role, signal = {
            "ldpc.decoder": ("posterior", "posterior_llr"),
            "rx.noise_estimator": ("noise", "noise_var"),
            "mimo.rx.noise_estimator": ("noise", "noise_var"),
            "mimo.rx.synchronization": ("accumulator", "sync_metric"),
            "mimo.rx.cfo": ("phase", "sync_phase"),
            "mimo.rx.polarized_detector": ("output", "joint_llrs"),
        }.get(module, ("output", "signal_stream"))
        if "operation" in levels or "boundary" in levels:
            fmt = entry["resolved_formats"][role]
            dtype = f"定点 W/F={fmt['word_length']}/{fmt['fractional_length']}"
            byte_count = f"{math.ceil(fmt['word_length']/8)} / 实数分量"
        elif module in {"tx.data", "tx.encoder", "ldpc.encoder", "tx.scrambler", "tx.header", "rx.descrambler", "rx.uncoded_decision"}:
            dtype, byte_count = "uint8", "1"
        else:
            dtype, byte_count = "原格式保持", "—"
        rows.append([module_name(module), signal, dtype, byte_count, "通过" if ok else "失败"])
        modules.append(module)
    return rows, checks, modules

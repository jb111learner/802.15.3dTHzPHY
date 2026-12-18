"""Explicit frequency-equivalent dual-polarized LOS research schemes.

Dual-pol ports: [1H,1V,2H,2V], streams [H1,H2,H3,V1,V2,V3].
Single-pol ports: [1,2,3,4], streams on two overloaded spatial-mode groups.
All precoders have unit Frobenius norm.
"""
import numpy as np

SCHEMES = {
    "dualpol_6stream_mmse": "双极化六流 MMSE（过载预编码）",
    "dualpol_6stream_ml": "双极化六流精确 ML",
    "dualpol_6stream_soft_ldpc": "双极化六流软检测＋LDPC",
    "dualpol_6stream_conditional": "双极化六流条件枚举＋ZF",
    "singlepol_6stream_soft_ldpc": "四空间端口单极化六流软检测＋LDPC",
}
LEGACY_SCHEME = "spatial_multiplexing"
LEGACY_LABEL = "原有空间复用（时域链路）"
UI_SCHEMES = {"spatial_multiplexing": "2×2 双流 MIMO",
              "dualpol_6stream_soft_ldpc": "两空间位置双极化六流（过载）",
              "singlepol_6stream_soft_ldpc": "四空间位置单极化六流（过载）"}


def is_singlepol(params):
    return params.get("mimo_scheme") == "singlepol_6stream_soft_ldpc"
MODEL_NOTE = ("频域等效 OFDM；几何 LOS＋AWGN；理想 H/V 隔离、完美 CSI；"
              "每子载波总发射平均能量为 1，SNR=总发射能量/单接收端口复噪声方差。"
              "CP 计入速率；未计路径损耗、导频、同步和协议开销。时域图由频域数据合成。")


def is_polarized(params):
    # Historical API name: shared structured-overload pipeline, including single-pol.
    return bool(params.get("enable_mimo", False)) and params.get("mimo_scheme") in SCHEMES


def streams_for(scheme):
    if scheme not in SCHEMES:
        raise ValueError("未知双极化传输方案：" + str(scheme))
    return 6


def detector_for(scheme):
    if scheme.endswith("soft_ldpc"):
        return "soft_ml"
    if scheme.endswith("conditional"):
        return "conditional"
    return "ml" if scheme.endswith("_ml") else "mmse"


def preset(scheme):
    streams = streams_for(scheme)
    soft = scheme.endswith("soft_ldpc")
    return dict(enable_mimo=True, link_mode="ofdm", num_tx=4, num_rx=4,
                num_spatial_streams=streams, mimo_scheme=scheme,
                mimo_detector=detector_for(scheme),
                mimo_channel_model="singlepol_los" if scheme.startswith("singlepol") else "dualpol_los", mimo_csi_mode="ideal",
                fc=1e12, bandwidth=30e9, sample_rate=30e9, subwave_num=1024,
                gi_length=32, subframe_ofdm_num=45, pilot_block_indexes=[],
                oversampling=1, NCBPS=8, MCS=1, pi2_rotation=False,
                code_type="LDPC" if soft else "NONE", ldpc_matrix_type="ieee802153d_1440",
                ldpc_standard_rate="14/15", ldpc_decode_algorithm="normalized_min_sum",
                ldpc_min_sum_alpha=.8, ldpc_max_iter=50, ldpc_llr_clip=50.,
                enable_multipath=False, multipath_source="simulated", enable_cfo=False,
                enable_cfo_compensation=False, enable_iq_imbalance=False,
                enable_iq_compensation=False, enable_phase_noise=False, enable_pa=False,
                noise_temperature=None, noise_figure_db=None)


def validate(params):
    scheme = params.get("mimo_scheme")
    streams = streams_for(scheme)
    if str(params.get("link_mode")).lower() != "ofdm":
        raise ValueError("双极化研究方案仅支持 OFDM")
    if (int(params.get("num_tx")), int(params.get("num_rx")), int(params.get("num_spatial_streams"))) != (4, 4, streams):
        raise ValueError(f"该双极化方案要求四个收发物理端口和 {streams} 路逻辑流")
    if int(params.get("NCBPS")) != 8 or int(params.get("MCS")) != 1 or params.get("pi2_rotation", True):
        raise ValueError("双极化研究方案要求 256QAM、MCS=1、pi2_rotation=False")
    waveform = params.get("mimo_waveform_mode", False)
    if waveform and not scheme.endswith("soft_ldpc"):
        raise ValueError("双极化时域接入使用六流软检测方案")
    model = "singlepol_los" if is_singlepol(params) else "dualpol_los"
    if params.get("mimo_csi_mode") not in ({"estimated", "ideal"} if waveform else {"ideal"}) or params.get("mimo_channel_model") != model:
        raise ValueError(f"当前六流方案要求 {model} 信道；时域支持 estimated/ideal CSI，频域参考要求 ideal CSI")
    if params.get("code_type") != ("LDPC" if scheme.endswith("soft_ldpc") else "NONE"):
        raise ValueError("四流/六流 MMSE、ML 使用无编码；六流软检测方案使用 LDPC")
    expected = detector_for(scheme)
    if params.get("mimo_detector") != expected:
        raise ValueError("传输方案与 MIMO 检测算法不一致")
    if int(params.get("oversampling")) != 1 or not np.isclose(float(params.get("sample_rate")), float(params.get("bandwidth"))):
        raise ValueError("频域等效方案要求过采样率 1，采样率等于带宽")
    if list(params.get("pilot_block_indexes", [])) or int(params.get("subframe_ofdm_num")) < 1:
        raise ValueError("频域研究方案使用正数数据 OFDM 符号数，不插入块状导频")
    for name in ("enable_multipath", "enable_cfo", "enable_phase_noise", "enable_iq_imbalance", "enable_pa"):
        if params.get(name, False) and not waveform:
            raise ValueError(f"频域双极化研究模式不支持 {name}；使用几何 LOS＋AWGN")
    for name in ("fc", "bandwidth", "mimo_distance_m"):
        value = float(params.get(name, 10. if name == "mimo_distance_m" else 0))
        if not np.isfinite(value) or value <= 0:
            raise ValueError(name + " 必须为有限正数")
    if float(params.get("fc")) <= float(params.get("bandwidth"))/2:
        raise ValueError("载频必须大于带宽的一半")
    spacing = params.get("mimo_spacing_m")
    if spacing is not None and (not np.isfinite(float(spacing)) or float(spacing) <= 0):
        raise ValueError("mimo_spacing_m 必须为有限正数或 None（自动间距）")
    if int(params.get("mimo_observation_batch", 128)) < 1:
        raise ValueError("mimo_observation_batch 必须为正整数")
    if params.get("code_type") == "LDPC":
        if params.get("ldpc_matrix_type") != "ieee802153d_1440" or params.get("ldpc_standard_rate") != "14/15":
            raise ValueError("六流软检测方案使用 IEEE 802.15.3d LDPC(1440,1344)，码率 14/15")
        coded_bits = int(params.get("subwave_num"))*int(params.get("subframe_ofdm_num"))*streams*8
        if coded_bits % 1440:
            raise ValueError("六流软检测每帧编码比特数必须为 1440 的整数倍；建议 OFDM 符号数取 15 的倍数")
    return 4, 4, streams


def channel_and_precoder(params):
    if is_singlepol(params):
        return singlepol_channel_and_precoder(params)[:3]
    n = int(params.get("subwave_num"))
    fc, bandwidth = float(params.get("fc")), float(params.get("bandwidth"))
    distance = float(params.get("mimo_distance_m", 10.))
    spacing = params.get("mimo_spacing_m")
    spacing = float(spacing) if spacing is not None else np.sqrt(3e8/fc*distance/2)
    positions = (np.arange(2)-.5)*spacing
    lengths = np.sqrt(distance**2 + (positions[:, None]-positions[None, :])**2)
    frequencies = fc + (np.arange(n)-n//2)*bandwidth/n
    spatial = np.exp(-2j*np.pi*frequencies[:, None, None]*lengths[None]/3e8)
    channel = np.einsum("kij,ab->kiajb", spatial, np.eye(2)).reshape(n, 4, 4)
    streams = streams_for(params.get("mimo_scheme"))
    local = np.array([[1, 0, 1/np.sqrt(2)], [0, 1, 1j/np.sqrt(2)]])/np.sqrt(6)
    precoder = np.zeros((4, streams), complex)
    half = streams//2
    precoder[np.ix_([0, 2], np.arange(half))] = local
    precoder[np.ix_([1, 3], np.arange(half, streams))] = local
    return channel, precoder, spacing


def singlepol_channel_and_precoder(params):
    """Four same-polarization positions, with fixed center-LOS singular beams.

    Two disjoint pairs of spatial modes each carry three finite-alphabet streams.
    The receive transform is unitary, so complex white-noise variance is preserved.
    """
    n = int(params.get("subwave_num"))
    fc, bandwidth = float(params.get("fc")), float(params.get("bandwidth"))
    distance = float(params.get("mimo_distance_m", 10.))
    spacing = params.get("mimo_spacing_m")
    spacing = float(spacing) if spacing is not None else np.sqrt(3e8/fc*distance/4)
    positions = (np.arange(4)-1.5)*spacing
    lengths = np.sqrt(distance**2+(positions[:, None]-positions[None, :])**2)
    # Match dual-pol model's ||H||_F^2=8, rather than adding 3 dB of channel gain.
    center = np.exp(-2j*np.pi*fc*lengths/3e8)/np.sqrt(2.)
    u, singular, vh = np.linalg.svd(center)
    if singular[-1] < 1e-8*singular[0]:
        raise ValueError("单极化空间模态信道接近奇异，请检查空间几何参数")
    block = np.array([[1,0,1/np.sqrt(2)], [0,1,1j/np.sqrt(2)]])/np.sqrt(6.)
    modal = np.zeros((4,6), complex)
    modal[:2,:3], modal[2:,3:] = block, block
    precoder = vh.conj().T@modal
    frequencies = fc+(np.arange(n)-n//2)*bandwidth/n
    # Narrowband spatial matrix with physical common propagation delay. The
    # waveform channel uses this center matrix and optional scalar integer taps.
    common_phase = np.exp(-2j*np.pi*(frequencies-fc)*distance/3e8)
    channel = common_phase[:,None,None]*center
    return channel, precoder, spacing, u.conj().T


def nominal_rate(params):
    rate = 1.
    if params.get("code_type") == "LDPC":
        if params.get("ldpc_matrix_type") == "ieee802153d_1440":
            from utils.LDPCMatrix import ieee802153d_1440_dimensions
            n, k, _ = ieee802153d_1440_dimensions(params.get("ldpc_standard_rate"))
        else:
            n, k = int(params.get("ldpc_n")), int(params.get("ldpc_k"))
        rate = k/n
    nfft, cp = int(params.get("subwave_num")), int(params.get("gi_length"))
    symbols = int(params.get("subframe_ofdm_num"))
    duration_samples = symbols*(nfft+cp)
    if params.get("mimo_waveform_mode", False):
        duration_samples += (2+4)*(nfft+cp)+int(params.get("mimo_guard_samples", 32))
    return streams_for(params.get("mimo_scheme"))*8*float(params.get("sample_rate"))*nfft*symbols/duration_samples*rate


def scheme_from_ui(ui):
    raw = ui.get("MIMO传输方案", ui.get("mimo_scheme", LEGACY_SCHEME))
    if raw in UI_SCHEMES.values():
        return next(k for k,v in UI_SCHEMES.items() if v == raw)
    if raw == "spatial_4stream":
        raise ValueError("四流方案已删除，请选择双极化六流或单极化六流方案")
    if raw in {LEGACY_LABEL, LEGACY_SCHEME}:
        if int(ui.get("MIMO发射端口数", ui.get("num_tx", 2))) == 4:
            raise ValueError("四流方案已删除，请重新选择传输方案")
        return LEGACY_SCHEME
    if raw in {"dualpol_4stream_mmse", "双极化四流 MMSE（4×4端口）", "4×4 四流 MIMO"}:
        raise ValueError("四流方案已删除，请重新选择传输方案")
    return next((key for key, label in SCHEMES.items() if label == raw), raw)


def map_ui_profile(ui, mapped):
    """Apply the explicitly selected research model's physical assumptions."""
    if not mapped.get("enable_mimo"):
        return mapped
    scheme = scheme_from_ui(ui)
    if scheme == LEGACY_SCHEME:
        ports = 2
        mapped.update(num_tx=ports, num_rx=ports, num_spatial_streams=ports, mimo_scheme=LEGACY_SCHEME,
                      mimo_detector="mmse")
        return mapped
    if scheme not in SCHEMES:
        raise ValueError("未知 MIMO 传输方案："+str(scheme))
    base = preset(scheme)
    result = dict(base)
    extras = ui.get("_mimo_params", {})
    if not isinstance(extras, dict):
        raise ValueError("_mimo_params 必须为字典")
    result.update(extras)
    result.update(mapped)
    # These presets define a distinct model. Its assumptions are shown alongside
    # the selector; the separate waveform-channel page applies to the legacy path.
    for key in ("enable_mimo", "link_mode", "num_tx", "num_rx", "num_spatial_streams", "mimo_scheme",
                "mimo_detector", "mimo_channel_model", "mimo_csi_mode", "NCBPS", "MCS", "pi2_rotation",
                "code_type", "oversampling", "pilot_block_indexes"):
        result[key] = base[key]
    result["sample_rate"] = float(result.get("bandwidth", 30e9))
    for key, fallback in (("subwave_num", 1024), ("subframe_ofdm_num", 45), ("gi_length", 32)):
        result.setdefault(key, fallback)
    result["mimo_distance_m"] = float(ui.get("MIMO距离", extras.get("mimo_distance_m", 10.)))
    spacing = ui.get("MIMO阵元间距", extras.get("mimo_spacing_m"))
    result["mimo_spacing_m"] = None if spacing is None or float(spacing) == 0 else float(spacing)
    result.update(mimo_waveform_mode=True, mimo_csi_mode="estimated" if mapped.get("enable_channel_equalization", True) else "ideal")
    return result

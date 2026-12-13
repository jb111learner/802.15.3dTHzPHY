"""16QAM + AWGN + LDPC(1440,1056) 下浮点/定点 BER 精度对比(SC-FDE 与 OFDM 两条链路)。

任务一:定点仅 boundary 边界量化(不用 operation 整数内核),默认 Q 格式,
        每链路一张浮点/定点两条线对比图。
任务二:降低默认字长(12/8、8/4)跑对照,与默认字长、浮点同图对比量化退化。

成对比较共享信息比特、信道实现与同一噪声实现;浮点曲线与定点配置无关,
多配置间完全一致(以默认配置浮点侧为准)。
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from params.PHYParams import PHYParams
from simulation.fixedpoint_comparison import run_float_fixed_comparison, binomial_interval

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

# 各链路可用的帧长(SC 更大帧长存在解码端 1 比特长度失配的既有边界问题,规避)
FRAME_SAMPLE_LENGTH = {"ofdm": 46080, "sc-fde": 24480}
# 各链路 SNR 扫描点;SC 12 dB 处浮点/定点全零错误,画到 11 dB 共 4 点
SNR_VALUES = {"ofdm": [8.0, 9.0, 10.0, 11.0, 12.0],
              "sc-fde": [8.0, 9.0, 10.0, 11.0]}
# 每个 SNR 点的成对仿真次数(高 SNR 端加倍以补足错误计数)
RUNS = {"ofdm": [1, 1, 1, 2, 2], "sc-fde": [1, 1, 2, 2]}
SEED = 2026
OUTPUT_DIR = Path("simulation_results/fixedpoint/precision_ldpc")

# 定点配置:仅边界量化。默认字长 16/12;对照降低默认 input/output 字长。
# 注意:SC 同步/估计/均衡模块输出默认 32/12 是必要的(相关峰值达千量级,
# 压窄会饱和导致失同步),降字长实验只改默认格式,不覆盖这些宽输出。
CONFIGS = {
    "boundary_default": {"enable_fixed": True},
    "boundary_12_8": {
        "enable_fixed": True,
        "default_format": {"word_length": 12, "fractional_length": 8},
    },
    "boundary_8_4": {
        "enable_fixed": True,
        "default_format": {"word_length": 8, "fractional_length": 4},
    },
}

# 参考调色板槽位 1-4(相邻对通过 CVD/对比度校验;黄色对比度不足,靠线端直接标注弥补)
SERIES = {
    "float": {"color": "#2a78d6", "marker": "o"},
    "boundary_default": {"color": "#eb6834", "marker": "s"},
    "boundary_12_8": {"color": "#1baf7a", "marker": "^"},
    "boundary_8_4": {"color": "#eda100", "marker": "D"},
}
LABELS = {
    "float": "浮点(golden reference)",
    "boundary_default": "定点(16/12)",
    "boundary_12_8": "定点(12/8)",
    "boundary_8_4": "定点(8/4)",
}
LINK_TITLE = {"ofdm": "OFDM 链路浮点/定点精度对比", "sc-fde": "SC 链路浮点/定点精度对比"}
INK = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#898781",
       "grid": "#e1e0d9", "axis": "#c3c2b7"}


def make_params(link):
    """16QAM(NCBPS=4)+ LDPC(1440,1056) + AWGN 的公共配置。

    ieee802153d_1440 矩阵模式下 (n,k) 由 ldpc_standard_rate 决定:
    "11/15" 即 (1440, 1056);ldpc_n/ldpc_k 参数在该模式下不生效。
    """
    params = PHYParams()
    params.update(
        link_mode=link,
        NCBPS=4,                                     # 16QAM
        code_type="LDPC",
        ldpc_matrix_type="ieee802153d_1440",
        ldpc_standard_rate="11/15",                  # (n,k) = (1440,1056)
        enable_iq_compensation=False,                # 普通 Pilot-LS/ZF 路径
        enable_multipath=False, enable_cfo=False,    # 纯 AWGN
        enable_iq_imbalance=False, enable_pa=False,
        duration=None,
        sample_length=FRAME_SAMPLE_LENGTH[link],
    )
    return params


def run_link_sweep(link, config_name):
    """逐 SNR 点成对仿真(边界量化配置),返回与 sweep 相同结构的点列表。"""
    params = make_params(link)
    cfg = CONFIGS[config_name]
    points = []
    for snr, n_runs in zip(SNR_VALUES[link], RUNS[link]):
        params.update(SNRdB=float(snr))
        trials = [run_float_fixed_comparison(params, cfg, {"seed": SEED + i, "range_analysis": False})
                  for i in range(n_runs)]
        point = {"snr_db": float(snr), "paired_runs": n_runs}
        for side in ("float", "fixed"):
            values = {field: sum(trial[side][field] for trial in trials)
                      for field in ("bit_errors", "bits", "block_errors", "blocks",
                                    "frame_errors", "frames", "missing_bits", "extra_bits")}
            for metric, num, den in (("ber", "bit_errors", "bits"),
                                     ("bler", "block_errors", "blocks"),
                                     ("fer", "frame_errors", "frames")):
                values[metric] = values[num] / values[den]
                values[metric + "_interval"] = binomial_interval(values[num], values[den])
            evms = [t[side]["evm"]["percent"] for t in trials
                    if t[side]["evm"]["percent"] is not None]
            values["evm_percent"] = max(evms) if evms else None
            point[side] = values
        points.append(point)
        print(f"  [{link}/{config_name}] SNR={snr:>4.1f} dB | 浮点BER={point['float']['ber']:.3e} "
              f"({point['float']['bit_errors']}/{point['float']['bits']}) | "
              f"定点BER={point['fixed']['ber']:.3e} "
              f"({point['fixed']['bit_errors']}/{point['fixed']['bits']})", flush=True)
    return link, config_name, points


def style_axes(ax):
    ax.set_facecolor("#ffffff")
    for spine in ax.spines.values():
        spine.set_color(INK["axis"])
    ax.tick_params(colors=INK["muted"])
    ax.grid(True, which="major", color=INK["grid"], linewidth=0.7)
    ax.grid(True, which="minor", color=INK["grid"], linewidth=0.5, alpha=0.7)


SHORT_LABELS = {"float": "浮点", "boundary_default": "定点 16/12",
                "boundary_12_8": "定点 12/8", "boundary_8_4": "定点 8/4"}


def series_values(points, side_key):
    """BER 曲线展示值;零错误点用单侧 95% 上界并以倒三角标记。"""
    values, markers = [], []
    for point in points:
        entry = point["float" if side_key == "float" else "fixed"]
        ber = entry["ber"]
        if ber > 0:
            values.append(ber)
            markers.append(None)
        else:
            values.append(entry["ber_interval"]["upper"])
            markers.append("v")
    return values, markers


def plot_series(ax, snrs, points, sides):
    for side in sides:
        style = SERIES[side]
        values, markers = series_values(points, side)
        # 零错误点:上界处画倒三角;正点:常规标记
        for x, y, marker in zip(snrs, values, markers):
            if marker:
                ax.semilogy([x], [y], color=style["color"], marker=marker, markersize=7,
                            markerfacecolor="#ffffff", markeredgewidth=1.6,
                            markeredgecolor=style["color"], linestyle="None", clip_on=False)
        linestyle = "solid" if side == "float" else (0, (5, 3))
        ax.semilogy(snrs, values, color=style["color"], linewidth=2, linestyle=linestyle,
                    marker="None")
        for x, y, marker in zip(snrs, values, markers):
            if not marker:
                ax.semilogy([x], [y], color=style["color"], marker=style["marker"],
                            markersize=6.5, markerfacecolor="#ffffff", markeredgewidth=1.6,
                            markeredgecolor=style["color"], linestyle="None", clip_on=False)


def make_figure(link, points_by_config, sides):
    """sides 顺序即绘图顺序;每条定点曲线的数据取各自配置的 fixed 侧。"""
    snrs = [p["snr_db"] for p in points_by_config[sides[0]]]
    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=150)
    for side in sides:
        plot_series(ax, snrs, points_by_config[side], [side])
    # 线端直接标注(上下错开避免重合)+ 图例
    offsets = {0: (6, 9), 1: (6, -14), 2: (6, -28), 3: (6, -42)}
    for index, side in enumerate(sides):
        values, _ = series_values(points_by_config[side], side)
        ax.annotate(SHORT_LABELS[side], xy=(snrs[-1], values[-1]),
                    xytext=offsets[index], textcoords="offset points",
                    va="bottom" if offsets[index][1] > 0 else "top",
                    color=INK["secondary"], fontsize=9.5)
    handles = []
    for side in sides:
        style = SERIES[side]
        handles.append(plt.Line2D([], [], color=style["color"], marker=style["marker"],
                                  markersize=6.5, markerfacecolor="#ffffff",
                                  markeredgewidth=1.6, markeredgecolor=style["color"],
                                  linewidth=2, linestyle="solid" if side == "float" else (0, (5, 3)),
                                  label=LABELS[side]))
    legend = ax.legend(handles=handles, loc="lower left", frameon=True,
                       edgecolor=(11 / 255, 11 / 255, 11 / 255, 0.10), fontsize=10)
    for text in legend.get_texts():
        text.set_color(INK["secondary"])
    ax.set_title(LINK_TITLE[link], color=INK["primary"], fontsize=13, pad=10)
    ax.set_xlabel("SNR (dB)", color=INK["secondary"])
    ax.set_ylabel("误码率 BER", color=INK["secondary"])
    ax.set_xlim(min(snrs) - 0.15, max(snrs) + 0.45)
    positives = []
    for side in sides:
        values, _ = series_values(points_by_config[side], side)
        positives.extend(v for v in values if v > 0)
    if not positives:
        positives = [1e-6]
    ax.set_ylim(10 ** np.floor(np.log10(min(positives))) / 2, max(positives) * 3)
    style_axes(ax)
    fig.tight_layout()
    return fig


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [(link, name) for link in ("ofdm", "sc-fde") for name in CONFIGS]
    with Pool(min(4, len(tasks))) as pool:
        results = pool.starmap(run_link_sweep, tasks)
    by_link = {"ofdm": {}, "sc-fde": {}}
    for link, config_name, points in results:
        by_link[link][config_name] = points
    for link in ("ofdm", "sc-fde"):
        points_by_config = by_link[link]
        # 校验各配置浮点侧一致(定点配置不影响浮点链路)
        for name in CONFIGS:
            for a, b in zip(points_by_config["boundary_default"],
                            points_by_config[name]):
                assert a["float"]["bit_errors"] == b["float"]["bit_errors"], \
                    f"{link} 浮点侧在 {a['snr_db']}dB 不一致"
        points_by_config["float"] = points_by_config["boundary_default"]
        for name in CONFIGS:
            payload = {"link": link, "config_name": name,
                       "points": points_by_config[name],
                       "seed": SEED, "runs_per_snr": RUNS[link],
                       "snr_values": SNR_VALUES,
                       "sample_length": FRAME_SAMPLE_LENGTH[link],
                       "fixed_config": CONFIGS[name],
                       "phy_params": make_params(link)._params}
            (OUTPUT_DIR / f"{link}_ber_16qam_ldpc1440_{name}.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8")
        # 任务一:浮点 vs 定点(默认字长,两条线)
        fig = make_figure(link, points_by_config, ["float", "boundary_default"])
        fig.savefig(OUTPUT_DIR / f"{link}_ber_16qam_ldpc1440_boundary.png",
                    bbox_inches="tight")
        plt.close(fig)
        # 任务二:降字长对照(浮点 + 默认 + 12/8 + 8/4)
        fig = make_figure(link, points_by_config,
                          ["float", "boundary_default", "boundary_12_8", "boundary_8_4"])
        fig.savefig(OUTPUT_DIR / f"{link}_ber_16qam_ldpc1440_reduced_wl.png",
                    bbox_inches="tight")
        plt.close(fig)
        print(f"=== {link} 已完成,共 {len(points_by_config)} 组配置 ===", flush=True)


if __name__ == "__main__":
    main()

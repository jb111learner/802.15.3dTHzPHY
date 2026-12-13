"""16QAM + AWGN + RS 配置下浮点/定点 BER 精度对比(SC-FDE 与 OFDM 两条链路)。

定点侧使用模块级量化模型:优先收发模块启用 operation 整数内核,其余模块默认
boundary 边界量化,格式取默认角色字长(如 input/output 16/12)。浮点链路为
golden reference。成对比较共享信息比特、信道实现与同一噪声实现。

输出:
    simulation_results/fixedpoint/precision/{link}_ber_16qam_rs.png   精度对比图
    simulation_results/fixedpoint/precision/{link}_ber_16qam_rs.json  逐点统计数据
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 中文标注与负号
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

from params.PHYParams import PHYParams
from simulation.fixedpoint_comparison import run_float_fixed_comparison, binomial_interval, snr_loss

# 各链路启用 operation 整数内核的优先模块(与 fixedpoint_cli 保持一致)
OPERATION_MODULES = {
    "ofdm": ["ofdm.tx.ifft", "ofdm.rx.fft", "ofdm.rx.channel_estimation", "ofdm.rx.equalizer"],
    "sc-fde": ["sc.tx.pulse_shaping", "sc.rx.matched_filter", "sc.rx.coarse_sync",
               "sc.rx.fine_sync", "sc.rx.channel_estimation", "sc.rx.equalizer", "sc.rx.cfo"],
}
# 各链路可用的帧长(SC 更大帧长存在解码端 1 比特长度失配的既有边界问题,规避)
FRAME_SAMPLE_LENGTH = {"ofdm": 46080, "sc-fde": 24480}
SNR_VALUES = [9.0, 10.0, 11.0, 12.0, 13.0]
SEED = 2026
OUTPUT_DIR = Path("simulation_results/fixedpoint/precision")

# 参考调色板:浮点=槽位1蓝,定点=槽位2橙(通过 CVD 与对比度校验)
COLOR_FLOAT = "#2a78d6"
COLOR_FIXED = "#eb6834"
INK = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#898781",
       "grid": "#e1e0d9", "axis": "#c3c2b7"}
LINK_TITLE = {"ofdm": "OFDM 链路", "sc-fde": "SC 链路"}


def make_params(link):
    """16QAM(NCBPS=4)+ RS(15,11) + AWGN 的公共配置。"""
    params = PHYParams()
    params.update(
        link_mode=link,
        NCBPS=4,                                     # 16QAM
        code_type="RS",
        decode_mode="hard",
        rs_nsym=4, rs_c_exp=4, rs_packet_size=11,   # RS(15,11) over GF(16)
        enable_iq_compensation=False,                # 普通 Pilot-LS/ZF 路径
        enable_multipath=False, enable_cfo=False,    # 纯 AWGN
        enable_iq_imbalance=False, enable_pa=False,
        duration=None,
        sample_length=FRAME_SAMPLE_LENGTH[link],
    )
    return params


def run_link_sweep(link):
    """逐 SNR 点成对仿真,聚合为与 run_comparison_sweep 相同的点结构。"""
    params = make_params(link)
    cfg = {"enable_fixed": True,
           "modules": {name: {"arithmetic_level": "operation"} for name in OPERATION_MODULES[link]}}
    points = []
    for snr in SNR_VALUES:
        params.update(SNRdB=float(snr))
        trial = run_float_fixed_comparison(params, cfg, {"seed": SEED, "range_analysis": False})
        point = {"snr_db": float(snr), "paired_runs": 1}
        for side in ("float", "fixed"):
            values = {field: trial[side][field]
                      for field in ("bit_errors", "bits", "block_errors", "blocks",
                                    "frame_errors", "frames", "missing_bits", "extra_bits")}
            values["ber"] = values["bit_errors"] / values["bits"]
            values["bler"] = values["block_errors"] / values["blocks"]
            values["fer"] = values["frame_errors"] / values["frames"]
            values["ber_interval"] = binomial_interval(values["bit_errors"], values["bits"])
            values["bler_interval"] = binomial_interval(values["block_errors"], values["blocks"])
            values["evm_percent"] = trial[side]["evm"]["percent"]
            point[side] = values
        points.append(point)
        print(f"  [{link}] SNR={snr:>4.1f} dB | 浮点 BER={point['float']['ber']:.3e} "
              f"({point['float']['bit_errors']}/{point['float']['bits']}) | "
              f"定点 BER={point['fixed']['ber']:.3e} "
              f"({point['fixed']['bit_errors']}/{point['fixed']['bits']}) | "
              f"定点 EVM={point['fixed']['evm_percent']:.2f}%")
    return {"link": link, "points": points,
            "snr_loss": snr_loss(points, target=1e-3, metric="ber"),
            "seed": SEED, "snr_values": SNR_VALUES,
            "sample_length": FRAME_SAMPLE_LENGTH[link],
            "operation_modules": OPERATION_MODULES[link],
            "fixed_config": cfg, "phy_params": make_params(link)._params}


def style_axes(ax):
    ax.set_facecolor("#ffffff")
    for spine in ax.spines.values():
        spine.set_color(INK["axis"])
    ax.tick_params(colors=INK["muted"])
    ax.grid(True, which="major", color=INK["grid"], linewidth=0.7)
    ax.grid(True, which="minor", color=INK["grid"], linewidth=0.5, alpha=0.7)


def plot_link(result):
    link = result["link"]
    snrs = [p["snr_db"] for p in result["points"]]
    ber_float = [p["float"]["ber"] for p in result["points"]]
    ber_fixed = [p["fixed"]["ber"] for p in result["points"]]

    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=150)
    # 两条曲线几乎重合:定点(虚线,先画)与浮点(实线,后画)需可同时辨认
    ax.semilogy(snrs, ber_fixed, color=COLOR_FIXED, linewidth=2, linestyle=(0, (5, 3)),
                marker="s", markersize=6.5, markerfacecolor="#ffffff", markeredgewidth=1.6,
                markeredgecolor=COLOR_FIXED, clip_on=False)
    ax.semilogy(snrs, ber_float, color=COLOR_FLOAT, linewidth=2, linestyle="solid",
                marker="o", markersize=7, markerfacecolor="#ffffff", markeredgewidth=1.6,
                markeredgecolor=COLOR_FLOAT, clip_on=False)
    # 直接标注(线端)+ 图例,身份不依赖颜色单独承载;上下错开避免重合
    for name, values, offset in (("浮点(参考)", ber_float, (6, 9)),
                                 ("定点(量化模型)", ber_fixed, (6, -14))):
        ax.annotate(name, xy=(snrs[-1], values[-1]), xytext=offset,
                    textcoords="offset points",
                    va="bottom" if offset[1] > 0 else "top",
                    color=INK["secondary"], fontsize=10)
    handles = [plt.Line2D([], [], color=COLOR_FLOAT, marker="o", markersize=7,
                          markerfacecolor="#ffffff", markeredgewidth=1.6,
                          markeredgecolor=COLOR_FLOAT, linewidth=2, linestyle="solid",
                          label="浮点(golden reference)"),
               plt.Line2D([], [], color=COLOR_FIXED, marker="s", markersize=6.5,
                          markerfacecolor="#ffffff", markeredgewidth=1.6,
                          markeredgecolor=COLOR_FIXED, linewidth=2, linestyle=(0, (5, 3)),
                          label="定点(模块级量化模型)")]
    legend = ax.legend(handles=handles, loc="lower left", frameon=True,
                       edgecolor=(11 / 255, 11 / 255, 11 / 255, 0.10), fontsize=10)
    for text in legend.get_texts():
        text.set_color(INK["secondary"])

    ax.set_title(f"{LINK_TITLE[link]}浮点/定点精度对比", color=INK["primary"], fontsize=13, pad=14)
    ax.text(0.5, 1.012, "16QAM · AWGN · RS(15,11) · 成对共享噪声 · "
            "定点 operation 整数内核 + 默认 Q 格式",
            transform=ax.transAxes, ha="center", va="bottom",
            color=INK["secondary"], fontsize=9.5)
    ax.set_xlabel("SNR (dB)", color=INK["secondary"])
    ax.set_ylabel("误码率 BER", color=INK["secondary"])
    ax.set_xlim(min(snrs) - 0.15, max(snrs) + 0.45)
    values = ber_float + ber_fixed
    positives = [v for v in values if v > 0] or [1e-6]
    ax.set_ylim(10 ** np.floor(np.log10(min(positives))) / 2,
                max(positives) * 3)
    style_axes(ax)
    fig.tight_layout()
    return fig


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for link in ("ofdm", "sc-fde"):
        print(f"=== {LINK_TITLE[link]}(SNR {SNR_VALUES[0]:.0f}-{SNR_VALUES[-1]:.0f} dB)===")
        result = run_link_sweep(link)
        json_path = OUTPUT_DIR / f"{link}_ber_16qam_rs.json"
        json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str),
                             encoding="utf-8")
        fig = plot_link(result)
        fig.savefig(OUTPUT_DIR / f"{link}_ber_16qam_rs.png", bbox_inches="tight")
        plt.close(fig)
        print(f"  已保存 {json_path.name} 与 {link}_ber_16qam_rs.png\n")


if __name__ == "__main__":
    main()

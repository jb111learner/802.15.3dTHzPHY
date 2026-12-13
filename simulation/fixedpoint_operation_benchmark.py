"""Reproducible paired operation-level fixed-point performance measurements.

Uses the UI integer profile, IEEE LDPC(1440,1056), one complete PHY frame per
trial, and identical absolute AWGN realizations for float/fixed. Checkpoints
retain counts, runtime, coverage, failure events and numerical diagnostics.
"""
import argparse
import contextlib
import csv
import io
import json
import multiprocessing as mp
import platform
import time
from pathlib import Path

import numpy as np

from params.PHYParams import PHYParams
from transmitter.DataProcesser import BitStreamProcessor
from simulation.fixedpoint_comparison import run_float_fixed_comparison, binomial_interval, snr_loss
from simulation.fixedpoint_config_bridge import map_numeric_ui_parameters
from simulation.fixedpoint_report import write_json


def setup(link):
    params = PHYParams()
    params.update(link_mode="sc-fde" if link == "sc-fde" else "ofdm", NCBPS=4,
                  code_type="LDPC", ldpc_matrix_type="ieee802153d_1440",
                  ldpc_standard_rate="11/15", ldpc_decode_algorithm="min_sum", ldpc_max_iter=30,
                  enable_awgn=True, enable_multipath=False, enable_cfo=False,
                  enable_iq_imbalance=False, enable_iq_compensation=False,
                  enable_phase_noise=False, enable_pa=False, duration=None, sample_length=1,
                  enable_mimo=link == "mimo")
    if link == "mimo":
        params.update(num_tx=2, num_rx=2, num_spatial_streams=2,
                      subwave_num=256, gi_length=32, oversampling=1,
                      mimo_channel_model="identity", mimo_num_taps=1, mimo_detector="zf")
    frame_bits = BitStreamProcessor(params).frame_bit_num
    if frame_bits % 4:
        raise ValueError("benchmark requires complete 16QAM information-symbol frames")
    params.update(sample_length=frame_bits // 4)
    cfg = map_numeric_ui_parameters({"仿真数值模式": "定点", "IQ补偿": "否",
            "链路模式": {"ofdm": "SISO-OFDM", "sc-fde": "SC", "mimo": "MIMO-OFDM"}[link]})["fixed_point"]
    return params, cfg


def trial(job):
    link, snr, seed = job
    started = time.perf_counter()
    params, cfg = setup(link)
    params.update(SNRdB=snr)
    with contextlib.redirect_stdout(io.StringIO()):
        result = run_float_fixed_comparison(params, cfg, {"seed": seed, "range_analysis": False})
    return {"link": link, "snr_db": snr, "seed": seed,
            "seconds": time.perf_counter() - started,
            "float": result["float"], "fixed": result["fixed"],
            "nmse": result["nmse"], "stimulus": result["stimulus"],
            "fixed_coverage": result["fixed_report"]["coverage"],
            "fixed_diagnostics": result["fixed_report"]["diagnostics"]}


def aggregate(trials):
    points = []
    for snr in sorted({t["snr_db"] for t in trials}):
        group = [t for t in trials if t["snr_db"] == snr]
        point = {"snr_db": snr, "paired_runs": len(group)}
        for side in ("float", "fixed"):
            values = {key: sum(t[side][key] for t in group) for key in (
                "bit_errors", "bits", "block_errors", "blocks", "frame_errors", "frames", "missing_bits", "extra_bits")}
            for metric, numerator, denominator in (("ber", "bit_errors", "bits"), ("bler", "block_errors", "blocks"),
                                                     ("fer", "frame_errors", "frames")):
                values[metric] = values[numerator] / values[denominator]
                values[metric + "_interval"] = binomial_interval(values[numerator], values[denominator])
            evms = [t[side]["evm"]["rms"] for t in group]
            values["evm_rms"] = float(np.sqrt(np.mean(np.square(evms)))) if all(v is not None for v in evms) else None
            values["length_mismatches"] = sum(bool(t[side]["length_mismatch"]) for t in group)
            values["receiver_failures"] = sum(t[side]["receiver_failure"] is not None for t in group)
            point[side] = values
        deltas = np.array([t["fixed"]["ber"] - t["float"]["ber"] for t in group])
        point["paired_ber_delta"] = {"mean": float(deltas.mean())}
        if len(group) > 1:
            rng = np.random.default_rng(94671)
            means = np.mean(deltas[rng.integers(0, len(group), size=(4000, len(group)))], axis=1)
            point["paired_ber_delta"]["bootstrap_95_percentile"] = np.percentile(means, [2.5, 97.5]).tolist()
        points.append(point)
    # A noisy tail can be nonmonotone even when the target-crossing neighborhood
    # is monotone. Preserve the full-curve rejection and label local interpolation.
    crossings = []
    for side in ("float", "fixed"):
        for index in range(len(points)-1):
            if points[index][side]["ber"] >= 1e-3 >= points[index+1][side]["ber"]:
                crossings.append(index)
                break
    local = None
    if len(crossings) == 2:
        window = points[min(crossings):max(crossings)+2]
        local = snr_loss(window, 1e-3)
        local["snr_window_db"] = [p["snr_db"] for p in window]
        local["interpretation"] = "local empirical interpolation; exploratory, not a low-BER qualification"
    return {"points": points, "snr_loss_ber_1e3": snr_loss(points, 1e-3),
            "local_snr_loss_ber_1e3": local,
            "paired_frame_bootstrap_snr_loss": bootstrap_loss(trials),
            "snr_loss_bler_1e1": snr_loss(points, .1, "bler")}


def bootstrap_loss(trials):
    groups = {snr: {t["seed"]: t for t in trials if t["snr_db"] == snr}
              for snr in sorted({t["snr_db"] for t in trials})}
    groups = {snr: group for snr, group in groups.items() if len(group) >= 5}
    if len(groups) < 2:
        return None
    seeds = sorted(set.intersection(*(set(group) for group in groups.values())))
    if len(seeds) < 5:
        return None
    xs = list(groups)
    rates = {side: np.array([[groups[x][s][side]["ber"] for s in seeds] for x in xs])
             for side in ("float", "fixed")}
    def crossing(ys):
        for i in range(len(xs)-1):
            a, b = ys[i:i+2]
            if a >= 1e-3 >= b and b > 0 and a > b:
                return xs[i] + (xs[i+1]-xs[i])*np.log(1e-3/a)/np.log(b/a)
        return None
    rng = np.random.default_rng(76123)
    losses = []
    for _ in range(4000):
        indexes = rng.integers(0, len(seeds), size=len(seeds))
        f = crossing(rates["float"][:, indexes].mean(axis=1))
        q = crossing(rates["fixed"][:, indexes].mean(axis=1))
        if f is not None and q is not None:
            losses.append(q-f)
    return {"paired_seeds": seeds, "resampling_unit": "paired_PHY_frame_seed_shared_across_SNR",
            "resamples": 4000, "valid_resamples": len(losses),
            "conditional_95_percentile_db": np.percentile(losses, [2.5, 97.5]).tolist() if losses else None,
            "note": "exploratory with five independent frames; no claim of formal low-BER validation"}


def summarize(directory):
    reports = {}
    for link in ("sc-fde", "ofdm", "mimo"):
        trials = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((directory / link).glob("trial_*.json"))]
        if not trials:
            continue
        reports[link] = aggregate(trials)
        write_json(directory / link / "summary.json", reports[link])
    write_json(directory / "summary.json", reports)
    with (directory / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["link", "snr_db", "paired_runs", "side", "bits", "bit_errors", "ber", "blocks", "block_errors", "bler", "evm_percent", "length_mismatches", "receiver_failures"])
        for link, report in reports.items():
            for p in report["points"]:
                for side in ("float", "fixed"):
                    v = p[side]
                    writer.writerow([link, p["snr_db"], p["paired_runs"], side, v["bits"], v["bit_errors"], v["ber"],
                                     v["blocks"], v["block_errors"], v["bler"], 100*v["evm_rms"] if v["evm_rms"] is not None else None,
                                     v["length_mismatches"], v["receiver_failures"]])
    plot(reports, directory)
    return reports


def plot(reports, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, len(reports), figsize=(5*len(reports), 10), squeeze=False)
    for column, (link, report) in enumerate(reports.items()):
        for row, metric in enumerate(("ber", "bler", "evm_rms")):
            ax = axes[row, column]
            for side, color in (("float", "#1769aa"), ("fixed", "#d95f02")):
                x = [p["snr_db"] for p in report["points"]]
                y = [p[side][metric] * (100 if metric == "evm_rms" else 1)
                     if p[side][metric] is not None else None for p in report["points"]]
                ax.semilogy(x, [v if v and v > 0 else np.nan for v in y], "o-", color=color, label=side)
                if metric != "evm_rms":
                    zeros = [p for p in report["points"] if p[side][metric] == 0]
                    if zeros:
                        ax.scatter([p["snr_db"] for p in zeros], [p[side][metric+"_interval"]["upper"] for p in zeros],
                                   marker="v", facecolors="none", edgecolors=color, label=side+" zero-error upper bound")
            ax.set(title=link if row == 0 else "", xlabel="SNR (dB)", ylabel="EVM (%)" if metric == "evm_rms" else metric.upper())
            ax.grid(True, which="both", alpha=.25)
            ax.legend(fontsize=7)
    fig.suptitle("16QAM / IEEE LDPC(1440,1056) / AWGN / UI integer profile\nDefault per-module formats; physical channel stays floating point")
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(directory / "comparison.png", dpi=160)
    for column, report in enumerate(reports.values()):
        local = report["local_snr_loss_ber_1e3"]
        if local:
            xs = local["snr_window_db"]
            for row in (0, 1):
                axes[row, column].set_xlim(min(xs)-.25, max(xs)+.5)
    fig.savefig(directory / "waterfall_detail.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--links", nargs="+", choices=["sc-fde", "ofdm", "mimo"], default=["sc-fde", "ofdm", "mimo"])
    parser.add_argument("--snrs", type=float, nargs="+", default=[8, 10, 12])
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=12000)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--plan", type=Path, help="JSON mapping link names to SNR grids")
    parser.add_argument("--output", type=Path, default=Path("simulation_results/fixedpoint/operation_performance_20261212"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for link in args.links:
        params, cfg = setup(link)
        write_json(args.output / link / "configuration.json", {"phy": params._params, "fixed_point": cfg,
                   "python": platform.python_version(), "numpy": np.__version__, "channel": "floating AWGN; paired absolute noise"})
    plan = json.loads(args.plan.read_text(encoding="utf-8")) if args.plan else {link: args.snrs for link in args.links}
    jobs = [(link, float(snr), args.seed+i) for i in range(args.runs)
            for index in range(max(map(len, plan.values()), default=0))
            for link, snrs in plan.items() for snr in snrs[index:index+1]
            if not (args.output / link / f"trial_{snr:g}_{args.seed+i}.json").exists()]
    print(f"Running {len(jobs)} paired trials with {args.workers} workers", flush=True)
    with mp.Pool(args.workers) as pool:
        for result in pool.imap_unordered(trial, jobs):
            link, snr, seed = result["link"], result["snr_db"], result["seed"]
            write_json(args.output / link / f"trial_{snr:g}_{seed}.json", result)
            print(f"{link:6} SNR={snr:g} seed={seed} float={result['float']['ber']:.4g} "
                  f"fixed={result['fixed']['ber']:.4g} bits={result['float']['bits']} seconds={result['seconds']:.1f}", flush=True)
    reports = summarize(args.output)
    for link, report in reports.items():
        loss = report["snr_loss_ber_1e3"]
        local = report["local_snr_loss_ber_1e3"]
        print(link, "BER=1e-3 local empirical loss:", local["loss_db"] if local else None,
              "sampled bracket:", local["loss_interval_db"] if local else None,
              "full-curve statuses:", loss["float_status"], loss["fixed_status"], flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()

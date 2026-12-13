"""Paired precision screening and DSP/LDPC ablation; production defaults stay intact."""
import argparse
from copy import deepcopy
import contextlib
import csv
import io
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from fixedpoint.config import FixedPointConfig
from simulation.fixedpoint_operation_benchmark import setup, aggregate
from simulation.fixedpoint_comparison import run_float_fixed_comparison
from simulation.fixedpoint_report import write_json


BASELINE = Path("simulation_results/fixedpoint/operation_performance_20261212")
DEFAULT_OUTPUT = Path("simulation_results/fixedpoint/precision_sensitivity_20261212")
GRIDS = {"sc-fde": [10.75, 11.25, 14.], "ofdm": [12., 12.6875, 16.], "mimo": [14.5, 15., 20.]}
PROFILES = ("default", "dsp_12_8", "dsp_8_4", "ldpc_6_0", "ldpc_4_0", "dsp_8_4_guarded")
CONTROLS = ("ldpc_only_default", "dsp_float_ldpc")


def configuration(link, profile):
    _, base = setup(link)
    cfg = deepcopy(base)
    if profile.startswith("dsp_") and profile != "dsp_float_ldpc":
        drop = {"dsp_12_8": 4, "dsp_8_4": 8, "dsp_8_4_guarded": 8}[profile]
        reference = BASELINE/link/f"trial_{GRIDS[link][0]:g}_12000.json"
        coverage = json.loads(reference.read_text(encoding="utf-8"))["fixed_coverage"]
        parsed = FixedPointConfig.from_dict(base)
        for name, entry in coverage.items():
            if name.startswith("ldpc.") or not set(entry["levels"]).intersection({"operation", "boundary"}):
                continue
            module = parsed.module_config(name).to_dict()
            for fmt in module["formats"].values():
                removed = min(drop, fmt["fractional_length"])
                fmt["word_length"] -= removed
                fmt["fractional_length"] -= removed
            cfg["modules"][name] = module
        cfg["default_format"] = dict(word_length=16-drop, fractional_length=12-drop)
        if profile == "dsp_8_4_guarded":
            if link != "sc-fde":
                raise ValueError("normalization-coefficient guard is an SC-only control")
            cfg["modules"]["sc.rx.channel_estimation"]["formats"]["coefficient"].update(
                word_length=14, fractional_length=12)
    elif profile in ("ldpc_6_0", "ldpc_4_0"):
        word = 6 if profile == "ldpc_6_0" else 4
        message = {"word_length": word, "fractional_length": 0}
        wide = {"word_length": 14, "fractional_length": 0}
        cfg["modules"]["ldpc.llr"] = {"output_format": message}
        cfg["modules"]["ldpc.decoder"].update(formats={
            "input": message, "message": message, "posterior": wide, "accumulator": wide, "output": wide})
    elif profile == "ldpc_only_default":
        for module in cfg["modules"].values():
            module["enabled"] = False
        for parent in ("tx", "rx", "sc", "ofdm", "mimo", "channel"):
            cfg["modules"][parent] = {"enabled": False}
        cfg["modules"]["ldpc.llr"] = {"enabled": True}
        cfg["modules"]["ldpc.decoder"] = {"enabled": True, "arithmetic_level": "operation"}
    elif profile == "dsp_float_ldpc":
        cfg["modules"]["ldpc.llr"] = {"enabled": False}
        cfg["modules"]["ldpc.decoder"] = {"enabled": False}
    elif profile != "default":
        raise ValueError(profile)
    return FixedPointConfig.from_dict(cfg).to_dict()


def trial(job):
    link, profile, snr, seed = job
    cache = BASELINE/link/f"trial_{snr:g}_{seed}.json"
    if profile == "default" and cache.exists():
        return dict(json.loads(cache.read_text(encoding="utf-8")), profile=profile, status="ok", reused_baseline=True)
    p, _ = setup(link)
    p.update(SNRdB=snr)
    started = time.perf_counter()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            result = run_float_fixed_comparison(p, configuration(link, profile), {"seed": seed, "range_analysis": False})
    except (np.linalg.LinAlgError, OverflowError, ZeroDivisionError) as exc:
        return dict(link=link, profile=profile, snr_db=snr, seed=seed, status="numeric_failure",
                    exception_type=type(exc).__name__, reason=str(exc), seconds=time.perf_counter()-started)
    return dict(link=link, profile=profile, snr_db=snr, seed=seed, status="ok", seconds=time.perf_counter()-started,
                float=result["float"], fixed=result["fixed"], stimulus=result["stimulus"], nmse=result["nmse"],
                fixed_coverage=result["fixed_report"]["coverage"], fixed_diagnostics=result["fixed_report"]["diagnostics"])


def summarize(directory):
    rows = []
    for link in GRIDS:
        for snr in GRIDS[link]:
            golden = {}
            for path in (directory/link/"default").glob(f"trial_{snr:g}_*.json"):
                t = json.loads(path.read_text(encoding="utf-8"))
                golden[t["seed"]] = t
            for profile in PROFILES + CONTROLS:
                group = [json.loads(path.read_text(encoding="utf-8"))
                         for path in sorted((directory/link/profile).glob(f"trial_{snr:g}_*.json"))]
                if not group:
                    continue
                ok = [t for t in group if t["status"] == "ok"]
                failures = [t for t in group if t["status"] != "ok"]
                for t in ok:
                    reference = golden[t["seed"]]
                    assert t["stimulus"]["information_bits_sha256"] == reference["stimulus"]["information_bits_sha256"]
                    assert t["stimulus"]["noise_sha256"] == reference["stimulus"]["noise_sha256"]
                    assert t["float"]["bit_errors"] == reference["float"]["bit_errors"]
                    assert t["float"]["bits"] == reference["float"]["bits"]
                point = aggregate(ok)["points"][0] if ok else {}
                point.update(link=link, profile=profile, snr_db=snr, attempted_runs=len(group),
                             successful_runs=len(ok), numeric_failures=failures)
                point["comparison_valid"] = not failures
                point["overflow_count"] = sum(v["overflow_count"] for t in ok for v in t["fixed_diagnostics"].values())
                point["length_mismatches"] = sum(t[s]["length_mismatch"] for t in ok for s in ("float", "fixed"))
                rows.append(point)
    write_json(directory/"summary.json", rows)
    with (directory/"comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["link", "snr_db", "profile", "attempted_runs", "numeric_failures", "float_errors", "fixed_errors", "bits",
                         "float_ber", "fixed_ber", "float_evm_percent", "fixed_evm_percent", "overflow_count", "length_mismatches"])
        for p in rows:
            f, q = p.get("float", {}), p.get("fixed", {})
            writer.writerow([p["link"], p["snr_db"], p["profile"], p["attempted_runs"], len(p["numeric_failures"]),
                             f.get("bit_errors"), q.get("bit_errors"), f.get("bits"), f.get("ber"),
                             q.get("ber") if p["comparison_valid"] else None,
                             100*f["evm_rms"] if f.get("evm_rms") is not None else None,
                             100*q["evm_rms"] if q.get("evm_rms") is not None else None,
                             p["overflow_count"], p["length_mismatches"]])
    plot(rows, directory)
    return rows


def plot(rows, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    styles = {"default": ("#1769aa", "Default integer"), "dsp_12_8": ("#299d8f", "DSP 12/8"),
              "dsp_8_4": ("#d7263d", "DSP 8/4"), "ldpc_6_0": ("#7b4ab5", "LDPC 6/0"),
              "ldpc_4_0": ("#e68a00", "LDPC 4/0"),
              "dsp_8_4_guarded": ("#8c6d31", "DSP 8/4 + SC coefficient F12")}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for column, link in enumerate(GRIDS):
        gold = sorted((p for p in rows if p["link"] == link and p["profile"] == "default"), key=lambda p:p["snr_db"])
        for row, metric in enumerate(("ber", "evm_rms")):
            ax = axes[row, column]
            def series(points, side, label, color):
                good = [p for p in points if p["comparison_valid"]]
                scale = 100 if metric == "evm_rms" else 1
                ax.semilogy([p["snr_db"] for p in good], [p[side][metric]*scale if p[side][metric] else np.nan for p in good],
                            "o-", color=color, label=label, markersize=4)
                if metric == "ber":
                    zero = [p for p in good if p[side][metric] == 0]
                    if zero:
                        ax.scatter([p["snr_db"] for p in zero], [p[side]["ber_interval"]["upper"] for p in zero],
                                   marker="v", facecolors="none", edgecolors=color)
            series(gold, "float", "Float", "#111111")
            for profile, (color, label) in styles.items():
                ps = sorted((p for p in rows if p["link"] == link and p["profile"] == profile), key=lambda p:p["snr_db"])
                if ps:
                    series(ps, "fixed", label, color)
            ax.set(title=link if row == 0 else "", xlabel="SNR (dB)", ylabel="BER" if row == 0 else "EVM (%)")
            if row == 0:
                ax.set_ylim(1e-6, 1)
            ax.grid(True, which="both", alpha=.25)
            ax.legend(fontsize=7)
    fig.suptitle("Operation-level precision screening / 16QAM / LDPC(1440,1056) / AWGN\n"
                 "DSP profiles preserve integer range and reduce fractional bits in all visited numeric roles; LDPC profiles change LLR/messages only\n"
                 "3 paired seeds per point; triangles are zero-error upper limits; sparse grids do not establish precise SNR loss")
    fig.tight_layout(rect=(0, 0, 1, .88))
    fig.savefig(directory/"precision_comparison.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for link in GRIDS:
        for profile in PROFILES + CONTROLS:
            if profile == "dsp_8_4_guarded" and link != "sc-fde":
                continue
            write_json(args.output/link/profile/"configuration.json", configuration(link, profile))
    jobs = [(link, profile, snr, 12000+i) for i in range(args.runs) for index in range(3)
            for link, grid in GRIDS.items() for snr in grid[index:index+1]
            for profile in PROFILES + (CONTROLS if index == 0 else ())
            if profile != "dsp_8_4_guarded" or link == "sc-fde"
            if not (args.output/link/profile/f"trial_{snr:g}_{12000+i}.json").exists()]
    print("Screening jobs:", len(jobs), flush=True)
    with mp.Pool(args.workers) as pool:
        for t in pool.imap_unordered(trial, jobs):
            write_json(args.output/t["link"]/t["profile"]/f"trial_{t['snr_db']:g}_{t['seed']}.json", t)
            detail = f"BER {t['float']['ber']:.4g}/{t['fixed']['ber']:.4g}" if t["status"] == "ok" else t["reason"]
            print(t["link"], t["profile"], t["snr_db"], t["seed"], t["status"], detail, flush=True)
    rows = summarize(args.output)
    for p in rows:
        print(p["link"], p["snr_db"], p["profile"], "BER", p.get("fixed", {}).get("ber"),
              "numeric_failures", len(p["numeric_failures"]), flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()

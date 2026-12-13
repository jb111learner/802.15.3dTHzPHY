"""Summarize measured low-BER checkpoints without plotting zero BER as a value."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from simulation.fixedpoint_operation_benchmark import summarize
from simulation.fixedpoint_comparison import snr_loss
from simulation.fixedpoint_report import write_json


def analyze(directory):
    reports = summarize(directory)
    result = {"target_ber": 1e-5, "minimum_paired_frames_for_tail": 20, "links": {}}
    audit_path = directory / "measurement_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
    audit.update(paired_trials=0, bits_per_side=0, overflows=0, length_mismatches=0, receiver_failures=0)
    for link, report in reports.items():
        trials = [json.loads(path.read_text(encoding="utf-8")) for path in (directory/link).glob("trial_*.json")]
        audit["paired_trials"] += len(trials)
        audit["bits_per_side"] += sum(t["float"]["bits"] for t in trials)
        audit["overflows"] += sum(d["overflow_count"] for t in trials for d in t["fixed_diagnostics"].values())
        audit["length_mismatches"] += sum(int(t[s]["length_mismatch"]) for t in trials for s in ("float", "fixed"))
        audit["receiver_failures"] += sum(int(t[s]["receiver_failure"] is not None) for t in trials for s in ("float", "fixed"))
        points = [p for p in report["points"] if p["paired_runs"] >= 20]
        for p in points:
            for side in ("float", "fixed"):
                p[side]["frames_with_bit_errors"] = sum(
                    t[side]["bit_errors"] > 0 for t in trials if t["snr_db"] == p["snr_db"])
        crossings = []
        for side in ("float", "fixed"):
            for i in range(len(points)-1):
                if points[i][side]["ber"] >= 1e-5 >= points[i+1][side]["ber"]:
                    crossings.append(i)
                    break
        local = None
        if len(crossings) == 2:
            window = points[min(crossings):max(crossings)+2]
            local = snr_loss(window, 1e-5)
            local["snr_window_db"] = [p["snr_db"] for p in window]
        result["links"][link] = {"points": points, "local_snr_loss_ber_1e5": local,
            "full_tail_snr_loss_ber_1e5": snr_loss(points, 1e-5),
            "interpretation": "Burst errors after LDPC can concentrate in few frames; inspect error-frame counts. "
                              "Zero-error bounds assume independent bits and are count diagnostics, not a formal qualification."}
        if link in audit.get("links", {}):
            audit["links"][link]["local_crossing"] = report["local_snr_loss_ber_1e3"]
            audit["links"][link]["bootstrap"] = report["paired_frame_bootstrap_snr_loss"]
            audit["links"][link]["local_crossing_ber_1e5"] = local
    result["measurement_totals"] = {k: v for k, v in audit.items() if k != "links"}
    write_json(directory / "low_ber_summary.json", result)
    write_json(audit_path, audit)
    with (directory / "low_ber_counts.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["link", "snr_db", "paired_frames", "side", "bits", "bit_errors", "ber",
                         "frames_with_bit_errors", "zero_error_95_upper_limit"])
        for link, report in result["links"].items():
            for p in report["points"]:
                for side in ("float", "fixed"):
                    v = p[side]
                    writer.writerow([link, p["snr_db"], p["paired_runs"], side, v["bits"], v["bit_errors"],
                                     v["ber"], v["frames_with_bit_errors"],
                                     v["ber_interval"]["upper"] if not v["bit_errors"] else None])
    plot(reports, directory)
    return result


def plot(reports, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(reports), figsize=(5.2*len(reports), 4.8), squeeze=False)
    for ax, (link, report) in zip(axes[0], reports.items()):
        points = [p for p in report["points"] if p["paired_runs"] >= 5 and p["snr_db"] < 20]
        dense = [p for p in points if p["paired_runs"] >= 20]
        for side, color, marker in (("float", "#1769aa", "o"), ("fixed", "#d95f02", "s")):
            ax.semilogy([p["snr_db"] for p in points],
                        [p[side]["ber"] if p[side]["ber"] > 0 else np.nan for p in points],
                        marker=marker, color=color, markerfacecolor="none", label=side)
            zeros = [p for p in dense if p[side]["ber"] == 0]
            if zeros:
                ax.scatter([p["snr_db"] for p in zeros], [p[side]["ber_interval"]["upper"] for p in zeros],
                           marker="v", facecolors="none", edgecolors=color,
                           label=side+" zero-error 95% upper limit")
        low = [p["snr_db"] for p in points if 0 < max(p["float"]["ber"], p["fixed"]["ber"]) <= .01]
        if dense:
            ax.set_xlim(min(low)-.1 if low else dense[0]["snr_db"]-.1, dense[-1]["snr_db"]+.125)
        ax.axhline(1e-5, linestyle="--", color="#666666", linewidth=1, label="BER = 1e-5")
        ax.set(title={"sc-fde": "SC-FDE", "ofdm": "SISO-OFDM", "mimo": "MIMO-OFDM (2x2 identity, ZF)"}[link],
               xlabel="SNR (dB)", ylabel="Information BER", ylim=(1e-6, 2e-2))
        ax.grid(True, which="both", alpha=.25)
        ax.legend(fontsize=7, loc="upper right")
    fig.suptitle("16QAM / IEEE LDPC(1440,1056) / AWGN / UI integer profile\n"
                 "Tail points: at least 20 paired PHY frames; triangles are count-based upper limits")
    fig.tight_layout(rect=(0, 0, 1, .88))
    fig.savefig(directory / "ber_to_1e5.png", dpi=180)
    fig.savefig(directory / "ber_to_1e5.svg")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("simulation_results/fixedpoint/operation_performance_20261212"))
    args = parser.parse_args()
    result = analyze(args.output)
    for link, report in result["links"].items():
        for p in report["points"]:
            print(link, p["snr_db"], "runs", p["paired_runs"], "bits", p["float"]["bits"],
                  "errors", p["float"]["bit_errors"], p["fixed"]["bit_errors"],
                  "BER", p["float"]["ber"], p["fixed"]["ber"], flush=True)

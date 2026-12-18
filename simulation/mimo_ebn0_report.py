"""Inspect saved paired BER checkpoints and render overview/waterfall figures."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np

from simulation.mimo_ebn0_evaluation import SCHEMES, SIDES, atomic_json


def render(rows, directory, transmit_energy=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {SCHEMES[0]: "#2166ac", SCHEMES[1]: "#b2182b"}
    xkey = "tx_energy_ebn0_db" if transmit_energy else "ebn0_db"
    maximum = max(r[xkey] for r in rows)
    offset = float(np.mean([r[xkey]-r["ebn0_db"] for r in rows]))
    manifest = json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
    profile = manifest["identity"]["settings"]["profile"]
    formats = ("mixed-precision integer fixed (base W/F=24/18; LDPC messages=12/5)"
               if profile == "q24_18" else "default integer fixed (base W/F=16/12; module formats in manifest)")
    with plt.rc_context({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"}):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for scheme in SCHEMES:
            points = sorted((r for r in rows if r["scheme"] == scheme), key=lambda r: r["ebn0_db"])
            for side, marker, style in (("float", "o", "-"), ("fixed", "s", "--")):
                label = ("2 positions x 2 pol" if scheme == SCHEMES[0] else "4 positions x 1 pol") + " / " + side
                xs = [r[xkey] for r in points]
                ys = [r[side]["ber"] if r[side]["bit_errors"] else np.nan for r in points]
                for axis in axes:
                    axis.semilogy(xs, ys, color=colors[scheme], marker=marker, ls=style,
                                  ms=4.5, lw=1.3, mfc="white" if side == "fixed" else colors[scheme], label=label)
                    for r in points:
                        v = r[side]
                        if v["bit_errors"]:
                            lo, hi = v.get("frame_bootstrap_95", (v["ber_interval"]["lower"], v["ber_interval"]["upper"]))
                            axis.vlines(r[xkey], max(lo, 1e-9), max(hi, 1e-9), color=colors[scheme], lw=.8, alpha=.3)
                        else:
                            axis.scatter(r[xkey], v["ber_interval"]["upper"], marker="v", s=26,
                                         facecolors="white" if side == "fixed" else colors[scheme], edgecolors=colors[scheme])
        axes[0].set(xlim=(min(r[xkey] for r in rows)-.5, maximum+.3), ylim=(1e-8, .6), title="Full measured range")
        axes[1].set(xlim=(34+offset, maximum+.2), ylim=(1e-8, .06), title="Waterfall and rare-error tail")
        for axis in axes:
            axis.set(xlabel="Total transmit-energy Eb/N0 (dB)" if transmit_energy else "Platform Eb/N0 (dB)", ylabel="Post-LDPC information BER")
            axis.axhline(1e-6, color="#666666", lw=1, ls=":")
            axis.text(.02, .04, "Dotted line: BER = 1e-6", transform=axis.transAxes, fontsize=8, color="#555555")
            axis.grid(True, which="both", alpha=.22)
            axis.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0, .08))
        fig.suptitle("Time-domain overloaded six-stream OFDM / 256QAM / standard LDPC 14/15\n"
                     "Float vs " + formats, fontsize=11)
        convention = ("Total TX waveform energy / (information bits x per-port complex noise variance); Fs=B."
                      if transmit_energy else "Per-RX-port platform reference with sync/training/CP overhead; no curve fitting.")
        fig.text(.5, .015, "Points: measured counts; bars: frame bootstrap 95%; triangles: zero-error iid-bit 95% upper bounds.\n" + convention,
                 ha="center", fontsize=8, color="#555555")
        fig.tight_layout(rect=(0, .07, 1, .94))
        stem = "ber_tx_ebn0" if transmit_energy else "ber_waterfall"
        fig.savefig(directory/(stem+".png"), dpi=220)
        fig.savefig(directory/(stem+".pdf"))
        plt.close(fig)


def render_convergence(states, directory):
    if not states:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with plt.rc_context({"font.family": "DejaVu Sans"}):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        for axis, scheme in zip(axes, SCHEMES):
            if scheme not in states:
                axis.set_visible(False)
                continue
            tx_axis, records = states[scheme]
            cumulative_bits = np.cumsum([r["float"]["bits"] for r in records])
            for side, color, style in (("float", "#2166ac", "-"), ("fixed", "#d95f02", "--")):
                errors = np.cumsum([r[side]["bit_errors"] for r in records])
                failures = sum(r[side]["frame_errors"] for r in records)
                rates = np.where(errors > 0, errors/cumulative_bits, np.nan)
                axis.semilogy(cumulative_bits/1e6, rates, color=color, ls=style, lw=1.3,
                              label=f"{side}: {errors[-1]} errors / {failures} error frames")
            geometry = "2 positions x 2 pol" if scheme == SCHEMES[0] else "4 positions x 1 pol"
            axis.set(title=geometry+f"; TX Eb/N0 = {tx_axis:.3f} dB", xlabel="Cumulative information bits (million)",
                     ylabel="Cumulative post-LDPC BER", ylim=(1e-8, 1e-4))
            axis.axhline(1e-6, color="gray", ls=":", lw=1)
            axis.grid(True, which="both", alpha=.22)
            axis.legend(fontsize=8)
        fig.suptitle("Rare-error convergence / platform Eb/N0 = 39.5 dB", fontsize=11)
        fig.text(.5, .015, "Each trial adds one independently seeded frame. Paired float/fixed stimuli; raw cumulative counts, no smoothing.\n"
                 "Downward drifts between error events do not imply zero true BER; assess the number of independent error frames.",
                 ha="center", fontsize=8, color="#555555")
        fig.tight_layout(rect=(0, .07, 1, .94))
        fig.savefig(directory/"ber_convergence.png", dpi=200)
        fig.savefig(directory/"ber_convergence.pdf")
        plt.close(fig)


def inspect(directory):
    rows = json.loads((directory/"summary.json").read_text(encoding="utf-8"))["points"]
    manifest = json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
    seed = manifest["identity"]["settings"]["seed"]
    results = []
    convergence = {}
    for row in rows:
        folder = directory/row["scheme"]/f'eb_{row["ebn0_db"]:.4f}'
        # Use the exact exported prefix if the simulator is still writing trials.
        records = [json.loads((folder/f"trial_{i:06d}.json").read_text(encoding="utf-8")) for i in range(row["runs"])]
        for index, record in enumerate(records):
            if (record["index"] != index or record["seed"] != seed+index or
                    record["scheme"] != row["scheme"] or record["ebn0_db"] != row["ebn0_db"] or
                    record["float"]["bits"] != record["fixed"]["bits"]):
                raise ValueError(f"Checkpoint identity/pairing mismatch at {folder}, trial {index}")
        for side in SIDES:
            for key in ("bits", "bit_errors", "blocks", "block_errors", "frames", "frame_errors", "missing_bits", "extra_bits"):
                if sum(r[side][key] for r in records) != row[side][key]:
                    raise ValueError(f"Summary/raw mismatch at {folder}, {side}.{key}")
        errors = np.array([r["fixed"]["bit_errors"]-r["float"]["bit_errors"] for r in records], dtype=np.int64)
        bits = np.array([r["float"]["bits"] for r in records], dtype=np.int64)
        tx_ebn0 = np.array([10*np.log10(r["nmse"]["tx.waveform"]["reference_energy"] /
                                     (r["float"]["bits"]*r["stimulus"]["noise_power"])) for r in records])
        if not np.all(np.isfinite(tx_ebn0)):
            raise ValueError("Transmit-energy axis requires positive TX energy, bit count and noise variance")
        row["tx_energy_ebn0_db"] = float(np.mean(tx_ebn0))
        row["tx_energy_ebn0_db_range"] = [float(tx_ebn0.min()), float(tx_ebn0.max())]
        row["platform_to_tx_offset_db"] = row["tx_energy_ebn0_db"]-row["ebn0_db"]
        if row["ebn0_db"] == 39.5:
            convergence[row["scheme"]] = row["tx_energy_ebn0_db"], records
        rng = np.random.default_rng(62418)
        delta = np.empty(2000)
        for start in range(0, len(delta), 100):
            indexes = rng.integers(0, len(records), size=(min(100, len(delta)-start), len(records)))
            delta[start:start+len(indexes)] = errors[indexes].sum(axis=1)/bits[indexes].sum(axis=1)
        diagnostics = {}
        for r in records:
            for name, values in r.get("fixed_diagnostics", {}).items():
                if values.get("overflow_count", 0):
                    diagnostics[name] = diagnostics.get(name, 0)+values["overflow_count"]
        results.append(dict(scheme=row["scheme"], ebn0_db=row["ebn0_db"], runs=row["runs"],
                            tx_energy_ebn0_db=row["tx_energy_ebn0_db"], tx_energy_ebn0_db_range=row["tx_energy_ebn0_db_range"],
                            platform_to_tx_offset_db=row["platform_to_tx_offset_db"],
                            bits_per_mode=int(bits.sum()), paired_fixed_minus_float_ber=float(errors.sum()/bits.sum()),
                            paired_frame_bootstrap_95=np.percentile(delta, [2.5, 97.5]).tolist(),
                            nonzero_overflow_counts=diagnostics))
    totals = {}
    for scheme in SCHEMES:
        points = [r for r in rows if r["scheme"] == scheme]
        totals[scheme] = {side: {key: sum(r[side][key] for r in points) for key in
                                 ("bits", "bit_errors", "blocks", "block_errors", "frames", "frame_errors", "missing_bits", "extra_bits")}
                          for side in SIDES}
    atomic_json(directory/"measurement_report.json", dict(totals=totals, paired_points=results,
                notes="Summary counts verified against raw trial prefixes. Paired frame bootstrap is descriptive under adaptive stopping. Zero-error iid-bit limits do not account for coding clusters.",
                transmit_axis="Mean of per-trial 10log10(sum(abs(float_tx_waveform)**2)/(information_bits*per_port_complex_time_noise_variance)); paired modes share this reference. TX energy includes sync/training/CP; Fs=B."))
    with (directory/"statistics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["scheme", "platform_ebn0_db", "tx_energy_ebn0_db", "tx_energy_ebn0_db_min", "tx_energy_ebn0_db_max", "mode", "runs", "bits", "bit_errors", "ber", "frame_bootstrap_lower95",
                         "frame_bootstrap_upper95", "iid_bit_lower95", "iid_bit_upper95", "blocks", "block_errors",
                         "frames", "frame_errors", "missing_bits", "extra_bits", "complete"])
        for r in rows:
            for side in SIDES:
                v = r[side]
                writer.writerow([r["scheme"], r["ebn0_db"], r["tx_energy_ebn0_db"], *r["tx_energy_ebn0_db_range"], side, r["runs"], v["bits"], v["bit_errors"], v["ber"],
                                 *v.get("frame_bootstrap_95", (None, None)), v["ber_interval"]["lower"], v["ber_interval"]["upper"],
                                 v["blocks"], v["block_errors"], v["frames"], v["frame_errors"], v["missing_bits"], v["extra_bits"], r["complete"]])
    render(rows, directory)
    render(rows, directory, transmit_energy=True)
    render_convergence(convergence, directory)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--wait", action="store_true", help="Wait for simulator status=complete before inspecting")
    args = parser.parse_args()
    if args.wait:
        print("Waiting for simulation completion...", flush=True)
        while True:
            status = args.directory/"status.json"
            if status.exists() and json.loads(status.read_text(encoding="utf-8")).get("state") == "complete":
                break
            time.sleep(15)
    print(json.dumps(inspect(args.directory), indent=2))


if __name__ == "__main__":
    main()

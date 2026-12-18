"""Small, reproducible comparison through the platform's dual-polarized route.

Run from the repository root: python -m simulation.polarized_mimo_compare --help
"""
import argparse
import contextlib
import csv
import io
import json
from pathlib import Path
from time import perf_counter

from params.PHYParams import PHYParams
from simulation.SimulationManager import SimulationManager
from transmitter.DataProcesser import BitStreamProcessor
from utils.PolarizedMIMO import SCHEMES, MODEL_NOTE, preset


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schemes", nargs="+", choices=SCHEMES, default=list(SCHEMES))
    parser.add_argument("--snrs", nargs="+", type=float, default=[30., 50.])
    parser.add_argument("--nfft", type=int, default=64)
    parser.add_argument("--cp", type=int, default=4)
    parser.add_argument("--symbols", type=int, default=15)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--numpy-only", action="store_true")
    parser.add_argument("--scramble", action="store_true", help="Enable platform Gold scrambling (slow on long frames)")
    parser.add_argument("--output", type=Path, default=Path("simulation_results/polarized_mimo_preview"))
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {**vars(args), "output": str(args.output), "model_assumptions": MODEL_NOTE,
        "simulation_domain": "frequency_equivalent",
        "zero_error_bound_assumption": "Independent Bernoulli errors; coded bit errors can be correlated. Also inspect block counts.",
        "sampling_note": "Complete frames, independent seeded payloads per run; uncoded and coded payloads differ. "
                         "Zero observed errors are upper bounds, not a measured zero error probability."}
    rows = []
    for scheme in args.schemes:
        p = PHYParams()
        values = preset(scheme)
        values.update(subwave_num=args.nfft, gi_length=args.cp, subframe_ofdm_num=args.symbols,
                      duration=None, sample_length=1, random_seed=args.seed, enable_awgn=True,
                      mimo_use_numba=not args.numpy_only, scramble=args.scramble)
        p.update(**values)
        # sample_length is bytes; use exactly one full information frame.
        bits_per_frame = BitStreamProcessor(p).frame_bit_num
        if bits_per_frame % 8:
            parser.error("information frame length must be byte-aligned")
        p.update(sample_length=bits_per_frame//8)
        manager = SimulationManager(p, output_dir=args.output, save_plots=False)
        for snr in args.snrs:
            bits = errors = blocks = block_errors = 0
            seconds = duration = 0.
            started = perf_counter()
            for run in range(args.runs):
                with contextlib.redirect_stdout(io.StringIO()):
                    out = manager.run_once(dict(SNRdB=snr, random_seed=args.seed+run))["result"]
                counts = out["comparison_metrics"]
                bits += counts["bits"]
                errors += counts["bit_errors"]
                blocks += counts["blocks"]
                block_errors += counts["block_errors"]
                seconds += out["detection_seconds"]
                duration += out["tx_signal"]["duration_seconds"]
            row = dict(scheme=scheme, SNRdB=snr, BER=errors/bits, bits=bits, bit_errors=errors,
                       blocks=blocks, block_errors=block_errors, BLER=block_errors/blocks,
                       zero_error_upper_95=1.-.05**(1./bits) if errors == 0 else None,
                       nominal_phy_rate_bps=out["nominal_phy_rate_bps"],
                       measured_information_rate_bps=bits/duration, detection_seconds=seconds,
                       wall_seconds=perf_counter()-started, EbN0_dB=out["EbN0_dB"])
            row["ldpc_profile"] = out.get("mimo_ldpc_profile")
            row.update(spatial_positions=out.get("spatial_positions"), polarizations=out.get("polarizations"),
                       model_assumptions=out["model_assumptions"])
            rows.append(row)
            (args.output/"summary.json").write_text(json.dumps(dict(config=metadata, results=rows),
                                                             ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"{scheme}: SNR={snr:g} dB BER={errors}/{bits}={errors/bits:.6g}, "
                  f"BLER={block_errors}/{blocks}, detector={seconds:.2f}s", flush=True)
    with (args.output/"summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_ber_plot(rows, args.schemes, args.output/"ber.png")
    return rows


def save_ber_plot(rows, schemes, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                         "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for scheme in schemes:
        points = [r for r in rows if r["scheme"] == scheme]
        line, = ax.semilogy([r["SNRdB"] for r in points],
                           [r["BER"] if r["bit_errors"] else float("nan") for r in points],
                           "o-", label=scheme.replace("dualpol_", ""))
        zeros = [r for r in points if not r["bit_errors"]]
        if zeros:
            ax.scatter([r["SNRdB"] for r in zeros], [r["zero_error_upper_95"] for r in zeros],
                       marker="v", color=line.get_color(), zorder=4)
    ax.set(xlabel="SNR (total transmitted energy / per-port complex noise variance), dB",
           ylabel="Information BER", title="Frequency-equivalent LOS / ideal CSI\n"
           "Triangles: zero-error 95% binomial upper bounds")
    ax.grid(True, which="both", alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()

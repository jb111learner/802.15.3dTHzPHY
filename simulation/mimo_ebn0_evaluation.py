"""Resumable paired time-domain BER/EbN0 measurement for both six-stream PHYs."""
import argparse
import contextlib
import csv
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import io
import json
import math
import os
from pathlib import Path
import time

import numpy as np

SCHEMES = ("dualpol_6stream_soft_ldpc","singlepol_6stream_soft_ldpc")
SIDES = ("float","fixed")


def atomic_json(path,value):
    from simulation.fixedpoint_report import _json_value
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(_json_value(value),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    temp.replace(path)


def parameters(scheme,nfft=64,symbols=15):
    from params.PHYParams import PHYParams
    from transmitter.DataProcesser import BitStreamProcessor
    from utils.PolarizedMIMO import preset
    p = PHYParams()
    values = preset(scheme)
    values.update(mimo_waveform_mode=True,mimo_csi_mode="estimated",subwave_num=nfft,gi_length=4,
                  subframe_ofdm_num=symbols,duration=None,sample_length=1,scramble=False,
                  enable_awgn=True,random_seed=20261214,ldpc_fast_decode=True,mimo_use_numba=True)
    p.update(**values)
    # For 256QAM, sample_length * NCBPS = information bits. Send whole frames.
    p.update(sample_length=BitStreamProcessor(p).frame_bit_num//8)
    return p


def fixed_profile(p,profile="q24_18"):
    from simulation.fixedpoint_config_bridge import map_numeric_ui_parameters
    bits,frac = (16,12) if profile == "q16_12" else (24,18)
    cfg = map_numeric_ui_parameters({"仿真数值模式":"定点","定点字长":bits,"定点小数位":frac},p._params)["fixed_point"]
    if profile == "q16_12":
        return cfg
    if profile != "q24_18":
        raise ValueError("unknown fixed profile")
    for name,module in cfg["modules"].items():
        if name.startswith("ldpc"):
            continue
        module["formats"] = dict(matrix=dict(word_length=40,fractional_length=24),
                                 coefficient=dict(word_length=28,fractional_length=24),
                                 state=dict(word_length=32,fractional_length=22),
                                 noise=dict(word_length=40,fractional_length=32))
    cfg["modules"]["mimo.rx.polarized_detector"]["formats"].update(
        search=dict(word_length=24,fractional_length=18),output=dict(word_length=40,fractional_length=20))
    cfg["modules"]["ldpc.llr"] = dict(output_format=dict(word_length=12,fractional_length=5))
    cfg["modules"]["ldpc.decoder"]["formats"] = {
        k:dict(word_length=24 if k in {"posterior","accumulator","output"} else 12,fractional_length=5)
        for k in ("input","message","posterior","accumulator","output")}
    cfg["modules"]["ldpc.decoder"]["formats"]["coefficient"] = dict(word_length=28,fractional_length=24)
    return cfg


def point_name(scheme,eb):
    return f"{scheme}/eb_{eb:.4f}"


def trial(job):
    from simulation.fixedpoint_comparison import run_float_fixed_comparison
    from utils.PolarizedMIMO import nominal_rate
    from numba import set_num_threads
    set_num_threads(2)
    scheme,eb,index,settings = job
    p = parameters(scheme,settings["nfft"],settings["symbols"])
    seed = settings["seed"]+index
    snr = eb+10*math.log10(nominal_rate(p)/float(p.get("bandwidth")))
    p.update(SNRdB=snr,random_seed=seed)
    cfg = fixed_profile(p,settings["profile"])
    started = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        r = run_float_fixed_comparison(p,cfg,dict(seed=seed,range_analysis=False,include_arrays=index == 0))
    directory = Path(settings["output"])/point_name(scheme,eb)
    directory.mkdir(parents=True,exist_ok=True)
    if index == 0:
        arrays = {side+"_"+key:value for side,stages in r["arrays"].items() for key,value in stages.items()}
        with (directory/"sample_stages.npz.tmp").open("wb") as stream:
            np.savez_compressed(stream,**arrays)
        (directory/"sample_stages.npz.tmp").replace(directory/"sample_stages.npz")
        atomic_json(directory/"parameters.json",dict(phy=r["phy_params"],fixed_point=cfg,
                    fixed_coverage=r["fixed_report"]["coverage"],sample_seed=seed))
    record = dict(scheme=scheme,ebn0_db=eb,snr_db=snr,index=index,seed=seed,
                  wall_seconds=time.perf_counter()-started,stimulus=r["stimulus"],
                  float=r["float"],fixed=r["fixed"],nmse=r["nmse"],
                  fixed_diagnostics=r["fixed_report"]["diagnostics"])
    atomic_json(directory/f"trial_{index:06d}.json",record)
    return record


def aggregate(records,uncertainty=False):
    from simulation.fixedpoint_comparison import binomial_interval
    result = dict(runs=len(records),wall_seconds=sum(r["wall_seconds"] for r in records))
    for side in SIDES:
        keys = ("bits","bit_errors","blocks","block_errors","frames","frame_errors","missing_bits","extra_bits")
        v = {k:sum(r[side][k] for r in records) for k in keys}
        v.update(ber=v["bit_errors"]/v["bits"] if v["bits"] else None,
                 bler=v["block_errors"]/v["blocks"] if v["blocks"] else None,
                 ber_interval=binomial_interval(v["bit_errors"],v["bits"]))
        if uncertainty and len(records) >= 10:
            rng = np.random.default_rng(98021)
            errors = np.array([r[side]["bit_errors"] for r in records])
            bits = np.array([r[side]["bits"] for r in records])
            draws = rng.integers(0,len(records),size=(1000,len(records)))
            rates = errors[draws].sum(axis=1)/bits[draws].sum(axis=1)
            v["frame_bootstrap_95"] = np.percentile(rates,[2.5,97.5]).tolist()
        result[side] = v
    return result


def enough(summary,args):
    if summary["runs"] < args.min_runs or summary["float"]["bits"] < args.min_bits:
        return False
    def satisfied(side):
        v = summary[side]
        return ((v["bit_errors"] >= args.target_errors and v["frame_errors"] >= args.target_error_frames)
                or (v["bit_errors"] == 0 and v["bits"] >= args.zero_bits))
    return all(satisfied(side) for side in SIDES) or summary["float"]["bits"] >= args.max_bits


def export(states,args):
    rows = []
    for (scheme,eb),records in sorted(states.items()):
        if not records:
            continue
        s = aggregate(records,uncertainty=True)
        s.update(scheme=scheme,ebn0_db=eb,complete=enough(s,args))
        rows.append(s)
        atomic_json(Path(args.output)/point_name(scheme,eb)/"summary.json",s)
    atomic_json(Path(args.output)/"summary.json",dict(points=rows,
                interval_note="Bit intervals assume independent Bernoulli errors; frame bootstrap addresses within-run clustering. Adaptive stopping: descriptive uncertainty, not formal qualification."))
    if not rows:
        return
    path = Path(args.output)/"counts.csv"
    with path.open("w",newline="",encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["scheme","ebn0_db","mode","runs","bits","bit_errors","ber","blocks","block_errors","bler","complete"])
        for row in rows:
            for side in SIDES:
                v = row[side]
                writer.writerow([row["scheme"],row["ebn0_db"],side,row["runs"],v["bits"],v["bit_errors"],v["ber"],v["blocks"],v["block_errors"],v["bler"],row["complete"]])
    plot(rows,Path(args.output))


def plot(rows,directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with plt.rc_context({"font.family":"DejaVu Sans","mathtext.fontset":"dejavusans","axes.unicode_minus":False}):
        fig,(ax,bx) = plt.subplots(1,2,figsize=(12,4.8))
        colors = {SCHEMES[0]:"#2166ac",SCHEMES[1]:"#b2182b"}
        for scheme in SCHEMES:
            points = sorted([r for r in rows if r["scheme"] == scheme],key=lambda r:r["ebn0_db"])
            for side,style in (("float","o-"),("fixed","s--")):
                label = ("Dual-pol" if scheme == SCHEMES[0] else "Single-pol")+" / "+side
                xs = [r["ebn0_db"] for r in points]
                ys = [r[side]["ber"] if r[side]["bit_errors"] else np.nan for r in points]
                ax.semilogy(xs,ys,style,color=colors[scheme],ms=4,label=label,lw=1.3)
                bx.semilogy(xs,[r[side]["bler"] if r[side]["block_errors"] else np.nan for r in points],style,color=colors[scheme],ms=4,label=label,lw=1.3)
                for row in points:
                    v = row[side]
                    if v["bit_errors"] == 0:
                        ax.scatter(row["ebn0_db"],v["ber_interval"]["upper"],marker="v",color=colors[scheme],s=28,facecolors="none" if side == "fixed" else colors[scheme])
                    elif "frame_bootstrap_95" in v:
                        lo,hi = v["frame_bootstrap_95"]
                        ax.vlines(row["ebn0_db"],max(lo,1e-9),max(hi,1e-9),color=colors[scheme],alpha=.25,lw=.8)
        for axis,ylabel in ((ax,"Information BER"),(bx,"Code-block error rate")):
            axis.set(xlabel="Platform Eb/N0 (dB), per-RX-port reference, framing included",ylabel=ylabel)
            axis.grid(True,which="both",alpha=.25)
            axis.legend(fontsize=8)
        ax.set_ylim(1e-8,.6)
        ax.axhline(1e-6,color="gray",ls=":",lw=.8)
        fig.suptitle("Paired time-domain six-stream OFDM / standard LDPC 14/15\nTriangles: zero-error binomial upper bounds; no fitted BER points",fontsize=10)
        fig.tight_layout()
        fig.savefig(directory/"ber_ebn0.png",dpi=180)
        fig.savefig(directory/"ber_ebn0.pdf")
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("simulation_results/mimo_ebn0_20261214"))
    parser.add_argument("--ebn0s",type=float,nargs="+",required=True)
    parser.add_argument("--schemes",choices=SCHEMES,nargs="+",default=list(SCHEMES))
    parser.add_argument("--profile",choices=["q16_12","q24_18"],default="q24_18")
    parser.add_argument("--nfft",type=int,default=64)
    parser.add_argument("--symbols",type=int,default=15)
    parser.add_argument("--seed",type=int,default=20261214)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--min-runs",type=int,default=20)
    parser.add_argument("--min-bits",type=int,default=1000000)
    parser.add_argument("--target-errors",type=int,default=500)
    parser.add_argument("--target-error-frames",type=int,default=20)
    parser.add_argument("--zero-bits",type=int,default=20000000)
    parser.add_argument("--max-bits",type=int,default=80000000)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True,exist_ok=True)
    settings = dict(output=str(args.output.resolve()),profile=args.profile,nfft=args.nfft,symbols=args.symbols,seed=args.seed)
    source_files = ["utils/Coder.py","fixedpoint/kernels/matrix.py","fixedpoint/kernels/overloaded.py",
                    "receiver/IntegerOverloadedDetector.py","receiver/PolarizedDetector.py","receiver/MIMOReceiverProcessor.py",
                    "transmitter/MIMOOFDMProcessor.py","simulation/PolarizedLink.py","params/PHYParams.py",
                    "fixedpoint/arithmetic.py","fixedpoint/context.py","fixedpoint/config.py","fixedpoint/kernels/fft.py",
                    "fixedpoint/kernels/ldpc.py","channel/MIMOChannel.py","utils/PolarizedMIMO.py"]
    reference_params = parameters(SCHEMES[0],args.nfft,args.symbols)
    identity = dict(settings={k:v for k,v in settings.items() if k != "output"},
                    fixed_point=fixed_profile(reference_params,args.profile),
                    source_sha256={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in source_files})
    manifest = args.output/"manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8"))["identity"] != identity:
            raise ValueError("Resume refused: PHY/config/source changed. Use a separate output directory.")
    else:
        p = parameters(SCHEMES[0],args.nfft,args.symbols)
        atomic_json(manifest,dict(identity=identity,phy=p._params,fixed_point=fixed_profile(p,args.profile),
                    axis="EbN0 = waveform RX per-port SNR - 10log10(nominal information rate / bandwidth); includes sync/training/CP",
                    frame_complete=True,scramble=False,all_rf_impairments_off_except_awgn=True))
        import shutil
        for name in source_files+["simulation/mimo_ebn0_evaluation.py"]:
            destination = args.output/"source"/name
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(name,destination)
    atomic_json(args.output/"run_plan.json",vars(args))
    states = {}
    next_index = {}
    for scheme in args.schemes:
        for eb in sorted(set(args.ebn0s)):
            key = scheme,eb
            directory = args.output/point_name(scheme,eb)
            records = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(directory.glob("trial_*.json"))]
            states[key] = records
            indexes = sorted(r["index"] for r in records)
            if indexes != list(range(len(indexes))):
                raise ValueError("non-contiguous trial checkpoint sequence")
            next_index[key] = len(records)
    # One in-flight run per point: no overshoot from speculative stopping.
    pending = {}
    active = set()
    last_export = 0.
    from multiprocessing import get_context
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context("spawn")) as pool:
        while True:
            stop_requested = (args.output/"STOP").exists()
            candidates = [] if stop_requested else [key for key,records in states.items() if key not in active and not enough(aggregate(records),args)]
            candidates.sort(key=lambda key:(len(states[key]),key))
            for key in candidates[:max(0,args.workers-len(pending))]:
                job = key+(next_index[key],settings)
                future = pool.submit(trial,job)
                pending[future] = key
                active.add(key)
            if not pending:
                break
            completed,_ = wait(pending,timeout=10,return_when=FIRST_COMPLETED)
            for future in completed:
                key = pending.pop(future)
                active.remove(key)
                record = future.result()
                states[key].append(record)
                next_index[key] += 1
                s = aggregate(states[key])
                print(f"{key[0]} Eb={key[1]:g} runs={s['runs']} bits={s['float']['bits']} "
                      f"BER float={s['float']['ber']:.5g} fixed={s['fixed']['ber']:.5g} complete={enough(s,args)}",flush=True)
            if time.monotonic()-last_export > 30:
                export(states,args)
                last_export = time.monotonic()
                atomic_json(args.output/"status.json",dict(state="running",completed_points=sum(enough(aggregate(r),args) for r in states.values()),total_points=len(states),updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())))
    export(states,args)
    atomic_json(args.output/"status.json",dict(state="interrupted" if stop_requested else "complete",total_points=len(states),updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())))


if __name__ == "__main__":
    main()

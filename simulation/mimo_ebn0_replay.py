"""Replay one checkpoint exactly and archive its intermediate arrays separately."""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from simulation.mimo_ebn0_evaluation import SCHEMES, atomic_json, fixed_profile, parameters, point_name


def replay(directory, scheme, ebn0, index):
    manifest = json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
    settings = manifest["identity"]["settings"]
    for name, expected in manifest["identity"]["source_sha256"].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError("Replay refused: source changed since measurement: "+name)
    source = directory/point_name(scheme, ebn0)/f"trial_{index:06d}.json"
    record = json.loads(source.read_text(encoding="utf-8"))
    if record["seed"] != settings["seed"]+index or record["scheme"] != scheme or record["ebn0_db"] != ebn0:
        raise ValueError("Checkpoint identity does not match replay request")
    p = parameters(scheme, settings["nfft"], settings["symbols"])
    p.update(SNRdB=record["snr_db"], random_seed=record["seed"])
    from numba import set_num_threads
    from simulation.fixedpoint_comparison import run_float_fixed_comparison
    set_num_threads(2)
    with contextlib.redirect_stdout(io.StringIO()):
        result = run_float_fixed_comparison(p, fixed_profile(p, settings["profile"]),
                    dict(seed=record["seed"], range_analysis=False, include_arrays=True))
    if result["stimulus"] != record["stimulus"]:
        raise ValueError("Replay stimulus differs from saved checkpoint")
    for side in ("float", "fixed"):
        for key in ("bits", "bit_errors", "blocks", "block_errors", "frames", "frame_errors", "missing_bits", "extra_bits"):
            if result[side][key] != record[side][key]:
                raise ValueError(f"Replay count mismatch: {side}.{key}")
    target = directory/"replays"/point_name(scheme, ebn0)/f"trial_{index:06d}"
    target.mkdir(parents=True, exist_ok=True)
    arrays = {side+"_"+key: value for side, stages in result.pop("arrays").items() for key, value in stages.items()}
    with (target/"stages.npz.tmp").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    (target/"stages.npz.tmp").replace(target/"stages.npz")
    atomic_json(target/"replay.json", dict(source_checkpoint=str(source.relative_to(directory)),
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), not_added_to_measurement_counts=True,
                stimulus_and_counts_verified=True, comparison=result))
    return dict(path=str(target), seed=record["seed"], float_errors=result["float"]["bit_errors"],
                fixed_errors=result["fixed"]["bit_errors"], not_added_to_measurement_counts=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--scheme", choices=SCHEMES, required=True)
    parser.add_argument("--ebn0", type=float, required=True)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.directory, args.scheme, args.ebn0, args.index), indent=2))


if __name__ == "__main__":
    main()

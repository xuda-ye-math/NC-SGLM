#!/usr/bin/env python3
"""Compute the paper metrics from the generated reference and method summaries."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / "outputs" / "formal_sampling"
REFERENCE_RUN = ROOT / "outputs" / "reference_run"
PAPER_REFERENCE_DRAWS = 200_000
OUTPUT = ROOT / "outputs" / "results"
METHODS = ["CC-SGLM", "SGLM", "CC-SGLD", "SGLD"]
EXPECTED_SEEDS = list(range(202624000, 202624020))
EXPECTED_UPDATES = np.array(
    [10_000, 20_000, 40_000, 100_000, 200_000, 400_000,
     1_000_000, 2_000_000, 4_000_000],
    dtype=np.int64,
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_method(method, dimension, functions):
    folder = FORMAL / method
    files = sorted(folder.glob("group_*.summary.npz"))
    if len(files) != 10:
        raise ValueError(f"{method}: expected ten two-chain summaries, found {len(files)}")
    records = []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            seeds = np.asarray(data["seeds"], dtype=np.int64)
            if seeds.shape != (2,):
                raise ValueError(f"{path}: expected two seeds")
            if not np.array_equal(data["cost_updates"], EXPECTED_UPDATES):
                raise ValueError(f"{path}: accuracy grid changed")
            if int(data["recorded_states"]) != 4_000_000:
                raise ValueError(f"{path}: retained update count changed")
            if int(data["completed_updates"]) != 4_001_000:
                raise ValueError(f"{path}: total update count changed")
            if data["stats_mean"].shape != (2, 2 * dimension + functions):
                raise ValueError(f"{path}: statistic shape changed")
            for index, seed in enumerate(seeds):
                records.append((
                    int(seed),
                    np.asarray(data["stats_mean"][index], dtype=np.float64),
                    np.asarray(data["cost_stats"][:, index], dtype=np.float64),
                ))
    records.sort(key=lambda item: item[0])
    if [item[0] for item in records] != EXPECTED_SEEDS:
        raise ValueError(f"{method}: seeds changed")
    timing = json.loads((folder / "timing.json").read_text())
    if timing["method"] != method or timing["chains"] != 20:
        raise ValueError(f"{method}: invalid timing record")
    return (
        np.stack([item[1] for item in records]),
        np.stack([item[2] for item in records]),
        timing,
    )


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference-run", type=Path, default=REFERENCE_RUN,
        help="NUTS run directory (the --output path used by 02_reference.py)",
    )
    args = parser.parse_args()
    snapshot = args.reference_run / "snapshots" / f"draws_{PAPER_REFERENCE_DRAWS:09d}"
    diagnostics_path = snapshot / "reference_diagnostics.json"
    summary_path = snapshot / "reference_summary.npz"
    for path in (diagnostics_path, summary_path):
        if not path.is_file():
            parser.error(f"Missing {path}. Run or resume 02_reference.py to 200,000 draws per chain.")

    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    diagnostics = json.loads(diagnostics_path.read_text())
    if diagnostics["draws_per_chain"] != PAPER_REFERENCE_DRAWS or diagnostics["chains"] != 4:
        raise ValueError("Expected four NUTS chains with 200,000 draws each")
    if not diagnostics["paper_scale_adequate"]:
        raise ValueError("The reference snapshot did not pass its accuracy criteria")
    with np.load(summary_path, allow_pickle=False) as data:
        reference_variance = np.asarray(data["pixel_variance"], dtype=np.float64)
        reference_observable = np.asarray(data["observable_mean"], dtype=np.float64)
    dimension = len(reference_variance)
    functions = len(reference_observable)
    if (dimension, functions) != (4096, 32):
        raise ValueError("Unexpected reference dimensions")

    t0 = 65 + 50 / 60
    extrapolated_time = {
        "SGLD": t0 * 4_000_000 / 3_400_000,
        "SGLM": t0 * 4_000_000 / 3_100_000,
    }
    metrics, curves = {}, {}
    for method in METHODS:
        stats, curve_stats, timing = load_method(method, dimension, functions)
        pixel_mean = stats[:, :dimension]
        pixel_variance = stats[:, dimension:2 * dimension] - pixel_mean**2
        observable = stats[:, 2 * dimension:]
        expectation_mse = float(np.mean((observable - reference_observable) ** 2))
        variance_rms_percent = float(
            100 * np.sqrt(np.mean((pixel_variance / reference_variance - 1) ** 2))
        )
        elapsed = (
            float(timing["running_time_min"])
            if method.startswith("CC-")
            else float(extrapolated_time[method])
        )
        metrics[method] = {
            "expectation_mse": expectation_mse,
            "relative_variance_rms_percent": variance_rms_percent,
            "per_chain_elapsed_minutes": elapsed,
        }
        rows = []
        for position, updates in enumerate(EXPECTED_UPDATES):
            item = curve_stats[:, position]
            mean = item[:, :dimension]
            variance = item[:, dimension:2 * dimension] - mean**2
            observable = item[:, 2 * dimension:]
            rows.append({
                "retained_updates": int(updates),
                "physical_time": float(updates * config["comparison"]["h"]),
                "component_gradients_per_chain_including_burn": int(
                    (updates + config["comparison"]["burn_updates"])
                    * config["comparison"]["component_gradient_evaluations_per_update"]
                ),
                "expectation_mse": float(
                    np.mean((observable - reference_observable) ** 2)
                ),
                "relative_variance_rms_percent": float(
                    100 * np.sqrt(np.mean((variance / reference_variance - 1) ** 2))
                ),
            })
        curves[method] = rows

    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(
        OUTPUT / "metrics.csv",
        ["method", "expectation_mse", "relative_variance_rms_percent",
         "per_chain_elapsed_minutes"],
        [[method, *metrics[method].values()] for method in METHODS],
    )
    curve_rows = []
    for method in METHODS:
        for row in curves[method]:
            curve_rows.append([method, *row.values()])
    write_csv(
        OUTPUT / "accuracy_curves.csv",
        ["method", "retained_updates", "physical_time",
         "component_gradients_per_chain_including_burn",
         "expectation_mse", "relative_variance_rms_percent"],
        curve_rows,
    )
    comparisons = {}
    target = metrics["CC-SGLM"]
    for method in ["SGLM", "CC-SGLD", "SGLD"]:
        comparisons[method] = {
            "expectation_error_ratio_over_CC-SGLM":
                metrics[method]["expectation_mse"] / target["expectation_mse"],
            "variance_error_ratio_over_CC-SGLM":
                metrics[method]["relative_variance_rms_percent"]
                / target["relative_variance_rms_percent"],
        }
    result = {
        "reference": {
            "chains": 4,
            "draws_per_chain": PAPER_REFERENCE_DRAWS,
            "summary_sha256": sha256(summary_path),
            "diagnostics_sha256": sha256(diagnostics_path),
        },
        "metrics": metrics,
        "comparisons": comparisons,
        "timing": {
            "CC_methods": "complete measured elapsed time",
            "SGLD": "(65 + 50/60) * 4.0/3.4 minutes",
            "SGLM": "(65 + 50/60) * 4.0/3.1 minutes",
            "interpretation": "elapsed time for one chain under the 10-worker, two-chains-per-worker allocation",
        },
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

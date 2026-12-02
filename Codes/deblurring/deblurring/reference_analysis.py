#!/usr/bin/env python3
"""Summarize a verified prefix of a resumable NUTS reference run."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import yaml

from . import core, reference


ROOT = Path(__file__).resolve().parents[1]
CHUNK_RE = re.compile(r"chunk_(\d{9})_(\d{9})\.npz$")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def selected_chunks(output, draws):
    result, expected = [], 0
    for path in sorted((Path(output) / "chunks").glob("chunk_*.npz")):
        match = CHUNK_RE.fullmatch(path.name)
        if not match:
            continue
        start, stop = map(int, match.groups())
        if start != expected:
            raise ValueError(f"Noncontiguous chunk at {path.name}; expected {expected}")
        if stop > draws:
            break
        sidecar = path.with_suffix(".sha256.json")
        metadata = json.loads(sidecar.read_text())
        if metadata["sha256"] != sha256(path):
            raise ValueError(f"Chunk hash mismatch: {path}")
        result.append(path)
        expected = stop
    if expected != draws:
        raise ValueError(f"Requested prefix {draws}, but contiguous data end at {expected}")
    return result


def analyze(output, draws):
    output = Path(output).resolve()
    protocol = yaml.safe_load((ROOT / "config.yaml").read_text())
    paths = selected_chunks(output, int(draws))
    if not paths:
        raise ValueError("No chunks selected")

    blocks, raw_blocks, chunk_hashes = [], [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            blocks.append(np.asarray(data["block_stats"], dtype=np.float64))
            raw_blocks.append(np.asarray(data["raw_block_stats"], dtype=np.float64))
        chunk_hashes.append({"file": path.name, "sha256": sha256(path)})
    blocks = np.concatenate(blocks, axis=1)
    raw_blocks = np.concatenate(raw_blocks, axis=1)
    if blocks.shape[1] < 4:
        raise ValueError("At least four base blocks are required")

    dimension, mean, mu, variance, mcse = reference.moment_summary(blocks)
    _, raw_mean, raw_mu, raw_variance, raw_mcse = reference.moment_summary(raw_blocks)
    if np.any(variance <= 0):
        raise ValueError("Nonpositive adjusted reference variance")

    difference = raw_blocks - blocks
    difference[:, :, dimension:2 * dimension] = (
        raw_blocks[:, :, dimension:2 * dimension]
        - 2 * raw_mu * raw_blocks[:, :, :dimension]
        - blocks[:, :, dimension:2 * dimension]
        + 2 * mu * blocks[:, :, :dimension]
    )
    difference_se = reference.standard_errors(
        difference, np.zeros(dimension, dtype=np.float64), dimension
    )
    difference_value = np.r_[
        raw_mu - mu,
        raw_variance - variance,
        raw_mean[2 * dimension:] - mean[2 * dimension:],
    ]
    difference_z = difference_value / np.maximum(difference_se, 1e-30)

    diagnostics = reference.summarize_diagnostics(paths)
    stability = reference.prefix_stability(blocks)
    relative_variance_mcse = mcse[dimension:2 * dimension] / variance
    observable_mcse = mcse[2 * dimension:]
    rms_observable = float(np.sqrt(np.mean(observable_mcse**2)))
    max_observable = float(np.max(observable_mcse))
    rms_variance = float(np.sqrt(np.mean(relative_variance_mcse**2)))
    max_variance = float(np.max(relative_variance_mcse))
    raw_stein_rms = float(np.sqrt(np.mean(difference_z**2)))
    max_rhat = float(np.max(diagnostics["rank_fold_split_rhat"]))
    min_bulk = float(np.min(diagnostics["bulk_ess"]))
    min_tail = float(np.min(diagnostics["tail_ess"]))
    divergences = int(np.sum(diagnostics["divergence_count"]))
    depth_hits = int(np.sum(diagnostics["tree_depth_saturation_count"]))
    depth_fraction = depth_hits / (int(draws) * int(blocks.shape[0]))
    cfg = protocol["analysis"]
    common = {
        "rank_fold_rhat": max_rhat < float(cfg["rhat_strictly_below"]),
        "functional_ess": min(min_bulk, min_tail)
        >= float(cfg["functional_bulk_and_tail_ess_at_least"]),
        "zero_divergences": divergences == 0,
        "tree_depth": depth_fraction
        <= float(cfg["maximum_tree_depth_saturation_fraction"]),
        "prefix_stability": bool(stability["passed"]),
        "raw_vs_stein": raw_stein_rms
        <= float(cfg["raw_vs_stein_standardized_rms_at_most"]),
    }
    paper_gates = {
        **common,
        "observable_rms_mcse": rms_observable
        <= float(cfg["paper_scale"]["function_rms_mcse_max"]),
        "relative_variance_rms_mcse": rms_variance
        <= float(cfg["paper_scale"]["relative_variance_rms_mcse_max"]),
    }
    strict_gates = {
        **common,
        "observable_rms_mcse": rms_observable
        <= float(cfg["strict"]["function_rms_mcse_max"]),
        "observable_max_mcse": max_observable
        <= float(cfg["strict"]["function_max_mcse_max"]),
        "relative_variance_rms_mcse": rms_variance
        <= float(cfg["strict"]["relative_variance_rms_mcse_max"]),
        "relative_variance_max_mcse": max_variance
        <= float(cfg["strict"]["relative_variance_max_mcse_max"]),
    }

    snapshot = output / "snapshots" / f"draws_{draws:09d}"
    if snapshot.exists() and any(snapshot.iterdir()):
        return json.loads((snapshot / "reference_diagnostics.json").read_text())
    snapshot.mkdir(parents=True, exist_ok=True)
    segments = 4
    segment_length = blocks.shape[1] // segments
    usable = segments * segment_length
    replicate_stats = (
        blocks[:, :usable]
        .reshape(blocks.shape[0], segments, segment_length, -1)
        .mean(2)
        .reshape(-1, blocks.shape[-1])
    )
    model = core.load_model(ROOT / "outputs" / "prepared" / "model.npz")
    temporary = snapshot / "reference_summary.partial.npz"
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            stats_mean=mean,
            pixel_mean=model["map_x"].ravel() + mu,
            pixel_variance=variance,
            observable_mean=mean[2 * dimension:],
            pixel_mean_mcse=mcse[:dimension],
            pixel_variance_mcse=mcse[dimension:2 * dimension],
            observable_mcse=observable_mcse,
            replicate_stats=replicate_stats,
            raw_stats_mean=raw_mean,
            raw_pixel_variance=raw_variance,
            raw_stats_mcse=raw_mcse,
        )
    temporary.replace(snapshot / "reference_summary.npz")
    result = {
        "kernel": "NumPyro NUTS",
        "draws_per_chain": int(draws),
        "chains": int(blocks.shape[0]),
        "base_blocks_per_chain": int(blocks.shape[1]),
        "paper_scale_adequate": bool(all(paper_gates.values())),
        "strict_protocol_adequate": bool(all(strict_gates.values())),
        "paper_scale_gates": paper_gates,
        "strict_protocol_gates": strict_gates,
        "rms_observable_mcse": rms_observable,
        "max_observable_mcse": max_observable,
        "rms_relative_pixel_variance_mcse": rms_variance,
        "max_relative_pixel_variance_mcse": max_variance,
        "raw_vs_stein_standardized_rms": raw_stein_rms,
        "max_rank_fold_rhat": max_rhat,
        "min_bulk_ess": min_bulk,
        "min_tail_ess": min_tail,
        "acceptance_by_chain": diagnostics["acceptance"].tolist(),
        "mean_leapfrog_steps_by_chain": diagnostics["mean_num_steps"].tolist(),
        "divergences_by_chain": diagnostics["divergence_count"].tolist(),
        "tree_depth_saturation_count_by_chain":
            diagnostics["tree_depth_saturation_count"].tolist(),
        "prefix_stability": stability,
        "chunk_hashes": chunk_hashes,
        "reference_summary_sha256": sha256(snapshot / "reference_summary.npz"),
    }
    atomic_json(snapshot / "reference_diagnostics.json", result)
    atomic_json(output / "latest_analysis.json", {
        "draws_per_chain": int(draws),
        "snapshot": str(snapshot),
        "paper_scale_adequate": result["paper_scale_adequate"],
        "strict_protocol_adequate": result["strict_protocol_adequate"],
    })
    return result

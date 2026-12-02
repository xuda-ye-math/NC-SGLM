#!/usr/bin/env python3
"""Run or resume one wall-clock-limited transactional NUTS segment."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import pickle
import platform
import re
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from deblurring import reference, reference_analysis
from deblurring import core

CHUNK_RE = re.compile(r"chunk_(\d{9})_(\d{9})\.npz$")
STOP_REQUESTED = False


def request_stop(signum, frame):
    del frame
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print(f"STOP REQUESTED signal={signum}; finishing current transaction", flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def atomic_pickle(path: Path, value) -> None:
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def atomic_npz(path: Path, arrays: dict) -> None:
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def source_hash() -> str:
    digest = hashlib.sha256()
    for path in [
        ROOT / "config.yaml",
        Path(__file__),
        ROOT / "deblurring/reference_analysis.py",
        ROOT / "deblurring/reference.py",
        ROOT / "deblurring/core.py",
    ]:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def environment_record() -> dict:
    versions = {}
    for name in ["numpy", "scipy", "PyYAML", "jax", "jaxlib", "numpyro"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "hostname": platform.node(),
        "versions": versions,
        "pythonpath": os.environ.get("PYTHONPATH"),
    }


def run_signature(settings: dict) -> str:
    stable = {key: settings[key] for key in [
        "chains", "warmup", "seed", "target_accept", "max_tree_depth",
        "chunk_draws", "base_block_draws", "initial_scale",
        "stats_batch", "chain_method", "transform", "model_sha256",
        "source_sha256", "versions",
    ]}
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()


def quarantine(path: Path, folder: Path) -> None:
    if not path.exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / path.name
    counter = 1
    while destination.exists():
        destination = folder / f"{path.name}.{counter}"
        counter += 1
    path.replace(destination)


def reconcile(output: Path, draws_completed: int) -> list[dict]:
    chunks = output / "chunks"
    quarantine_dir = output / "quarantine" / time.strftime("%Y%m%dT%H%M%S")
    committed = []
    expected = 0
    for path in sorted(chunks.glob("chunk_*.npz")):
        match = CHUNK_RE.fullmatch(path.name)
        if not match:
            continue
        start, stop = map(int, match.groups())
        sidecar = path.with_suffix(".sha256.json")
        if start >= draws_completed or stop > draws_completed:
            quarantine(path, quarantine_dir)
            quarantine(sidecar, quarantine_dir)
            continue
        if start != expected:
            raise RuntimeError(
                f"Missing or reordered committed chunk: expected {expected}, found {path.name}"
            )
        if not sidecar.exists():
            raise RuntimeError(f"Missing hash sidecar for committed chunk {path}")
        metadata = json.loads(sidecar.read_text())
        actual = sha256(path)
        if metadata.get("sha256") != actual:
            raise RuntimeError(f"Hash mismatch for committed chunk {path}")
        if metadata.get("start") != start or metadata.get("stop") != stop:
            raise RuntimeError(f"Sidecar bounds mismatch for {path}")
        committed.append(metadata)
        expected = stop
    if expected != draws_completed:
        raise RuntimeError(
            f"Checkpoint is at {draws_completed}, but verified chunks end at {expected}"
        )
    atomic_json(output / "commit_index.json", {
        "draws_per_chain": draws_completed,
        "chunks": committed,
    })
    return committed


def process_transaction(model, samples, extra, max_tree_depth, base_block,
                        stats_batch, start_draw):
    chains, draws = samples.shape[:2]
    if draws % base_block:
        raise ValueError("Transaction draw count must be divisible by base block")
    block_stats, raw_stats, traces = [], [], []
    for start in range(0, draws, base_block):
        stop = start + base_block
        processed = reference.process_chunk(
            model,
            samples[:, start:stop],
            extra["potential_energy"][:, start:stop] / model["t"].size,
            extra["accept_prob"][:, start:stop],
            extra["num_steps"][:, start:stop],
            extra["diverging"][:, start:stop],
            max_tree_depth,
            stats_batch,
        )
        block_stats.append(processed["block_stats"])
        raw_stats.append(processed["raw_block_stats"])
        traces.append(processed["diagnostic_trace"])
    max_steps = 2 ** int(max_tree_depth)
    return {
        "block_stats": np.stack(block_stats, axis=1),
        "raw_block_stats": np.stack(raw_stats, axis=1),
        "diagnostic_trace": np.concatenate(traces, axis=1),
        "potential_energy_per_dimension":
            np.asarray(extra["potential_energy"], dtype=np.float64) / model["t"].size,
        "accept_prob": np.asarray(extra["accept_prob"], dtype=np.float64),
        "num_steps": np.asarray(extra["num_steps"]),
        "diverging": np.asarray(extra["diverging"], dtype=np.bool_),
        "accept_prob_sum": np.asarray(extra["accept_prob"]).sum(axis=1),
        "num_steps_sum": np.asarray(extra["num_steps"]).sum(axis=1),
        "num_steps_max": np.asarray(extra["num_steps"]).max(axis=1),
        "tree_depth_saturation_count":
            (np.asarray(extra["num_steps"]) >= max_steps - 1).sum(axis=1),
        "divergence_count": np.asarray(extra["diverging"]).sum(axis=1),
        "draw_count": np.asarray(draws, dtype=np.int64),
        "base_block_draws": np.asarray(base_block, dtype=np.int64),
        "start_draw": np.asarray(start_draw, dtype=np.int64),
        "stop_draw": np.asarray(start_draw + draws, dtype=np.int64),
        "chain_ids": np.arange(chains, dtype=np.int64),
    }


def parse_args():
    protocol = yaml.safe_load((ROOT / "config.yaml").read_text())
    sampler = protocol["sampler"]
    storage = protocol["storage"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/reference_run")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--wall-seconds", type=float,
                        default=protocol["reference"]["wall_seconds_per_segment"])
    parser.add_argument("--reserve-seconds", type=float,
                        default=protocol["reference"]["finalization_reserve_seconds"])
    parser.add_argument("--max-draws-per-chain", type=int, default=protocol["reference"]["draws_per_chain"])
    parser.add_argument("--chains", type=int, default=sampler["chains"])
    parser.add_argument("--warmup", type=int, default=sampler["warmup_per_chain"])
    parser.add_argument("--seed", type=int, default=sampler["seed"])
    parser.add_argument("--target-accept", type=float,
                        default=sampler["target_acceptance"])
    parser.add_argument("--max-tree-depth", type=int,
                        default=sampler["maximum_tree_depth"])
    parser.add_argument("--chain-method", choices=["vectorized", "parallel"],
                        default=sampler["chain_method"])
    parser.add_argument("--transform", choices=["matrix", "jax-dct"],
                        default=sampler["transform"])
    parser.add_argument("--initial-scale", type=float, default=sampler["initial_scale"])
    parser.add_argument("--chunk-draws", type=int,
                        default=storage["transaction_draws_per_chain"])
    parser.add_argument("--base-block-draws", type=int,
                        default=storage["base_block_draws"])
    parser.add_argument("--stats-batch", type=int, default=storage["stats_batch"])
    parser.add_argument("--skip-analysis", action="store_true")
    parser.add_argument("--progress-bar", action="store_true")
    return parser.parse_args(), protocol


def main() -> int:
    args, protocol = parse_args()
    segment_started = time.perf_counter()
    if args.chunk_draws < 1 or args.base_block_draws < 1:
        raise SystemExit("Chunk and base-block sizes must be positive")
    if args.chunk_draws % args.base_block_draws:
        raise SystemExit("Chunk draws must be divisible by base-block draws")
    if args.max_draws_per_chain % args.chunk_draws:
        raise SystemExit("Maximum draws must be divisible by chunk draws")
    if args.reserve_seconds < 0 or args.reserve_seconds >= args.wall_seconds:
        raise SystemExit("Invalid finalization reserve")
    if reference.sha256(reference.MODEL_PATH) != reference.MODEL_SHA256:
        raise SystemExit("Frozen model hash mismatch")

    output = args.output.resolve()
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise SystemExit("Output is nonempty; use --resume or a fresh run ID")
    for folder in ["chunks", "checkpoint", "snapshots", "quarantine"]:
        (output / folder).mkdir(parents=True, exist_ok=True)

    env = environment_record()
    settings = {
        "schema_version": 1,
        "chains": args.chains,
        "warmup": args.warmup,
        "seed": args.seed,
        "target_accept": args.target_accept,
        "max_tree_depth": args.max_tree_depth,
        "chunk_draws": args.chunk_draws,
        "base_block_draws": args.base_block_draws,
        "initial_scale": args.initial_scale,
        "stats_batch": args.stats_batch,
        "chain_method": args.chain_method,
        "transform": args.transform,
        "model_sha256": reference.MODEL_SHA256,
        "source_sha256": source_hash(),
        "versions": env["versions"],
    }
    signature = run_signature(settings)
    config_path = output / "run_config.json"
    if config_path.exists():
        old = json.loads(config_path.read_text())
        if old.get("signature") != signature:
            raise SystemExit("Resume configuration, source, or environment mismatch")
    else:
        atomic_json(config_path, {**settings, "signature": signature})
        atomic_json(output / "environment.json", env)
        shutil.copy2(ROOT / "config.yaml", output / "config.yaml")

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    reference.configure_cpu_environment(args.chains)
    jax, jnp, dctn, idctn, MCMC, NUTS = reference.import_jax()
    if jax.default_backend() != "cpu" or not jax.config.jax_enable_x64:
        raise SystemExit("Reference requires JAX CPU float64")
    if args.chain_method == "parallel" and jax.local_device_count("cpu") < args.chains:
        raise SystemExit("Too few JAX CPU devices for parallel chains")

    model = core.load_model(reference.MODEL_PATH)
    operator = core.prepare_reference_B(model, iterations=20)
    potential = reference.make_jax_potential(model, jnp, dctn, idctn, args.transform)
    kernel = NUTS(
        potential_fn=potential,
        target_accept_prob=args.target_accept,
        max_tree_depth=args.max_tree_depth,
        dense_mass=False,
    )
    mcmc = MCMC(
        kernel,
        num_warmup=args.warmup,
        num_samples=args.chunk_draws,
        num_chains=args.chains,
        chain_method=args.chain_method,
        progress_bar=args.progress_bar,
    )

    state_path = output / "checkpoint/state.pkl"
    cumulative = {
        "warmup_seconds": 0.0,
        "sample_seconds": 0.0,
        "postprocess_seconds": 0.0,
        "checkpoint_seconds": 0.0,
        "analysis_seconds": 0.0,
    }
    if state_path.exists():
        with state_path.open("rb") as stream:
            saved = pickle.load(stream)
        if saved["signature"] != signature:
            raise SystemExit("Checkpoint signature mismatch")
        state = saved["state"]
        draws_completed = int(saved["draws_completed"])
        cumulative.update({key: float(saved.get(key, 0.0)) for key in cumulative})
        state = jax.tree_util.tree_map(jnp.asarray, state)
    else:
        if args.resume:
            raise SystemExit("Resume requested but checkpoint is missing")
        state = None
        draws_completed = 0

    committed = reconcile(output, draws_completed)
    if state is None:
        initial = reference.dispersed_initial_states(
            model, args.chains, args.seed, args.initial_scale
        )
        atomic_npz(output / "initial_states.npz", {"initial_z": initial})
        keys = jax.random.split(jax.random.PRNGKey(args.seed), args.chains)
        started = time.perf_counter()
        mcmc.warmup(keys, init_params=jnp.asarray(initial))
        jax.block_until_ready(mcmc.post_warmup_state.z)
        cumulative["warmup_seconds"] += time.perf_counter() - started
        state = mcmc.post_warmup_state
        payload = {
            "state": jax.device_get(state),
            "draws_completed": 0,
            "signature": signature,
            **cumulative,
        }
        atomic_pickle(output / "checkpoint/warmup_state.pkl", payload)
        atomic_pickle(state_path, payload)
        print("WARMUP COMPLETE", round(cumulative["warmup_seconds"], 3), "seconds",
              flush=True)

    chunk_times = []
    milestones = set(int(x) for x in protocol["analysis"]["milestones_per_chain"])
    minimum_free = float(protocol["reference"]["minimum_free_gib_after_projection"]) * 2**30
    segment_index = len(list(output.glob("segment_*.json"))) + 1
    reason = "maximum_draws_reached"

    while draws_completed < args.max_draws_per_chain:
        elapsed = time.perf_counter() - segment_started
        if STOP_REQUESTED:
            reason = "signal_requested"
            break
        if chunk_times:
            recent = max(chunk_times[-3:])
            predicted = 1.25 * max(recent, sum(chunk_times) / len(chunk_times))
        else:
            predicted = 0.0
        if elapsed + predicted + args.reserve_seconds >= args.wall_seconds:
            reason = "wall_reserve_reached"
            break
        usage = shutil.disk_usage(output)
        projected_chunk_bytes = 25 * 1024 * 1024
        if usage.free - projected_chunk_bytes < minimum_free:
            reason = "disk_reserve_reached"
            break

        start_draw = draws_completed
        stop_draw = start_draw + args.chunk_draws
        mcmc.post_warmup_state = state
        started = time.perf_counter()
        mcmc.run(
            state.rng_key,
            init_params=state.z,
            extra_fields=("potential_energy", "accept_prob", "num_steps"),
        )
        samples = np.asarray(jax.device_get(mcmc.get_samples(group_by_chain=True)))
        extra = {
            key: np.asarray(jax.device_get(value))
            for key, value in mcmc.get_extra_fields(group_by_chain=True).items()
        }
        state = mcmc.last_state
        jax.block_until_ready(state.z)
        sample_seconds = time.perf_counter() - started
        cumulative["sample_seconds"] += sample_seconds

        started = time.perf_counter()
        arrays = process_transaction(
            model,
            samples,
            extra,
            args.max_tree_depth,
            args.base_block_draws,
            args.stats_batch,
            start_draw,
        )
        post_seconds = time.perf_counter() - started
        cumulative["postprocess_seconds"] += post_seconds
        del samples, extra

        started = time.perf_counter()
        chunk_path = output / "chunks" / f"chunk_{start_draw:09d}_{stop_draw:09d}.npz"
        atomic_npz(chunk_path, arrays)
        chunk_hash = sha256(chunk_path)
        sidecar = {
            "file": chunk_path.name,
            "sha256": chunk_hash,
            "start": start_draw,
            "stop": stop_draw,
            "bytes": chunk_path.stat().st_size,
            "base_block_draws": args.base_block_draws,
        }
        atomic_json(chunk_path.with_suffix(".sha256.json"), sidecar)
        draws_completed = stop_draw
        payload = {
            "state": jax.device_get(state),
            "draws_completed": draws_completed,
            "signature": signature,
            **cumulative,
        }
        atomic_pickle(state_path, payload)
        committed.append(sidecar)
        atomic_json(output / "commit_index.json", {
            "draws_per_chain": draws_completed,
            "chunks": committed,
        })
        checkpoint_seconds = time.perf_counter() - started
        cumulative["checkpoint_seconds"] += checkpoint_seconds
        # Refresh only the timing metadata after the state and commit index are
        # durable. If interrupted during this refresh, the preceding state is
        # still an exact valid checkpoint; only its timing can lag one chunk.
        payload["checkpoint_seconds"] = cumulative["checkpoint_seconds"]
        atomic_pickle(state_path, payload)
        chunk_total = sample_seconds + post_seconds + checkpoint_seconds
        chunk_times.append(chunk_total)

        progress = {
            "run_id": output.name,
            "draws_completed_per_chain": draws_completed,
            "segment_index": segment_index,
            "segment_elapsed_seconds": time.perf_counter() - segment_started,
            "segment_wall_budget_seconds": args.wall_seconds,
            "finalization_reserve_seconds": args.reserve_seconds,
            "cumulative_timing": cumulative,
            "last_chunk_seconds": chunk_total,
            "mean_chunk_seconds_this_segment": sum(chunk_times) / len(chunk_times),
            "projected_draws_this_segment":
                draws_completed + int(
                    max(0.0, args.wall_seconds - args.reserve_seconds
                        - (time.perf_counter() - segment_started))
                    / max(1e-30, 1.25 * max(chunk_times[-3:]))
                ) * args.chunk_draws,
            "scratch_bytes_used": sum(item["bytes"] for item in committed),
            "scratch_bytes_free": shutil.disk_usage(output).free,
            "last_chunk": sidecar,
            "divergences_last_chunk":
                np.asarray(arrays["divergence_count"]).astype(int).tolist(),
            "tree_depth_hits_last_chunk":
                np.asarray(arrays["tree_depth_saturation_count"]).astype(int).tolist(),
            "reference_operator": operator,
        }
        atomic_json(output / "progress.json", progress)
        print(
            "NUTS",
            draws_completed,
            "sample_s",
            round(sample_seconds, 2),
            "post_s",
            round(post_seconds, 2),
            "commit_s",
            round(checkpoint_seconds, 2),
            flush=True,
        )

        if draws_completed in milestones and not args.skip_analysis:
            started = time.perf_counter()
            analyze = reference_analysis.analyze
            result = analyze(output, draws_completed)
            cumulative["analysis_seconds"] += time.perf_counter() - started
            print(
                "MILESTONE",
                draws_completed,
                "paper_scale",
                result["paper_scale_adequate"],
                "strict",
                result["strict_protocol_adequate"],
                flush=True,
            )

    analysis_result = None
    minimum_analysis_draws = max(4 * args.base_block_draws, args.chunk_draws)
    if not args.skip_analysis and draws_completed >= minimum_analysis_draws:
        snapshot = output / "snapshots" / f"draws_{draws_completed:09d}"
        started = time.perf_counter()
        analyze = reference_analysis.analyze
        analysis_result = analyze(
            output, draws_completed
        )
        cumulative["analysis_seconds"] += time.perf_counter() - started

    segment = {
        "segment_index": segment_index,
        "run_id": output.name,
        "resume": bool(args.resume),
        "stop_reason": reason,
        "draws_per_chain_at_end": draws_completed,
        "segment_elapsed_seconds": time.perf_counter() - segment_started,
        "wall_budget_seconds": args.wall_seconds,
        "cumulative_timing": cumulative,
        "paper_scale_adequate":
            None if analysis_result is None else analysis_result["paper_scale_adequate"],
        "strict_protocol_adequate":
            None if analysis_result is None else analysis_result["strict_protocol_adequate"],
    }
    atomic_json(output / f"segment_{segment_index:03d}.json", segment)
    print(json.dumps(segment, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

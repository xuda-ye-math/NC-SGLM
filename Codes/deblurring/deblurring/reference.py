"""Shared implementation for the formal CPU NumPyro NUTS reference.

JAX is imported only after configure_cpu_environment runs so the requested
host-device count and float64 mode are fixed before backend initialization.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import numpy as np
from scipy.stats import norm, rankdata

from . import core


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "outputs" / "prepared" / "model.npz"
MODEL_SHA256 = "aefa0ea69543f36079ae790d26e4d36cf61bccf124a6ab5c406de8802c83f042"
DIAGNOSTIC_SPECTRAL_AXES = np.linspace(0, 4095, 128, dtype=np.int64)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def configure_cpu_environment(chains):
    """Configure JAX for parallel float64 CPU chains before importing it."""
    os.environ["JAX_ENABLE_X64"] = "1"
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    force = "--xla_force_host_platform_device_count=" + str(chains)
    flags = os.environ.get("XLA_FLAGS", "")
    if "xla_force_host_platform_device_count" not in flags:
        os.environ["XLA_FLAGS"] = (flags + " " + force).strip()


def import_jax():
    try:
        import jax
        import jax.numpy as jnp
        from jax.scipy.fft import dctn, idctn
        from numpyro.infer import MCMC, NUTS
    except ImportError as exc:
        raise SystemExit(
            "JAX/NumPyro are required. Install the pinned environment.yml "
            "in the tested Chongzhi environment. Original error: " + str(exc)
        )
    jax.config.update("jax_enable_x64", True)
    return jax, jnp, dctn, idctn, MCMC, NUTS


def make_jax_potential(model, jnp, dctn, idctn, transform="matrix"):
    e = jnp.asarray(model["e"], dtype=jnp.float64)
    K = jnp.asarray(model["K"], dtype=jnp.float64)
    nu = jnp.asarray(model["nu"], dtype=jnp.float64)
    q = jnp.asarray(model["q"], dtype=jnp.float64)
    delta = jnp.asarray(model["delta"], dtype=jnp.float64)
    rho_e_sum = jnp.asarray(model["rho_e_sum"], dtype=jnp.float64)
    side = int(model["side"])
    k = np.arange(side, dtype=np.float64)[:, None]
    n = np.arange(side, dtype=np.float64)[None, :]
    dct_matrix = np.sqrt(2.0 / side) * np.cos(np.pi / side * (n + 0.5) * k)
    dct_matrix[0] = 1.0 / np.sqrt(side)
    dct_matrix = jnp.asarray(dct_matrix, dtype=jnp.float64)

    def potential(z):
        if transform == "matrix":
            prediction = jnp.matmul(jnp.matmul(dct_matrix.T, K * z), dct_matrix)
        elif transform == "jax-dct":
            prediction = idctn(K * z, type=2, norm="ortho", axes=(-2, -1))
        else:
            raise ValueError("Unknown transform: " + str(transform))
        residual = e - prediction[None, ...]
        denominator = jnp.sqrt(1.0 + (residual / delta) ** 2)
        value = 0.5 * jnp.sum(z * z * nu) + jnp.sum(z * q)
        return value + jnp.sum(residual * residual / (denominator + 1.0)) - rho_e_sum

    return potential


def dispersed_initial_states(model, chains, seed, scale):
    rng = np.random.default_rng(seed + 7919)
    base = np.asarray(model["initial_z"], dtype=np.float64)
    directions = rng.normal(size=(chains,) + base.shape)
    directions -= directions.mean(axis=0, keepdims=True)
    return base[None, ...] + float(scale) * directions


def process_chunk(model, samples, potential_energy, accept_prob, num_steps, diverging,
                  max_tree_depth, stats_batch=16):
    """Produce one all-draw Stein block and declared raw diagnostic traces."""
    chains, draws = samples.shape[:2]
    dimension = model["t"].size
    function_count = 2 * (len(model["probe_axes"]) + len(model["mode_axes"]))
    feature_count = 2 * dimension + function_count
    raw_sum = np.zeros((chains, feature_count), dtype=np.float64)
    adjusted_sum = np.zeros_like(raw_sum)
    normalized_pixels = np.empty((chains, draws, len(model["probe_axes"])), dtype=np.float64)
    functions = np.empty((chains, draws, function_count), dtype=np.float64)
    spectral = samples.reshape(chains, draws, -1)[:, :, DIAGNOSTIC_SPECTRAL_AXES]
    flat = samples.reshape((chains * draws,) + samples.shape[2:])
    for start in range(0, chains * draws, stats_batch):
        stop = min(start + stats_batch, chains * draws)
        z = flat[start:stop]
        _, gradient = core.full_ug(model, z)
        raw, adjusted = core.reference_stats(model, z, gradient)
        chain_index = np.arange(start, stop) // draws
        draw_index = np.arange(start, stop) % draws
        for chain in np.unique(chain_index):
            selected = chain_index == chain
            raw_sum[chain] += raw[selected].sum(axis=0)
            adjusted_sum[chain] += adjusted[selected].sum(axis=0)
        u = core.probe_values(model, z)
        f = np.concatenate((np.cos(u), np.exp(-0.5 * u * u)), axis=-1)
        normalized_pixels[chain_index, draw_index] = u[:, :len(model["probe_axes"])]
        functions[chain_index, draw_index] = f
    diagnostics = np.concatenate((normalized_pixels, functions, spectral,
                                  np.asarray(potential_energy)[..., None]), axis=-1)
    max_steps = 2 ** int(max_tree_depth)
    return {
        "raw_block_stats": raw_sum / draws,
        "block_stats": adjusted_sum / draws,
        "diagnostic_trace": diagnostics,
        "accept_prob_sum": np.asarray(accept_prob).sum(axis=1),
        "num_steps_sum": np.asarray(num_steps).sum(axis=1),
        "num_steps_max": np.asarray(num_steps).max(axis=1),
        "tree_depth_saturation_count": (np.asarray(num_steps) >= max_steps - 1).sum(axis=1),
        "divergence_count": np.asarray(diverging).sum(axis=1),
        "draw_count": np.asarray(draws, dtype=np.int64),
    }


def standard_errors(blocks, mean, dimension):
    influence = blocks.copy()
    influence[:, :, dimension:2 * dimension] -= 2 * mean * blocks[:, :, :dimension]
    chains, number, _ = influence.shape
    estimates = []
    for merge in (1, 2, 4, 8):
        groups = number // merge
        if groups < 2:
            continue
        grouped = influence[:, :groups * merge].reshape(chains, groups, merge, -1).mean(2)
        within = grouped.var(1, ddof=1).mean(0) / (chains * groups)
        between = grouped.mean(1).var(0, ddof=1) / chains
        estimates.append(np.maximum(within, between))
    if not estimates:
        raise ValueError("At least two complete blocks are required for MCSE")
    return np.sqrt(np.maximum.reduce(estimates))


def moment_summary(blocks):
    dimension = (blocks.shape[-1] - 32) // 2
    mean = blocks.mean(axis=(0, 1))
    pixel_mean = mean[:dimension]
    pixel_variance = mean[dimension:2 * dimension] - pixel_mean ** 2
    mcse = standard_errors(blocks, pixel_mean, dimension)
    return dimension, mean, pixel_mean, pixel_variance, mcse


def scalar_rank_diagnostics(chains):
    """Rank/fold split R-hat and bulk/tail ESS for one declared trace."""
    _, draws = chains.shape
    half = draws // 2
    if half < 4:
        return math.nan, math.nan, math.nan

    def split(x):
        return np.concatenate((x[:, :half], x[:, -half:]), axis=0)

    def normalize(x):
        ranks = rankdata(x.reshape(-1), method="average").reshape(x.shape)
        return norm.ppf((ranks - 0.375) / (ranks.size + 0.25))

    def rhat(x):
        within = x.var(axis=1, ddof=1).mean()
        between = x.shape[1] * x.mean(1).var(ddof=1)
        value = ((x.shape[1] - 1) / x.shape[1] * within + between / x.shape[1])
        return float(np.sqrt(value / max(within, 1e-30)))

    def ess(x):
        m, n = x.shape
        centered = x - x.mean(1, keepdims=True)
        transform = np.fft.rfft(centered, n=2 * n, axis=1)
        autocovariance = np.fft.irfft(transform * transform.conj(), n=2 * n, axis=1)[:, :n] / n
        within = x.var(1, ddof=1).mean()
        variance = (n - 1) / n * within + x.mean(1).var(ddof=1)
        rho = 1 - (within - autocovariance.mean(0)) / max(variance, 1e-30)
        rho[0] = 1.0
        pairs = rho[:2 * (n // 2)].reshape(-1, 2).sum(1)
        negative = np.flatnonzero(pairs < 0)
        if len(negative):
            pairs = pairs[:negative[0]]
        pairs = np.minimum.accumulate(pairs)
        tau = max(1.0, -1 + 2 * pairs.sum())
        return float(m * n / tau)

    ranked = split(normalize(chains))
    folded = split(normalize(np.abs(chains - np.median(chains))))
    rank_rhat = max(rhat(ranked), rhat(folded))
    bulk = ess(ranked)
    low = split((chains <= np.quantile(chains, 0.05)).astype(np.float64))
    high = split((chains <= np.quantile(chains, 0.95)).astype(np.float64))
    return rank_rhat, bulk, min(ess(low), ess(high))


def summarize_diagnostics(chunk_paths):
    traces = []
    totals = {key: None for key in ["accept_prob_sum", "num_steps_sum",
                                     "tree_depth_saturation_count", "divergence_count"]}
    draw_count = 0
    num_steps_max = None
    for path in chunk_paths:
        with np.load(path) as data:
            traces.append(np.asarray(data["diagnostic_trace"]))
            count = int(data["draw_count"])
            draw_count += count
            for key in totals:
                value = np.asarray(data[key])
                totals[key] = value.copy() if totals[key] is None else totals[key] + value
            value = np.asarray(data["num_steps_max"])
            num_steps_max = value.copy() if num_steps_max is None else np.maximum(num_steps_max, value)
    trace = np.concatenate(traces, axis=1)
    rhats, bulk, tail = [], [], []
    for index in range(trace.shape[-1]):
        rhat, bulk_ess, tail_ess = scalar_rank_diagnostics(trace[:, :, index])
        rhats.append(rhat)
        bulk.append(bulk_ess)
        tail.append(tail_ess)
    return {
        "rank_fold_split_rhat": np.asarray(rhats),
        "bulk_ess": np.asarray(bulk),
        "tail_ess": np.asarray(tail),
        "acceptance": totals["accept_prob_sum"] / draw_count,
        "mean_num_steps": totals["num_steps_sum"] / draw_count,
        "max_num_steps": num_steps_max,
        "tree_depth_saturation_count": totals["tree_depth_saturation_count"],
        "divergence_count": totals["divergence_count"],
        "diagnostic_draws_per_chain": draw_count,
    }


def prefix_stability(blocks):
    number = blocks.shape[1]
    half = number // 2
    first, second = blocks[:, :half], blocks[:, half:2 * half]
    d1, m1, _, var1, se1 = moment_summary(first)
    d2, m2, _, var2, se2 = moment_summary(second)
    assert d1 == d2
    variance_se = np.sqrt(se1[d1:2*d1] ** 2 + se2[d1:2*d1] ** 2)
    function_se = np.sqrt(se1[2*d1:] ** 2 + se2[2*d1:] ** 2)
    variance_z = np.abs(var2 - var1) / np.maximum(variance_se, 1e-30)
    function_z = np.abs(m2[2*d1:] - m1[2*d1:]) / np.maximum(function_se, 1e-30)
    comparisons = len(variance_z) + len(function_z)
    threshold = float(norm.ppf(1 - 0.05 / (2 * comparisons)))
    return {
        "first_prefix_draws_fraction": 0.5,
        "comparison": "first half versus second half; equivalent to adjacent N versus 2N prefix shift",
        "familywise_normal_threshold": threshold,
        "max_function_standardized_shift": float(function_z.max()),
        "rms_function_standardized_shift": float(np.sqrt(np.mean(function_z ** 2))),
        "max_variance_standardized_shift": float(variance_z.max()),
        "rms_variance_standardized_shift": float(np.sqrt(np.mean(variance_z ** 2))),
        "passed": bool(max(function_z.max(), variance_z.max()) <= threshold),
    }



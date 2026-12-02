"""Deterministically rebuild the frozen 64 x 64 deblurring target."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy.fft import dct
from scipy.ndimage import convolve1d
from scipy.optimize import minimize
from skimage.transform import resize

from . import core


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "camera_original.npy"
INPUT_SHA256 = "65600eb1a3c1bc0f92b6cc3f79713882d71f7a3657ecdd076c2213d93b4e368a"


def rebuild():
    original = np.load(INPUT)
    if hashlib.sha256(INPUT.read_bytes()).hexdigest() != INPUT_SHA256:
        raise ValueError("The frozen camera input has changed")
    side, sigma, noise_sd, delta = 64, 0.8, 0.015, 2.0
    regularization, mass, exposures, seed = 128.0, 0.25, 4, 202611311
    truth = resize(
        original / 255.0, (side, side), order=1,
        anti_aliasing=True, mode="reflect",
    ) - 0.5
    offsets = np.arange(-2, 3)
    weights = np.exp(-offsets**2 / (2 * sigma**2))
    weights /= weights.sum()
    frequencies = np.arange(side)
    h1 = np.sum(
        weights[:, None]
        * np.cos(np.pi * offsets[:, None] * frequencies / side),
        axis=0,
    )
    heig = h1[:, None] * h1[None, :]
    lap1 = 4 * np.sin(np.pi * frequencies / (2 * side)) ** 2
    qeig = mass + regularization * (lap1[:, None] + lap1[None, :])
    blur = core.idct2(heig * core.dct2(truth))
    rng = np.random.default_rng(seed)
    y = blur + rng.normal(0, noise_sd, size=(exposures, side, side))
    corruption_mask = rng.random(y.shape) < 0.01
    y += corruption_mask * rng.normal(0, 0.15, size=y.shape)
    initial = core.idct2(
        heig * core.dct2(y.mean(0)) / (heig**2 + noise_sd**2 * qeig / exposures)
    )
    scale = 1 / np.sqrt(qeig + exposures * 0.8 * heig**2 / noise_sd**2)

    def objective(flat):
        spectral = scale * flat.reshape(side, side)
        residual = (y - core.idct2(heig * spectral)) / noise_sd
        denominator = np.sqrt(1 + (residual / delta) ** 2)
        value = (
            0.5 * np.sum(qeig * spectral * spectral)
            + np.sum(residual * residual / (denominator + 1))
        )
        gradient = scale * (
            qeig * spectral
            - heig * core.dct2(np.sum(residual / denominator, axis=0)) / noise_sd
        )
        return value, gradient.ravel()

    fit = minimize(
        objective,
        (core.dct2(initial) / scale).ravel(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 2000, "gtol": 1e-8, "ftol": 1e-14, "maxcor": 30},
    )
    if not fit.success:
        raise RuntimeError(f"MAP optimization failed: {fit.message}")
    map_x = core.idct2(scale * fit.x.reshape(side, side))
    residual = (y - core.idct2(heig * core.dct2(map_x))) / noise_sd
    mean_weight = float(np.mean((1 + (residual / delta) ** 2) ** -1.5))
    t = 1 / np.sqrt(qeig + exposures * mean_weight * heig**2 / noise_sd**2)
    nu = qeig * t * t
    K = heig * t / noise_sd
    basis_sq = dct(np.eye(side), axis=0, norm="ortho").T**2
    preconditioner_sd = np.sqrt(basis_sq @ (t * t) @ basis_sq.T)
    model = {
        key: value[None]
        for key, value in {
            "truth": truth,
            "map_x": map_x,
            "blur": blur,
            "initial_image": initial,
            "t": t,
            "K": K,
            "nu": nu,
            "preconditioner_sd": preconditioner_sd,
        }.items()
    }
    model.update(
        y=y[:, None],
        e=residual[:, None],
        corruption_mask=corruption_mask[:, None],
        side=np.array(side),
        channels=np.array(1),
        s=np.array(noise_sd),
        delta=np.array(delta),
        qeig=qeig,
        heig=heig,
        q=(qeig * t * core.dct2(map_x))[None],
        initial_z=(core.dct2(initial - map_x) / t)[None],
        probe_axes=np.array(
            [i * side + j for i in [8, 24, 40, 56] for j in [8, 24, 40, 56]]
        ),
        mode_axes=np.array([], dtype=int),
    )
    test = np.random.default_rng(202622101).normal(size=(side, side))
    direct = convolve1d(
        convolve1d(test, weights, axis=0, mode="reflect"),
        weights, axis=1, mode="reflect",
    )
    blur_error = float(np.max(np.abs(direct - core.idct2(heig * core.dct2(test)))))
    if blur_error >= 1e-12:
        raise ValueError("DCT and reflective-convolution blur operators disagree")
    return model, {
        "MAP_iterations": int(fit.nit),
        "blur_operator_error": blur_error,
    }

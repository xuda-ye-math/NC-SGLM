#!/usr/bin/env python3
"""Draw the task illustration and the two-panel accuracy figure."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs" / "results"
FIGURES = RESULTS / "figures"
METHODS = ["CC-SGLM", "SGLM", "CC-SGLD", "SGLD"]
STYLE = {
    "SGLD": ("#4C72B0", "o", "--"),
    "CC-SGLD": ("#4C72B0", "o", "-"),
    "SGLM": ("#C44E52", "v", "--"),
    "CC-SGLM": ("#C44E52", "v", "-"),
}


def save_all(figure, stem):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png", "svg"):
        options = {"dpi": 400} if extension == "png" else {}
        figure.savefig(FIGURES / f"{stem}.{extension}", bbox_inches="tight", **options)


def accuracy_figure():
    with (RESULTS / "accuracy_curves.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 36:
        raise ValueError("Expected four methods times nine accuracy points")
    plt.rcParams.update({
        "font.size": 14,
        "axes.labelsize": 12,
        "legend.fontsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "mathtext.fontset": "cm",
        "font.family": "serif",
    })
    figure, axes = plt.subplots(1, 2, figsize=(7.6, 3.8), sharex=True)
    figure.subplots_adjust(left=0.10, right=0.98, top=0.96, bottom=0.25, wspace=0.30)
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method]
        x = np.array([float(row["physical_time"]) for row in selected])
        values = [
            np.array([float(row["expectation_mse"]) for row in selected]),
            np.array([float(row["relative_variance_rms_percent"]) for row in selected]),
        ]
        color, marker, linestyle = STYLE[method]
        for axis, value in zip(axes, values):
            axis.plot(
                x, value, color=color, marker=marker, linestyle=linestyle,
                markersize=5, linewidth=1.5, label=method, clip_on=False,
            )
    x_ticks = [500 * 2**index for index in range(9)] + [200_000]
    x_labels = ["500", "1k", "2k", "4k", "8k", "16k", "32k", "64k", "128k", "200k"]
    for axis in axes:
        axis.set_xscale("log", base=2)
        axis.set_yscale("log", base=2)
        axis.set_xlim(500, 200_000)
        axis.xaxis.set_major_locator(FixedLocator(x_ticks))
        axis.xaxis.set_major_formatter(FixedFormatter(x_labels))
        axis.minorticks_off()
        axis.tick_params(axis="x", labelsize=8)
        axis.get_xticklabels()[-1].set_ha("left")
        axis.set_xlabel(r"time duration $Nh$")
        axis.grid(True, which="major", color="0.9", linewidth=0.6)
        axis.set_axisbelow(True)
    axes[0].set_ylabel(r"expectation MSE ($\times10^{-5}$)")
    axes[1].set_ylabel("variance RMS error (%)")
    expectation_ticks = [0.5, 1, 2, 5, 10, 20, 50]
    axes[0].yaxis.set_major_locator(
        FixedLocator([value * 1e-5 for value in expectation_ticks])
    )
    axes[0].yaxis.set_major_formatter(
        FixedFormatter(["0.5", "1", "2", "5", "10", "20", "50"])
    )
    axes[1].yaxis.set_major_locator(FixedLocator([1, 2, 4, 8]))
    axes[1].yaxis.set_major_formatter(FixedFormatter(["1", "2", "4", "8"]))
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.015),
        ncol=4, frameon=False, handlelength=1.5, columnspacing=1.2,
    )
    save_all(figure, "deblurring_accuracy")
    plt.close(figure)


def task_figure():
    with np.load(ROOT / "outputs" / "prepared" / "model.npz") as model:
        truth = np.clip(np.asarray(model["truth"])[0] + 0.5, 0, 1)
        observed = np.clip(np.asarray(model["y"])[0, 0] + 0.5, 0, 1)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 12})
    figure = plt.figure(figsize=(6.0, 2.25))
    clean_axis = figure.add_axes([0.03, 0.17, 0.28, 0.74])
    observed_axis = figure.add_axes([0.69, 0.17, 0.28, 0.74])
    middle = figure.add_axes([0.34, 0.17, 0.32, 0.74])
    clean_axis.imshow(truth, cmap="gray", vmin=0, vmax=1)
    observed_axis.imshow(observed, cmap="gray", vmin=0, vmax=1)
    clean_axis.set_title("Clean image", pad=6)
    observed_axis.set_title("Blurred, noisy image", pad=6)
    for axis in (clean_axis, observed_axis, middle):
        axis.set_axis_off()
    middle.annotate(
        "", xy=(0.96, 0.62), xytext=(0.04, 0.62),
        arrowprops={"arrowstyle": "-|>", "linewidth": 1.5, "color": "#2A5783"},
    )
    middle.text(0.5, 0.72, "Blur + add noise", color="#2A5783", ha="center", va="bottom", fontsize=10)
    middle.annotate(
        "", xy=(0.04, 0.36), xytext=(0.96, 0.36),
        arrowprops={"arrowstyle": "-|>", "linewidth": 1.5, "color": "#087365"},
    )
    middle.text(0.5, 0.25, "Deblur", color="#087365", ha="center", va="top", fontsize=10)
    middle.text(0.5, 0.09, "Estimate the clean image",
                ha="center", va="top", fontsize=8)
    figure.text(0.5, 0.015,
                "64 x 64 grayscale image  |  4096 unknown pixels",
                ha="center", va="bottom", fontsize=8)
    save_all(figure, "deblurring_task")
    plt.close(figure)


def main():
    accuracy_figure()
    task_figure()
    print(FIGURES)


if __name__ == "__main__":
    main()

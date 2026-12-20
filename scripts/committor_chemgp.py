#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "chemparseplot[neb,plot]>=1.18.2,<2",
#   "rgpycrumbs>=1.18.2,<2",
#   "numpy>=1.26",
#   "scipy>=1.11",
#   "jax",
# ]
# ///
"""Compare measured LJ38 committors with an IMQ Gaussian process on the log odds."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib
import numpy as np
from scipy.special import expit, logit

matplotlib.use("Agg")
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

os.environ.setdefault("JAX_ENABLE_X64", "True")

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples" / "cosmo-lj38"
OUT = ROOT / "docs" / "ceriotti-figs"
DAY = ("#122e3e", "#3e5862", "#fcfcf8", "#edf1ef")
NIGHT = ("#e1edf4", "#b1cad8", "#101e2a", "#203443")
COLOURS = LinearSegmentedColormap.from_list(
    "commitment", ["#17458a", "#4691bb", "#f4e9c6", "#e88547", "#ac2c23"]
)


def observations():
    """Check frame order against the descriptors consumed by the projection."""
    ts = np.loadtxt(EX / "ts.all", ndmin=2)
    xy = np.loadtxt(EX / "out" / "ts.proj", ndmin=2)
    cv = np.loadtxt(EX / "out" / "ts.cv", ndmin=2)
    if xy.shape != (len(ts), 2) or not np.isfinite(xy).all():
        raise ValueError("Expected two projected coordinates per frame")
    if not np.array_equal(cv, ts[:, 2:12]):
        raise ValueError("Projection input must match the order of the committor measurements")
    pb = ts[:, 1]
    if not np.all((pb >= 0) & (pb <= 1)):
        raise ValueError("Expected the committor in [0, 1]")
    return xy, pb, cv


def fit_log_odds(xy, pb):
    """Fit once and use that surface for the log odds, probabilities and variance."""
    from chemparseplot.plot.neb import plot_landscape_surface

    pick = np.random.default_rng(1).choice(len(pb), min(400, len(pb)), replace=False)
    z = logit(np.clip(pb[pick], 0.001, 0.999))
    low, high = xy.min(axis=0), xy.max(axis=0)
    pad = 0.06 * (high - low)
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=180)
    field = plot_landscape_surface(
        ax, *xy[pick].T, None, None, z, method="imq", project_path=False,
        xlim=(low[0] - pad[0], high[0] + pad[0]),
        ylim=(low[1] - pad[1], high[1] + pad[1]),
        rbf_smooth=0.1 * max(high - low), variance_threshold=0.5,
        color_observations=True, cmap=COLOURS, show_pts=True,
    )
    for grid in (field.values, field.relative_variance):
        if grid is None or not np.isfinite(grid).all():
            raise ValueError("Need a full prediction and relative variance grid")
    ax.set(xlabel=r"$s_1$", ylabel=r"$s_2$", title="Log odds of reaching B first", aspect="equal")
    fig.colorbar(plt.cm.ScalarMappable(field.norm, COLOURS), ax=ax, label=r"$\log[p_B/(1-p_B)]$")
    fig.tight_layout()
    return fig, field, pick


def compare(xy, pb, field, pick, *, colours=DAY):
    """Use identical map limits, aspect ratios and probability scales on both sides."""
    ink, text, paper, panel = colours
    probability = expit(field.values)
    fig = plt.figure(figsize=(12.4, 7.2), facecolor=paper)
    fig.text(0.054, 0.922, "Which basin does the cluster reach?", size=23, weight="bold")
    fig.text(0.945, 0.925, "LJ38   /   TRANSITION STATES", ha="right",
             size=10, weight="bold", color=text)
    fig.text(0.055, 0.867, "Colour gives the probability of reaching basin B first.",
             size=13, color=text)
    axes = [fig.add_axes([x, 0.237, 0.403, 0.492]) for x in (0.075, 0.563)]
    for axis in axes:
        axis.set(xlim=(field.x.min(), field.x.max()), ylim=(field.y.min(), field.y.max()),
                 aspect="equal", xlabel=r"$s_1$", ylabel=r"$s_2$")
        axis.set_facecolor(panel)
        axis.tick_params(length=0, pad=4, labelsize=10)
        axis.spines[:].set_visible(False)
    axes[0].set_title(f"{len(pb):,} measured frames", loc="left", weight="bold", pad=13, size=14)
    axes[1].set_title(f"Gaussian process  /  {len(pick)} training frames",
                      loc="left", weight="bold", pad=13, size=14)
    axes[0].scatter(*xy.T, c=pb, s=10, cmap=COLOURS, vmin=0, vmax=1,
                    linewidths=0.26 if colours == NIGHT else 0.15,
                    edgecolors="#aecbd5" if colours == NIGHT else paper)
    mesh = axes[1].pcolormesh(field.x, field.y, probability, shading="nearest",
                              cmap=COLOURS, vmin=0, vmax=1, rasterized=True)
    axes[1].scatter(*xy[pick].T, s=3, color=ink, edgecolors=paper, linewidths=0.35, zorder=3)
    contours = axes[1].contour(field.x, field.y, field.relative_variance,
                               levels=[0.05, 0.5, 0.95], colors=ink, linestyles="dashed",
                               linewidths=0.85)
    contours.set_path_effects([effects.withStroke(linewidth=1.75, foreground=paper)])
    for label in axes[1].clabel(contours, fmt="%g", fontsize=10, inline_spacing=4):
        label.set_path_effects([effects.withStroke(linewidth=2.4, foreground=paper)])
    cax = fig.add_axes([0.077, 0.117, 0.392, 0.018])
    bar = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=np.linspace(0, 1, 5))
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=10)
    fig.text(0.56, 0.133, "Dashed lines mark relative variance in the log odds.", size=11)
    fig.text(0.56, 0.094, "Beyond the sampled region, the model extrapolates.", size=11, color=text)
    fig.text(0.055, 0.026, "Data adapted from Michele Ceriotti  ·  Statistical methods in atomistic "
             "computer simulations, exercise 5  ·  CC BY-SA 4.0", size=9, color=text)
    return fig, probability


def export_comparison(stem, xy, pb, field, pick):
    """Use a single fitted log-odds surface for print and both screens."""
    for colours in (DAY, NIGHT):
        ink, text, paper, _ = colours
        with plt.rc_context({
            "text.color": ink, "axes.labelcolor": text, "axes.titlecolor": ink,
            "axes.facecolor": paper, "xtick.color": text, "ytick.color": text,
            "pdf.fonttype": 42,
        }):
            fig, prediction = compare(xy, pb, field, pick, colours=colours)
            try:
                if colours == DAY:
                    for extension in (".png", ".pdf"):
                        fig.savefig(stem.with_suffix(extension), dpi=210)
                suffix = "-dark" if colours == NIGHT else ""
                fig.savefig(stem.with_name(f"{stem.name}-web{suffix}.png"), dpi=110)
            finally:
                plt.close(fig)
    return prediction


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT, help="directory for maps and arrays")
    args = parser.parse_args()
    if not (EX / "out" / "ts.proj").is_file():
        parser.error("run examples/cosmo-lj38/run.sh to project the frames")

    from chemparseplot.parse.representation import basin_coordinate

    xy, pb, desc = observations()
    refs = np.loadtxt(EX / "lj38_refs.cv")
    xi = basin_coordinate(desc, refs[0], refs[1])
    print(f"xi vs pB corr {np.corrcoef(xi, pb)[0, 1]:.3f}")
    for n, column in enumerate(xy.T, 1):
        print(f"s{n} vs pB corr {np.corrcoef(column, pb)[0, 1]:.3f}")

    args.out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=170, facecolor="white")
    dots = ax.scatter(*xy.T, c=pb, s=6, cmap=COLOURS, vmin=0, vmax=1, linewidths=0)
    fig.colorbar(dots, ax=ax, fraction=0.046, pad=0.04, label=r"$p_B$")
    ax.set(xlabel=r"$s_1$", ylabel=r"$s_2$", aspect="equal", title="Measured LJ38 committor")
    fig.tight_layout()
    fig.savefig(args.out / "lj38_committor_scatter.png")
    plt.close(fig)

    fig, field, pick = fit_log_odds(xy, pb)
    fig.savefig(args.out / "lj38_committor_chemgp_logit.png")
    plt.close(fig)
    stem = args.out / "lj38_committor_chemgp"
    prediction = export_comparison(stem, xy, pb, field, pick)
    np.savez_compressed(stem.with_suffix(".npz"), frames=xy, measured=pb, training=pick,
                        x=field.x, y=field.y, log_odds=field.values, prediction=prediction,
                        relative_variance=field.relative_variance)
    print(f"{len(pb)} frames, {len(pick)} in the fit, {prediction.size} predictions")


if __name__ == "__main__":
    main()

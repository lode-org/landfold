#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.8", "numpy>=1.26", "chemparseplot[plot]>=1.18.2,<2"]
# ///
"""Plot measured LJ38 cells with four independently projected structures."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from chemparseplot.parse.landfold import load_fes_csv
from chemparseplot.plot.spheres import render_spheres
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"


class Colours(NamedTuple):
    ink: str
    text: str
    teal: str
    rule: str
    paper: str
    grid: str


DAY = Colours("#122e3e", "#3e5862", "#006c70", "#c8d6d6", "#fcfcf8", "#e1e9e6")
NIGHT = Colours("#e1edf4", "#b1cad8", "#7bdacb", "#385464", "#101e2a", "#294553")
SITES = ("lj38_fcc.xyz", "lj38_ico.xyz", "lj38.17.xyz", "lj38.19.xyz")
LABELS = ("FCC minimum", "Icosahedral minimum", "Snapshot 17", "Snapshot 19")


def edges(centers):
    """Recover the edges of a Landfold grid from its printed bin centers."""
    step = (centers[-1] - centers[0]) / (len(centers) - 1)
    np.testing.assert_allclose(np.diff(centers), step, rtol=0, atol=1.1e-8)
    return np.linspace(centers[0] - step / 2, centers[-1] + step / 2, len(centers) + 1)


def measurements():
    grid = load_fes_csv(OUT / "fes.csv")
    sample = np.loadtxt(ROOT / "ts.all")
    xy = np.loadtxt(OUT / "ts.proj")
    pb = sample[:, 1]
    if xy.shape != (len(pb), 2) or not np.all((0 <= pb) & (pb <= 1)):
        raise ValueError("Need one projection and committor in [0, 1] per frame")
    np.testing.assert_array_equal(np.loadtxt(OUT / "ts.cv"), sample[:, 2:12])
    bins = (edges(grid.y), edges(grid.x))
    count, _, _ = np.histogram2d(xy[:, 1], xy[:, 0], bins=bins)
    total, _, _ = np.histogram2d(xy[:, 1], xy[:, 0], bins=bins, weights=pb)
    if count.sum() != len(pb):
        raise ValueError("The FES extent excludes sample points")
    np.testing.assert_allclose(grid.density / grid.density.sum(), count / len(pb), rtol=1e-7)
    mean = np.divide(total, count, out=np.full_like(count, np.nan), where=count > 0)
    refs = np.loadtxt(OUT / "allrefs.proj")
    cv = np.loadtxt(OUT / "allrefs.cv")
    np.testing.assert_allclose(cv[:2], np.loadtxt(ROOT / "lj38_refs.cv"), rtol=1e-6)
    return grid, bins, count, pb, mean, refs, cv


def rule(fig, colours, x0, x1, y):
    fig.add_artist(Line2D([x0, x1], [y, y], transform=fig.transFigure, color=colours.rule, lw=0.8))


def pin(surface, x, y, letter, colours):
    pins = dict(boxstyle="circle,pad=0.36", facecolor=colours.ink,
                edgecolor=colours.paper, linewidth=1.2)
    surface.text(x, y, letter, ha="center", va="center", color=colours.paper,
                 weight="bold", fontsize=10, bbox=pins)


def structure(fig, i, fingerprint, colours):
    """Draw all structures at one physical scale and use shared ordinate limits."""
    left = 0.529 + (i % 2) * 0.232
    top = 0.804 - (i // 2) * 0.334
    pin(fig, left + 0.010, top, "1234"[i], colours)
    fig.text(left + 0.029, top, LABELS[i], va="center", weight="bold", fontsize=13)
    xyz = np.loadtxt(ROOT / SITES[i], skiprows=2, usecols=(1, 2, 3))
    if xyz.shape != (38, 3):
        raise ValueError(f"{SITES[i]} must contain 38 sites")
    ax = fig.add_axes([left - 0.012, top - 0.231, 0.121, 0.198])
    ax.set_axis_off()
    ax.imshow(render_spheres(xyz, width=5.8, size=520, radii=0.535, colors="#63b9c3"))
    bars = fig.add_axes([left + 0.117, top - 0.202, 0.086, 0.151])
    bars.set_facecolor(colours.paper)
    bars.bar(np.arange(4, 14), fingerprint, color=colours.teal, width=0.74, zorder=2)
    bars.set(xticks=[4, 7, 10, 13], yticks=[0, 12, 24], ylim=(0, 25), xlim=(3.4, 13.6))
    bars.tick_params(labelsize=9, length=0, pad=4)
    bars.grid(axis="y", color=colours.rule, lw=0.7)
    bars.spines[:].set_visible(False)
    bars.set_xlabel("Coordination", fontsize=9, labelpad=5)
    peak = np.argmax(fingerprint)
    fig.text(left + 0.010, top - 0.274,
             f"Peak at {peak + 4} neighbours   /   {fingerprint[peak]:.1f} weighted sites",
             color=colours.text, fontsize=10)


def _draw(data, committor, colours):
    grid, (ey, ex), count, pb, mean, refs, cv = data
    if committor:
        title = "Which basin does the cluster reach?"
        question = "Probability of reaching B first"
        palette = ["#17458a", "#4691bb", "#e7d9b4", "#e88547", "#ac2c23"]
        values, high, ticks = mean, 1.0, np.linspace(0, 1, 5)
        scale = r"Cell mean of $p_B$"
        detail = f"{np.count_nonzero((pb >= 0.4) & (pb <= 0.6)):,} frames with 0.4 ≤ $p_B$ ≤ 0.6"
    else:
        title = "Where do the structures cluster?"
        question = "Relative cost from sample counts"
        palette = ["#231652", "#64449b", "#147d9a", "#28ab8f", "#ddd04c"]
        values = grid.free_energy
        high = np.ceil(np.nanmax(values) * 10) / 10
        ticks = np.linspace(0, high, 5)
        scale = r"$-kT\,\ln(\rho/\rho_{\max})$  /  $\epsilon$"
        detail = f"{np.count_nonzero(count):,} occupied cells   /   kT = {grid.kt:g} ε"

    fig = plt.figure(figsize=(15, 9.2), facecolor=colours.paper)
    fig.text(0.048, 0.948, "LENNARD–JONES 38     /     TRANSITION-STATE ENSEMBLE", color=colours.teal,
             weight="bold", fontsize=11)
    fig.text(0.958, 0.948, f"SKETCH-MAP     /     {len(pb):,} FRAMES", ha="right",
             color=colours.teal, weight="bold", fontsize=11)
    fig.text(0.046, 0.878, title, size=29, family="DejaVu Serif")
    rule(fig, colours, 0.048, 0.958, 0.848)
    fig.text(0.048, 0.804, question, va="center", weight="bold", fontsize=14)
    ax = fig.add_axes([0.048, 0.187, 0.433, 0.596], facecolor=colours.paper)
    if colours == NIGHT:
        # Sparse cells must stand out from the unoccupied part of the map.
        if committor:
            palette = ["#508de1", "#78b7d5", "#e7d9b4", "#ed9862", "#ec5f4f"]
        else:
            palette = ["#8269cf", "#a372c0", "#309fbb", "#30bf9c", "#ddd04c"]
    cmap = LinearSegmentedColormap.from_list("sample", palette)
    mesh = ax.pcolormesh(ex, ey, np.ma.masked_invalid(values), cmap=cmap,
                         vmin=0.0, vmax=high, rasterized=True, zorder=2)
    # Keep both the reference minima and the two metadynamics frames in view.
    ax.set_aspect("equal", adjustable="box")
    ax.set(xlim=(-14.2, 14.2), ylim=(-12, 12), xticks=np.arange(-10, 11, 5),
           yticks=np.arange(-10, 11, 5), xlabel="Sketch-map 1", ylabel="Sketch-map 2")
    ax.grid(color=colours.grid, lw=0.75)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=4, labelsize=10)
    for letter, (x, y) in zip("1234", refs, strict=True):
        pin(ax, x, y, letter, colours)

    cax = fig.add_axes([0.062, 0.092, 0.219, 0.016])
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=ticks)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=9, pad=4)
    fig.text(0.298, 0.094, scale, size=12, weight="bold")
    for i, fp in enumerate(cv):
        structure(fig, i, fp, colours)
    rule(fig, colours, 0.529, 0.958, 0.502)
    rule(fig, colours, 0.529, 0.958, 0.155)
    fig.text(0.529, 0.113, detail, size=12, weight="bold")
    fig.text(0.529, 0.077, "Blank cells have no observations. Numbers mark independent projections.",
             size=10, color=colours.text)
    fig.text(0.048, 0.022,
             "Data adapted from Michele Ceriotti  ·  Statistical methods in atomistic computer simulations, exercise 5  ·  CC BY-SA 4.0",
             color=colours.text, size=9)
    name = "lj38_committor" if committor else "lj38_fes"
    try:
        if colours == DAY:
            for ext in ("svg", "pdf", "png"):
                fig.savefig(OUT / f"{name}.{ext}", dpi=200)
        suffix = "-dark" if colours == NIGHT else ""
        fig.savefig(OUT / f"{name}-web{suffix}.png", dpi=105)
    finally:
        plt.close(fig)


def draw(committor=False):
    """Share bin counts, cell means and limits between the two web figures."""
    data = measurements()
    for colours in (DAY, NIGHT):
        with plt.rc_context({
            "font.family": "DejaVu Sans", "text.color": colours.ink,
            "axes.labelcolor": colours.text, "axes.facecolor": colours.paper,
            "xtick.color": colours.text, "ytick.color": colours.text,
            "axes.labelsize": 11, "axes.labelpad": 6,
            "pdf.fonttype": 42, "svg.fonttype": "none",
        }):
            _draw(data, committor, colours)
    print(f"{len(data[3])} observations, {np.count_nonzero(data[2])} occupied cells")


def main(committor=False):
    draw(committor)


if __name__ == "__main__":
    main()

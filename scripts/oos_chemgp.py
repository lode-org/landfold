#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "chemparseplot[neb,plot]>=1.19.0,<2",
#   "rgpycrumbs>=1.19.0,<2",
#   "numpy>=1.26",
#   "scipy>=1.11",
#   "jax",
# ]
# ///
"""Extrapolate the LJ38 occupancy cost and save the uncertainty on the same grid."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
os.environ.setdefault("JAX_ENABLE_X64", "True")

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples" / "cosmo-lj38"
OUT = ROOT / "docs" / "ceriotti-figs"


def _save_dark(fig, path, **options):
    """Draw the same artists and colour scale on a dark page."""
    from matplotlib.collections import PathCollection
    from matplotlib.patches import StepPatch

    from chemparseplot.plot.theme import RUHI_DARK_THEME, apply_axis_theme

    theme = RUHI_DARK_THEME
    for label in fig.texts:
        label.set_color(theme.textcolor)
    for axis in fig.axes:
        apply_axis_theme(axis, theme)
        if title := axis.get_title(loc="left"):
            axis.set_title(title, loc="left", pad=10, color=theme.textcolor)
        for line in (*axis.get_xgridlines(), *axis.get_ygridlines()):
            line.set_color(theme.gridcolor)
        for layer in axis.collections:
            if isinstance(layer, PathCollection) and layer.get_array() is not None:
                layer.set_linewidth(0.5)
        for patch in axis.patches:
            if isinstance(patch, StepPatch):
                patch.set_color("#60d4c6")
        for label in axis.texts:
            label.set_color(theme.textcolor)
            if box := label.get_bbox_patch():
                box.set_facecolor(theme.facecolor)
    fig.savefig(path, facecolor=theme.facecolor, **options)


def _save_cells(fes, out):
    """Compare the measured grid with an inverse-distance interpolation."""
    import matplotlib.pyplot as plt

    from chemparseplot.plot.fes import plot_fes_grid
    from chemparseplot.plot.landfold import plot_fes

    grid = plot_fes_grid(fes, title="LJ38   /   Transition-state sample")
    grid.savefig(out / "grid.png", dpi=240)
    # The lowest measured cost is almost black. Give empty bins a separate colour.
    mesh = grid.axes[0].collections[0]
    mesh.set_cmap(mesh.get_cmap().with_extremes(bad="#456677"))
    _save_dark(grid, out / "grid-dark.png", dpi=240)
    plt.close(grid)

    density = plot_fes(
        fes, method="idw", clabel="Occupancy cost (reduced units)", show_pts=True
    )
    density.savefig(out / "density.png", dpi=170, bbox_inches="tight")
    _save_dark(density, out / "density-dark.png", dpi=170, bbox_inches="tight")
    plt.close(density)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT, help="directory for the fitted map")
    parser.add_argument(
        "--previews",
        action="store_true",
        help="draw the measured grid, interpolation and fitted map for light and dark pages",
    )
    args = parser.parse_args()
    csv = EX / "out" / "fes.csv"
    proj = EX / "out" / "allrefs.proj"
    if not csv.is_file() or not proj.is_file():
        parser.error("run examples/cosmo-lj38/run.sh to produce fes.csv and allrefs.proj")

    from chemparseplot.parse.landfold import load_fes_csv
    from chemparseplot.plot.landfold import plot_fes
    from chemparseplot.plot.neb import SurfaceFitConfig

    refs = np.loadtxt(proj, ndmin=2)
    if refs.shape != (4, 2) or not np.isfinite(refs).all():
        raise ValueError("Expected four projected structures in the order of allrefs.cv")
    points = {"FCC": tuple(refs[0]), "Icosahedral": tuple(refs[1])}
    fes = load_fes_csv(csv)
    fig, field = plot_fes(
        fes,
        on="density",
        floor=0.006,
        fmax=2.0,
        clabel=r"Occupancy cost / $\varepsilon$",
        method="grad_imq",
        points=points,
        show_pts=True,
        surface_fit=SurfaceFitConfig(auto_thin=True, max_surface_points=300),
        return_surface=True,
    )
    arrays = dict(x=field.x, y=field.y, prediction=field.values,
                  relative_variance=field.relative_variance)
    for name, values in arrays.items():
        if values is None or not np.isfinite(values).all():
            raise ValueError(f"Missing or nonfinite {name} in the fitted grid")
    ax = fig.axes[0]
    ax.set_title("LJ38  /  Transition-state sample", loc="left", pad=10)
    fig.tight_layout()
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / "lj38_oos_chemgp"
    for extension in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(extension), dpi=220, facecolor="white")
    if args.previews:
        _save_dark(fig, args.out / "lj38_oos_chemgp-dark.png", dpi=220)
        _save_cells(fes, args.out)
    np.savez_compressed(stem.with_suffix(".npz"), **arrays, references=refs)
    print(f"{len(field.residuals)} observations, {field.values.size} predictions in {args.out}")


if __name__ == "__main__":
    main()

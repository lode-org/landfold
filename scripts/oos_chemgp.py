#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "chemparseplot[neb,plot]>=1.18.3,<2",
#   "rgpycrumbs>=1.18.2,<2",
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT, help="directory for the fitted map")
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
    np.savez_compressed(stem.with_suffix(".npz"), **arrays, references=refs)
    print(f"{len(field.residuals)} observations, {field.values.size} predictions in {args.out}")


if __name__ == "__main__":
    main()

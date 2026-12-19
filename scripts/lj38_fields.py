"""Density estimates for the LJ38 comparison scripts.

Coordinates and counts for the measured-cell figure come from Landfold.
The comparison plots smooth the sample on their own grid.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from rgsafemath import blue_norm2_rows

import ceriotti_figures as density
from lj38_refs import load_xyz, nc_vector

CMAP = density.CMAP
_blur2d = density._blur2d
_fill_mask_holes = density._fill_mask_holes
_keep_largest = density._keep_largest


def load_ts_cv(path: Path) -> np.ndarray:
    """Read n4 through n13 in the same order as the projected frames."""
    return np.loadtxt(path, usecols=range(2, 12), ndmin=2)


def cn_vector(xyz: Path) -> np.ndarray:
    """Use the switching function and Gaussian width of the course inputs."""
    return nc_vector(load_xyz(xyz))


def match_tip(xy: np.ndarray, tscv: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Locate the mean of the nearest 20 sampled descriptors in a comparison map."""
    if len(xy) != len(tscv) or not len(xy):
        raise ValueError("Need one projection per sample and at least one sample")
    distance = blue_norm2_rows(tscv - vec)
    nearest = np.argsort(distance, kind="stable")[:20]
    return xy[nearest].mean(axis=0)


def kde_fes(xy: np.ndarray, ngrid: int = 240, pad: float = 0.1):
    """Apply the course thermal scale to the common binned density estimate."""
    return density.kde_fes(xy, kt=0.168, fmax=2.0, ngrid=ngrid, pad=pad)


def fes_at(gx, gy, fes, pt) -> float:
    """Sample the closest finite bin in physical map coordinates."""
    rows, cols = np.where(np.isfinite(fes))
    if not len(rows):
        raise ValueError("The occupancy grid has no finite cells")
    delta = np.column_stack((gx[cols] - pt[0], gy[rows] - pt[1]))
    pick = np.argmin(blue_norm2_rows(delta))
    return float(fes[rows[pick], cols[pick]])

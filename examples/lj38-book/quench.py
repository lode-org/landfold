#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "scipy>=1.11", "rgsafemath>=0.9"]
# ///
"""Quench small distortions of the two supplied LJ38 structures in reduced units."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from rgsafemath import blue_norm2, blue_norm2_rows
from scipy.optimize import minimize
from scipy.spatial.distance import pdist, squareform

I, J = np.triu_indices(38, 1)


def energy_gradient(flat):
    """Untruncated 12-6 potential and its Cartesian derivative for an isolated cluster."""
    xyz = flat.reshape(38, 3)
    delta = xyz[I] - xyz[J]
    r2 = np.einsum("ij,ij->i", delta, delta)
    r6 = r2 ** -3
    energy = 4 * (r6 * (r6 - 1)).sum()
    pair = (24 * r6 * (1 - 2 * r6) / r2)[:, None] * delta
    gradient = np.zeros_like(xyz)
    np.add.at(gradient, I, pair)
    np.add.at(gradient, J, -pair)
    return energy, gradient.ravel()


def quench(start):
    result = minimize(energy_gradient, start.ravel(), jac=True, method="L-BFGS-B",
                      options={"gtol": 1e-7, "ftol": 1e-15, "maxiter": 3000})
    maximum = blue_norm2_rows(result.jac.reshape(-1, 3)).max()
    if not result.success or maximum > 1e-4:
        raise RuntimeError(f"unconverged cluster, max force {maximum:.3g}: {result.message}")
    xyz = result.x.reshape(-1, 3)
    return result.fun, xyz - xyz.mean(axis=0)


def minima(count, seed):
    """Retain distinct pair spectra. The visitation frequencies have no thermodynamic weight."""
    folder = Path(__file__).resolve().parents[1] / "cosmo-lj38"
    starts = [np.loadtxt(folder / f"lj38_{name}.xyz", skiprows=2, usecols=(1, 2, 3))
              for name in ("fcc", "ico")]
    rng = np.random.default_rng(seed)
    signatures = []
    results = []
    for trial in range(10 * count):
        start = starts[trial % len(starts)].copy()
        if trial >= len(starts):
            # Reject close contacts before evaluating the steep repulsive core.
            for _ in range(512):
                displaced = start + rng.normal(0, 0.28, size=start.shape)
                if pdist(displaced).min() > 0.54:
                    start = displaced
                    break
            else:
                continue
        energy, xyz = quench(start)
        pairs = pdist(xyz)
        # A detached atom can have negligible force far from its neighbours.
        if (squareform(pairs) < 1.5).sum(axis=0).min() < 2:
            continue
        signature = np.sort(pairs)
        if any(blue_norm2(signature - other) < 1e-4 for other in signatures):
            continue
        signatures.append(signature)
        results.append(np.r_[energy, xyz.ravel()])
        if len(results) == count:
            return np.stack(results)
    raise RuntimeError(f"only {len(results)} distinct structures in {10 * count} trials")


def inspect_minima(rows):
    """Check all internal curvatures by central differences of the analytic gradient."""
    roots = []
    step = 2e-6
    for row in rows:
        x = row[1:]
        hessian = np.stack([
            (energy_gradient(x + dx)[1] - energy_gradient(x - dx)[1]) / (2 * step)
            for dx in np.eye(len(x)) * step
        ])
        if not np.allclose(hessian, hessian.T, rtol=0, atol=5e-6):
            raise ArithmeticError("the gradient Jacobian is not symmetric")
        roots.append(np.linalg.eigvalsh((hessian + hessian.T) / 2))
    eig = np.asarray(roots)
    rigid = abs(eig[:, :6]).max()
    internal = eig[:, 6].min()
    if not (rigid < 1e-4 and internal > 1e-4):
        raise ArithmeticError("expected six rigid modes and 108 positive curvatures per cluster")
    print(f"Largest rigid-mode magnitude {rigid:.3g}, smallest internal curvature {internal:.6f}")
    return eig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="energy and 114 coordinates per row")
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--curvatures", type=Path, help="check the minima and write their Hessian spectra")
    args = parser.parse_args()
    if args.count < 3:
        parser.error("the maps need three or more distinct structures")
    rows = minima(args.count, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.curvatures is not None:
        if args.curvatures.resolve() == args.out.resolve():
            parser.error("use separate paths for the Hessian spectra and structures")
        eig = inspect_minima(rows)
        args.curvatures.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(args.curvatures, eig, fmt="%.12e")
    np.savetxt(args.out, rows, fmt="%.12e")
    print(f"{len(rows)} minima, reference gap {rows[1, 0] - rows[0, 0]:.6f}")


if __name__ == "__main__":
    main()

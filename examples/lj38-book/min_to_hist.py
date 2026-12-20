#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "scipy>=1.11", "matplotlib>=3.8", "rgsafemath>=0.9"]
# ///
"""Write radial and angular histograms or sorted pair distances for a minima book.

Each row holds one energy followed by the Cartesian coordinates of N atoms.
The asinh transfer uses the median positive distance between fingerprints.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))


def write_table(path: Path, arr: np.ndarray, comment: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, arr, fmt="%.12e", header=comment)
    print("wrote", path, arr.shape)


def load_book(path: Path, n_atoms: int) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(path, ndmin=2)
    width = 1 + 3 * n_atoms
    if not data.size or data.shape[1] != width:
        raise ValueError(f"{path}: expected energy and {n_atoms} Cartesian triples per row")
    if not np.isfinite(data).all():
        raise ValueError(f"{path}: energies and Cartesian coordinates must be finite")
    return data[:, 0], data[:, 1:].reshape(-1, n_atoms, 3)


def sorted_pairs(frames: np.ndarray) -> np.ndarray:
    """One descending list of distinct atom-pair distances per row."""
    return np.stack([np.sort(pdist(frame))[::-1] for frame in frames])


def neighbor_table(frames, kind, n_r, n_a, workers):
    import occ_book_soap as soap

    build = partial(soap.build_fps, kind=kind, n_r=n_r, n_a=n_a)
    workers = min(workers, len(frames))
    if workers == 1:
        return build(frames)
    # Pass the selected rows explicitly. A worker needs no paths or cached arrays.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return np.vstack(list(pool.map(build, np.array_split(frames, workers))))


def farthest_on_d(dist: np.ndarray, nland: int, must: list[int]) -> np.ndarray:
    """Keep distinct pins in caller order and break distance ties by row number."""
    chosen = list(dict.fromkeys(must))
    if any(i < 0 or i >= len(dist) for i in chosen):
        raise ValueError("landmark pin outside the book")
    if len(chosen) > nland:
        raise ValueError("more pinned rows than requested landmarks")
    nearest = np.full(len(dist), np.inf)
    for i in chosen:
        np.minimum(nearest, dist[i], out=nearest)
    nearest[chosen] = -np.inf
    while len(chosen) < min(nland, len(dist)):
        index = int(np.argmax(nearest))
        chosen.append(index)
        np.minimum(nearest, dist[index], out=nearest)
        nearest[index] = -np.inf
    return np.asarray(chosen, dtype=int)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--min", required=True, type=Path, help="book: energy then 3N coordinates")
    ap.add_argument("--out", required=True, type=Path, help="landfold .hist")
    ap.add_argument("--kind", choices=("soap", "pair"), default="soap")
    ap.add_argument("--n-atoms", type=int, default=38)
    ap.add_argument("--energy", type=Path, default=None, help="one energy per row")
    ap.add_argument("--sigma", type=Path, default=None, help="median pairwise L2")
    ap.add_argument("--landmarks", type=Path, default=None, help="farthest-point landmark .hist")
    ap.add_argument("--land-idx", type=Path, default=None)
    ap.add_argument("--n-land", type=int, default=0, help="write --landmarks with this many rows")
    ap.add_argument("--pin", type=int, action="append", default=[], help="landmark index to pin")
    ap.add_argument("--dest", type=Path, default=None, help="working directory for the book")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--n-r", type=int, default=16)
    ap.add_argument("--n-a", type=int, default=8)
    ap.add_argument("--soap-kind", choices=("mean", "meanstd", "sorted"), default="mean")
    args = ap.parse_args()
    if args.n_atoms < 2 or args.workers <= 0 or args.n_r <= 0 or args.n_a < 0:
        ap.error("need at least two atoms, positive workers and radial bins, and nonnegative angular bins")
    if args.n_land < 0 or (args.pin and not args.n_land):
        ap.error("landmark pins require a positive --n-land")
    if args.dest:
        args.dest.mkdir(parents=True, exist_ok=True)
    try:
        energy, frames = load_book(args.min, args.n_atoms)
    except ValueError as exc:
        ap.error(str(exc))
    if args.kind == "soap":
        hd = neighbor_table(frames, args.soap_kind, args.n_r, args.n_a, args.workers)
        label = f"radial/angular {args.soap_kind} n_r={args.n_r} n_a={args.n_a}"
    else:
        hd = sorted_pairs(frames)
        label = "sorted internuclear pairs descending"

    distances = pdist(hd)
    positive = distances[distances > 0]
    sigma = max(float(np.median(positive)), 1e-9) if positive.size else 1.0
    if args.n_land:
        try:
            idx = farthest_on_d(
                squareform(distances), args.n_land, args.pin or [int(np.argmin(energy))]
            )
        except ValueError as exc:
            ap.error(str(exc))

    write_table(args.out, hd, f"{label} rows={len(hd)} D={hd.shape[1]}")
    if args.energy is not None:
        write_table(args.energy, energy[:, None], f"energy rows={len(energy)}")
    if args.sigma is not None:
        args.sigma.parent.mkdir(parents=True, exist_ok=True)
        args.sigma.write_text(f"{sigma:.10e}\n")
    print("sigma", sigma)
    if args.n_land:
        lm_path = args.landmarks or args.out.with_suffix(".lm")
        idx_path = args.land_idx or lm_path.with_suffix(".idx")
        write_table(lm_path, hd[idx], f"landmarks n={len(idx)} of {len(hd)}")
        idx_path.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(idx_path, idx, fmt="%d")
        print("wrote", idx_path, "nland", len(idx))


if __name__ == "__main__":
    main()

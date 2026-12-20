#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "matplotlib>=3.8", "scipy>=1.11"]
# ///
"""Permutation-invariant map of 4042 LJ38 xyz via sorted pair distances.

Each minimum is the descending internuclear pair list (38*37/2 = 703).
That list is invariant to atom permutation. Optional reduction: a
fixed-bin histogram of the same distances (n_bins=40).

Pairwise L2 on the HD table is the metric. Classical Torgerson MDS
and asinh(D/sigma) MDS (sigma = median of positive D) give the plane.
The field is energy (IMQ / Gaussian RBF / nearest neighbour), not
leftover-well occupancy.

GM is min E. The second Wales motif (ico) is the lowest-E structure
whose pair list is not a copy of the GM list; its energy is printed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "docs" / "ceriotti-figs"
BOOK = Path(os.environ.get("LJ38_BOOK", "/tmp/occ-book"))
MINFILE = BOOK / "lj38_0013.min"
DEST = BOOK / "cand-dpair"
XYZ_DIR = BOOK / "xyz"
N_ATOMS = 38
N_PAIRS = N_ATOMS * (N_ATOMS - 1) // 2
N_BINS = 40
GM_E = -173.928427
ICO_E = -173.252378
EMAX = 6.0
VMAX = 5.0
LANDFOLD_BIN = os.environ.get("LANDFOLD", "landfold")

PES = LinearSegmentedColormap.from_list(
    "ruhi_pes",
    ["#004D40", "#1E88E5", "#D81B60", "#FF655D", "#F1DB4B"],
    N=256,
)


def load_min(path: Path, n_atoms: int = N_ATOMS):
    energies = []
    frames = []
    want = n_atoms * 3
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        nums = [float(x) for x in line.split()]
        if len(nums) != want + 1:
            raise SystemExit("%s: expected %d values, got %d" % (path, want + 1, len(nums)))
        energies.append(nums[0])
        frames.append(np.asarray(nums[1:], dtype=np.float64).reshape(n_atoms, 3))
    return np.asarray(energies, dtype=np.float64), frames


def load_xyz(path: Path) -> np.ndarray:
    lines = path.read_text().splitlines()
    n = int(lines[0].split()[0])
    pos = []
    for line in lines[2 : 2 + n]:
        p = line.split()
        pos.append([float(p[-3]), float(p[-2]), float(p[-1])])
    return np.asarray(pos, dtype=np.float64)


def sorted_pairs(pos: np.ndarray) -> np.ndarray:
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    iu = np.triu_indices(pos.shape[0], 1)
    v = d[iu]
    v.sort()
    return v[::-1].copy()


def pair_table(frames) -> np.ndarray:
    out = np.empty((len(frames), N_PAIRS), dtype=np.float64)
    for i, pos in enumerate(frames):
        out[i] = sorted_pairs(pos)
    return out


def dist_hist(hd: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    lo = float(hd.min())
    hi = float(hd.max())
    if hi <= lo:
        hi = lo + 1.0
    edges = np.linspace(lo, hi, n_bins + 1)
    rows = np.empty((hd.shape[0], n_bins), dtype=np.float64)
    for i, row in enumerate(hd):
        counts, _ = np.histogram(row, bins=edges)
        s = float(counts.sum())
        rows[i] = counts / s if s > 0 else counts
    return rows


def pairwise_l2(x: np.ndarray) -> np.ndarray:
    from scipy.spatial.distance import pdist, squareform

    return squareform(pdist(x, metric="euclidean"))


def leading_eigh(b: np.ndarray, k: int = 6, niter: int = 8, seed: int = 0):
    """Largest-k eigenpairs of a symmetric matrix by subspace iteration."""
    n = b.shape[0]
    k = min(k, n)
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((n, k + 4)))
    for _ in range(niter):
        q, _ = np.linalg.qr(b @ q)
    small = q.T @ b @ q
    w, v = np.linalg.eigh(small)
    idx = np.argsort(w)[::-1]
    w, v = w[idx], v[:, idx]
    return w[:k], q @ v[:, :k]


def torgerson(dist: np.ndarray, dim: int = 2):
    n = dist.shape[0]
    d2 = dist * dist
    # B = -1/2 J D^{circ 2} J, J = I - 11^T/n
    row = d2.mean(1)
    grand = float(row.mean())
    b = -0.5 * (d2 - row[:, None] - row[None, :] + grand)
    w, v = leading_eigh(b, k=6, niter=10)
    lam = np.clip(w[:dim], 0.0, None)
    xy = v[:, :dim] * np.sqrt(lam)
    return xy, w


def asinh_dist(dist: np.ndarray) -> tuple[np.ndarray, float]:
    pos = dist[dist > 0]
    sig = float(np.median(pos)) if pos.size else 1.0
    sig = max(sig, 1e-9)
    out = np.arcsinh(dist / sig)
    np.fill_diagonal(out, 0.0)
    return out, sig


def unique_sites(xy: np.ndarray, values: np.ndarray, nd: int = 8):
    key = np.round(xy, nd)
    _, idx = np.unique(key, axis=0, return_index=True)
    idx = np.sort(idx)
    return xy[idx], values[idx]


def inducing_sites(xy: np.ndarray, values: np.ndarray, cap: int = 700):
    pts, val = unique_sites(xy, values)
    n = len(pts)
    if n <= cap:
        return pts, val
    order = np.argsort(val)
    n_low = min(250, n)
    picked = np.zeros(n, dtype=bool)
    picked[order[:n_low]] = True
    dmin = np.full(n, np.inf)
    for i in np.where(picked)[0]:
        dmin = np.minimum(dmin, np.einsum("ij,ij->i", pts - pts[i], pts - pts[i]))
    for _ in range(cap - n_low):
        dmin[picked] = -np.inf
        j = int(np.argmax(dmin))
        if not np.isfinite(dmin[j]) or dmin[j] < 0:
            break
        picked[j] = True
        dmin = np.minimum(dmin, np.einsum("ij,ij->i", pts - pts[j], pts - pts[j]))
    return pts[picked], val[picked]


def blur2d(z: np.ndarray, sigma: float = 1.6) -> np.ndarray:
    radius = max(int(np.ceil(3.0 * sigma)), 1)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(z, ((0, 0), (radius, radius)), mode="edge")
    tmp = np.empty_like(z)
    for i in range(z.shape[0]):
        tmp[i] = np.convolve(pad[i], k, mode="valid")
    pad = np.pad(tmp, ((radius, radius), (0, 0)), mode="edge")
    out = np.empty_like(z)
    for j in range(z.shape[1]):
        out[:, j] = np.convolve(pad[:, j], k, mode="valid")
    return out


def envelope_field(xy, values, ngrid=180, pad=0.10, sigma=1.4):
    """Per-cell minimum energy, lightly blurred. GM is a well if it is isolated."""
    x, y = xy[:, 0], xy[:, 1]
    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    dx, dy = max(xmax - xmin, 1e-6), max(ymax - ymin, 1e-6)
    xmin -= pad * dx
    xmax += pad * dx
    ymin -= pad * dy
    ymax += pad * dy
    xe = np.linspace(xmin, xmax, ngrid + 1)
    ye = np.linspace(ymin, ymax, ngrid + 1)
    ix = np.clip(np.digitize(x, xe) - 1, 0, ngrid - 1)
    iy = np.clip(np.digitize(y, ye) - 1, 0, ngrid - 1)
    grid = np.full((ngrid, ngrid), np.inf)
    hit = np.zeros((ngrid, ngrid), dtype=bool)
    for i, j, e in zip(iy, ix, values):
        if e < grid[i, j]:
            grid[i, j] = e
            hit[i, j] = True
    # empty cells take the nearest observed minimum, then a light blur
    yy, xx = np.where(hit)
    if yy.size:
        gyi, gxi = np.indices(grid.shape)
        d2 = (gyi[:, :, None] - yy[None, None, :]) ** 2 + (gxi[:, :, None] - xx[None, None, :]) ** 2
        take = d2.argmin(2)
        filled = grid[yy[take], xx[take]]
    else:
        filled = np.zeros_like(grid)
    blur = blur2d(filled, sigma=sigma)
    body = blur2d(hit.astype(np.float64), sigma=max(sigma, 1.0)) > 0.03
    field = np.where(body, np.clip(blur, 0.0, EMAX), np.nan)
    gx = 0.5 * (xe[:-1] + xe[1:])
    gy = 0.5 * (ye[:-1] + ye[1:])
    return gx, gy, field


def grid_box(xy: np.ndarray, ngrid: int, pad: float):
    x, y = xy[:, 0], xy[:, 1]
    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    dx, dy = max(xmax - xmin, 1e-6), max(ymax - ymin, 1e-6)
    xmin -= pad * dx
    xmax += pad * dx
    ymin -= pad * dy
    ymax += pad * dy
    gx = np.linspace(xmin, xmax, ngrid)
    gy = np.linspace(ymin, ymax, ngrid)
    xx, yy = np.meshgrid(gx, gy)
    return gx, gy, xx, yy


def support_mask(xy: np.ndarray, xx: np.ndarray, yy: np.ndarray, cutoff: float):
    pts = xy
    ngrid = xx.shape[0]
    mask = np.zeros((ngrid, ngrid), dtype=bool)
    for i0 in range(0, ngrid, 40):
        i1 = min(i0 + 40, ngrid)
        xs = xx[i0:i1].ravel()
        ys = yy[i0:i1].ravel()
        d2 = (xs[:, None] - pts[:, 0][None, :]) ** 2 + (ys[:, None] - pts[:, 1][None, :]) ** 2
        mask[i0:i1] = (np.sqrt(d2.min(1)) < cutoff).reshape((i1 - i0, ngrid))
    return mask


def _interp_field(xy, values, kernel, ngrid=160, pad=0.08, cut=0.14, nugget=1e-6):
    """Kernel interpolant on inducing sites (recovers those site values)."""
    pts, val = inducing_sites(xy, values, cap=640)
    d2p = (pts[:, 0:1] - pts[:, 0]) ** 2 + (pts[:, 1:2] - pts[:, 1]) ** 2
    kmat = kernel(d2p)
    kmat.flat[:: kmat.shape[0] + 1] += nugget
    weights = np.linalg.solve(kmat, val)
    gx, gy, xx, yy = grid_box(xy, ngrid, pad)
    field = np.full((ngrid, ngrid), np.nan)
    span = float(np.linalg.norm(xy.max(0) - xy.min(0)))
    cutoff2 = (cut * max(span, 1e-6)) ** 2
    for i0 in range(0, ngrid, 32):
        i1 = min(i0 + 32, ngrid)
        xs = xx[i0:i1].ravel()
        ys = yy[i0:i1].ravel()
        d2 = (xs[:, None] - pts[:, 0][None, :]) ** 2 + (ys[:, None] - pts[:, 1][None, :]) ** 2
        near = d2.min(1) < cutoff2
        block = np.full(xs.shape[0], np.nan)
        if near.any():
            block[near] = kernel(d2[near]) @ weights
        field[i0:i1] = np.clip(block, 0.0, EMAX).reshape((i1 - i0, ngrid))
    return gx, gy, field


def imq_field(xy, values, ngrid=160, ell=0.09, pad=0.08):
    ell2 = ell * ell

    def kernel(d2):
        return 1.0 / np.sqrt(1.0 + d2 / ell2)

    return _interp_field(xy, values, kernel, ngrid=ngrid, pad=pad, nugget=3e-4, cut=0.11)


def rbf_field(xy, values, ngrid=160, ell=0.08, pad=0.08):
    inv = 1.0 / max(2.0 * ell * ell, 1e-12)

    def kernel(d2):
        return np.exp(-d2 * inv)

    return _interp_field(xy, values, kernel, ngrid=ngrid, pad=pad, nugget=1e-5)


def nn_field(xy, values, ngrid=180, pad=0.08):
    pts, val = unique_sites(xy, values)
    gx, gy, xx, yy = grid_box(xy, ngrid, pad)
    field = np.full((ngrid, ngrid), np.nan)
    span = float(np.linalg.norm(xy.max(0) - xy.min(0)))
    cutoff2 = (0.08 * max(span, 1e-6)) ** 2
    for i0 in range(0, ngrid, 32):
        i1 = min(i0 + 32, ngrid)
        xs = xx[i0:i1].ravel()
        ys = yy[i0:i1].ravel()
        d2 = (xs[:, None] - pts[:, 0][None, :]) ** 2 + (ys[:, None] - pts[:, 1][None, :]) ** 2
        nn = d2.min(1)
        take = d2.argmin(1)
        block = np.where(nn < cutoff2, val[take], np.nan)
        field[i0:i1] = np.clip(block, 0.0, EMAX).reshape((i1 - i0, ngrid))
    return gx, gy, field


def field_at(gx, gy, field, pt) -> float:
    ix = int(np.argmin(np.abs(gx - pt[0])))
    iy = int(np.argmin(np.abs(gy - pt[1])))
    v = field[iy, ix]
    if np.isfinite(v):
        return float(v)
    yy, xx = np.where(np.isfinite(field))
    if yy.size == 0:
        return float("nan")
    j = int(np.argmin((gx[xx] - pt[0]) ** 2 + (gy[yy] - pt[1]) ** 2))
    return float(field[yy[j], xx[j]])


def local_minima(field: np.ndarray, max_e: float = 3.8):
    out = []
    ny, nx = field.shape
    for i in range(1, ny - 1):
        for j in range(1, nx - 1):
            v = field[i, j]
            if not np.isfinite(v) or v > max_e:
                continue
            nb = field[i - 1 : i + 2, j - 1 : j + 2]
            if np.nanmin(nb) >= v - 1e-12:
                out.append((v, i, j))
    out.sort()
    kept = []
    for v, i, j in out:
        if all(abs(i - ii) + abs(j - jj) > 10 for _, ii, jj in kept):
            kept.append((v, i, j))
    return kept


def drain_basin(field: np.ndarray, i: int, j: int):
    ny, nx = field.shape
    seen = set()
    while True:
        if (i, j) in seen:
            break
        seen.add((i, j))
        best = field[i, j]
        bi, bj = i, j
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                ii, jj = i + di, j + dj
                if ii < 0 or jj < 0 or ii >= ny or jj >= nx:
                    continue
                v = field[ii, jj]
                if np.isfinite(v) and v < best - 1e-12:
                    best = v
                    bi, bj = ii, jj
        if (bi, bj) == (i, j):
            break
        i, j = bi, bj
    return i, j


def on_rim(xy: np.ndarray, idx: int, tol: float = 0.05) -> bool:
    pts = xy - xy.mean(0)
    lo, hi = pts.min(0), pts.max(0)
    p = pts[idx]
    span = np.clip(hi - lo, 1e-12, None)
    t = float(np.min(np.minimum(p - lo, hi - p) / span))
    return bool(t < tol)


def find_motifs(energy: np.ndarray, hd: np.ndarray):
    gm = int(np.argmin(energy))
    d_gm = np.linalg.norm(hd - hd[gm], axis=1)
    copies = d_gm < 1e-6
    print(
        "GM idx",
        gm,
        "E",
        float(energy[gm]),
        "identical-HD copies",
        int(copies.sum()),
        "HD L2 to self-median of rest",
        float(np.median(d_gm[~copies])) if (~copies).any() else 0.0,
    )
    ico = None
    # structural: lowest-E point whose pair list is not a GM copy
    rest = np.where(~copies)[0]
    if rest.size:
        ico = int(rest[np.argmin(energy[rest])])
    # confirm against the catalog ico energy if present
    by_e = int(np.argmin(np.abs(energy - ICO_E)))
    print(
        "second motif idx",
        ico,
        "E",
        float(energy[ico]) if ico is not None else None,
        "HD L2 to GM",
        float(d_gm[ico]) if ico is not None else None,
        "catalog-ico idx",
        by_e,
        "E",
        float(energy[by_e]),
        "HD L2 to GM",
        float(d_gm[by_e]),
        "same-as-second",
        bool(ico == by_e),
    )
    if ico is None:
        ico = by_e
    return gm, ico, d_gm


def match_refs(hd: np.ndarray, energy: np.ndarray):
    rec = {}
    for name in ("fcc", "ico"):
        path = XYZ_DIR / f"lj38_{name}.xyz"
        if not path.is_file():
            print("no ref xyz", path)
            continue
        ref = sorted_pairs(load_xyz(path))
        d = np.linalg.norm(hd - ref[None, :], axis=1)
        k = int(np.argmin(d))
        rec[name] = {
            "idx": k,
            "E": float(energy[k]),
            "hd_l2": float(d[k]),
        }
        print("ref", name, "nearest idx", k, "E", float(energy[k]), "HD L2", float(d[k]))
    return rec


def unit_xy(xy: np.ndarray) -> np.ndarray:
    lo = xy.min(0)
    span = np.clip(xy.max(0) - lo, 1e-12, None)
    return (xy - lo) / span


def flip_gm_south(xy: np.ndarray, gm: int) -> np.ndarray:
    out = xy.copy()
    if out[gm, 1] > out[:, 1].mean():
        out[:, 1] *= -1
    if out[gm, 0] > out[:, 0].mean():
        out[:, 0] *= -1
    return out


def score_energy(name: str, xy: np.ndarray, gx, gy, field, energy, gm: int, ico: int):
    sep = float(np.linalg.norm(xy[gm] - xy[ico]))
    diam = float(np.linalg.norm(xy.max(0) - xy.min(0)))
    sep_norm = sep / max(diam, 1e-12)
    e_gm = field_at(gx, gy, field, xy[gm])
    e_ico = field_at(gx, gy, field, xy[ico])
    mins = local_minima(field)
    ixg = int(np.argmin(np.abs(gx - xy[gm, 0])))
    iyg = int(np.argmin(np.abs(gy - xy[gm, 1])))
    ixi = int(np.argmin(np.abs(gx - xy[ico, 0])))
    iyi = int(np.argmin(np.abs(gy - xy[ico, 1])))
    bg = drain_basin(field, iyg, ixg)
    bi = drain_basin(field, iyi, ixi)
    two_basins = bg != bi
    finite = field[np.isfinite(field)]
    deeper = bool(np.isfinite(e_gm) and finite.size and e_gm <= np.nanpercentile(finite, 20))
    rec = {
        "name": name,
        "sep": sep,
        "sep_norm": sep_norm,
        "diam": diam,
        "Efill_GM": None if not np.isfinite(e_gm) else float(e_gm),
        "Efill_ico": None if not np.isfinite(e_ico) else float(e_ico),
        "n_wells": len(mins),
        "two_basins": bool(two_basins),
        "gm_basin": [int(bg[0]), int(bg[1])],
        "ico_basin": [int(bi[0]), int(bi[1])],
        "gm_in_well": bool(deeper),
        "gm_deeper": bool(np.isfinite(e_gm) and np.isfinite(e_ico) and e_gm < e_ico - 1e-6),
        "gm_on_rim": on_rim(xy, gm),
        "well_vals": [[float(v), int(i), int(j)] for v, i, j in mins[:8]],
        "gm": [float(xy[gm, 0]), float(xy[gm, 1])],
        "ico": [float(xy[ico, 0]), float(xy[ico, 1])],
        "E_GM": float(energy[gm]),
        "E_ico": float(energy[ico]),
    }
    rec["verdict"] = bool(
        rec["two_basins"] and rec["gm_in_well"] and rec["gm_deeper"] and not rec["gm_on_rim"]
    )
    return rec


def mark(ax, xy, gm: int, ico: int, e_gm: float, e_ico: float):
    ax.scatter(
        xy[gm, 0],
        xy[gm, 1],
        s=140,
        marker="*",
        c="k",
        edgecolors="white",
        linewidths=0.7,
        zorder=6,
        label=rf"GM ${e_gm:.3f}$",
    )
    ax.scatter(
        xy[ico, 0],
        xy[ico, 1],
        s=80,
        marker="D",
        c="k",
        edgecolors="white",
        linewidths=0.7,
        zorder=6,
        label=rf"ico ${e_ico:.3f}$",
    )
    ax.legend(fontsize=8, frameon=True, fancybox=False, loc="best")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def paint_field(ax, gx, gy, field, vmax=VMAX):
    mesh = ax.contourf(
        gx, gy, field, levels=np.linspace(0, vmax, 26), cmap=PES, extend="max"
    )
    ax.contour(
        gx,
        gy,
        np.where(np.isfinite(field), field, np.nan),
        levels=np.linspace(0.2, vmax - 0.4, 12),
        colors="#1a1a2e",
        linewidths=0.35,
    )
    return mesh


def save_pair(xy, gx, gy, field, energy, gm, ico, dest: Path, title: str):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8), facecolor="white")
    mesh = paint_field(axes[0], gx, gy, field)
    mark(axes[0], xy, gm, ico, float(energy[gm]), float(energy[ico]))
    axes[0].set_title(title + "  energy")
    fig.colorbar(mesh, ax=axes[0], fraction=0.046, pad=0.03).set_label(
        r"$E-E_{\mathrm{GM}}/\varepsilon$"
    )
    rel = np.clip(energy - energy.min(), 0, EMAX)
    sc = axes[1].scatter(
        xy[:, 0], xy[:, 1], c=rel, s=12, cmap=PES, vmin=0, vmax=VMAX, linewidths=0, zorder=2
    )
    mark(axes[1], xy, gm, ico, float(energy[gm]), float(energy[ico]))
    axes[1].set_title(title + r"  $E-E_{\mathrm{GM}}$")
    fig.colorbar(sc, ax=axes[1], fraction=0.046, pad=0.03).set_label(
        r"$E-E_{\mathrm{GM}}/\varepsilon$"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(dest, dpi=170, facecolor="white")
    plt.close(fig)
    print("wrote", dest)


def save_fills(xy, energy, gm, ico, dest: Path, title: str):
    rel = np.clip(energy - energy.min(), 0, None)
    fills = {
        "imq": imq_field(xy, rel, ell=0.06),
        "rbf": rbf_field(xy, rel, ell=0.06),
        "nn": nn_field(xy, rel),
    }
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.4), facecolor="white")
    for ax, name in zip(axes, ("imq", "rbf", "nn")):
        gx, gy, field = fills[name]
        mesh = paint_field(ax, gx, gy, field)
        mark(ax, xy, gm, ico, float(energy[gm]), float(energy[ico]))
        ax.set_title(f"{title}  {name}")
    fig.colorbar(mesh, ax=axes, fraction=0.02, pad=0.02).set_label(
        r"$E-E_{\mathrm{GM}}/\varepsilon$"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("wrote", dest)
    return fills


def write_hist(path: Path, hd: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, hd, fmt="%.8e")
    print("wrote", path, hd.shape)


def write_xy(path: Path, xy: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, xy, fmt="%.8e")


def landfold_mds(hd: np.ndarray, tag: str) -> dict:
    """Pass the same descriptors to the Landfold executable in the job."""
    hist = DEST / f"{tag}.hist"
    output = DEST / f"{tag}_lf.xy"
    with hist.open("rb") as source, output.open("wb") as out:
        result = subprocess.run(
            [LANDFOLD_BIN, "mds", "-D", str(hd.shape[1]), "-d", "2"],
            stdin=source, stdout=out, stderr=subprocess.PIPE, text=True, check=True,
        )
    xy = np.loadtxt(output, ndmin=2)
    if xy.shape != (len(hd), 2) or not np.isfinite(xy).all():
        raise ValueError(f"Invalid projection in {output}")
    return {"xy": xy, "err": result.stderr, "path": output.name}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--landfold", action="store_true", help="also run landfold mds")
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    energy, frames = load_min(MINFILE)
    hd = pair_table(frames)
    if hd.shape != (4042, N_PAIRS) or not np.isfinite(hd).all() or not np.isfinite(energy).all():
        raise ValueError("Expected 4042 finite 38-atom minima")
    np.save(DEST / "energy.npy", energy)
    np.save(DEST / "hd703.npy", hd)
    gm, ico, d_gm = find_motifs(energy, hd)
    refs = match_refs(hd, energy)
    if refs.get("ico") and abs(refs["ico"]["E"] - ICO_E) < 1e-3:
        ico = int(refs["ico"]["idx"])
        print("ico reset to ref-matched idx", ico, "E", float(energy[ico]))
    print("USING GM", gm, float(energy[gm]), "ICO", ico, float(energy[ico]))

    hist40 = dist_hist(hd, N_BINS)
    np.save(DEST / "hd40.npy", hist40)
    maps, evs, sigs, lf = {}, {}, {}, {}
    for tag, stem, table in (("pair703", "dpair703", hd), ("hist40", "dpair40", hist40)):
        write_hist(DEST / f"{stem}.hist", table)
        d = pairwise_l2(table)
        np.save(DEST / f"{tag}.dist.npy", d)
        ash, sigs[tag] = asinh_dist(d)
        for name, distance in ((tag, d), (tag + "_asinh", ash)):
            maps[name], evs[name] = torgerson(distance, 2)
            write_xy(DEST / f"{name}.xy", maps[name])
        if args.landfold:
            lf[tag] = landfold_mds(table, stem)
            maps[tag + "_lf"] = lf[tag]["xy"]

    rel = np.clip(energy - energy.min(), 0, None)
    scores = []
    planes = {}
    fields = {}
    for name, xy in maps.items():
        plane = unit_xy(flip_gm_south(xy, gm))
        planes[name] = plane
        gx, gy, field = imq_field(plane, rel, ngrid=180, ell=0.09)
        fields[name] = (gx, gy, field)
        rec = score_energy(name, plane, gx, gy, field, energy, gm, ico)
        scores.append(rec)
        print(
            f"{name:16s} sep_norm={rec['sep_norm']:.4f} wells={rec['n_wells']} "
            f"two={rec['two_basins']} gm_well={rec['gm_in_well']} "
            f"deeper={rec['gm_deeper']} rim={rec['gm_on_rim']} "
            f"Egm={rec['Efill_GM']} Eico={rec['Efill_ico']} verdict={rec['verdict']}"
        )
        save_pair(
            plane,
            gx,
            gy,
            field,
            energy,
            gm,
            ico,
            DEST / f"{name}.png",
            name.replace("_", " "),
        )

    def rank(rec):
        prefer = rec["name"] == "pair703_asinh"
        return (
            rec["two_basins"] and rec["gm_deeper"] and rec["gm_in_well"],
            prefer,
            rec["gm_deeper"],
            rec["two_basins"],
            rec["sep_norm"],
        )

    best = max(scores, key=rank)
    cname = best["name"]
    cxy = planes[cname]
    cgx, cgy, cfield = fields[cname]
    print("champion", cname, "two_basins", best["two_basins"], "gm_in_well", best["gm_in_well"], "deeper", best["gm_deeper"])

    save_pair(
        cxy,
        cgx,
        cgy,
        cfield,
        energy,
        gm,
        ico,
        DEST / "elja_occ_lj38_dpair.png",
        cname.replace("_", " "),
    )
    save_pair(
        cxy,
        cgx,
        cgy,
        cfield,
        energy,
        gm,
        ico,
        FIGS / "elja_occ_lj38_dpair.png",
        cname.replace("_", " "),
    )
    save_fills(cxy, energy, gm, ico, DEST / "fills.png", cname.replace("_", " "))

    payload = {
        "n": int(len(energy)),
        "n_pairs": N_PAIRS,
        "n_bins": N_BINS,
        "gm_idx": gm,
        "ico_idx": ico,
        "E_GM": float(energy[gm]),
        "E_ico": float(energy[ico]),
        "hd_l2_gm_ico": float(d_gm[ico]),
        "n_gm_copies": int((d_gm < 1e-6).sum()),
        "refs": refs,
        "sig": sigs,
        "ev": {k: [float(x) for x in v] for k, v in evs.items()},
        "landfold": {k: {kk: vv for kk, vv in rec.items() if kk != "xy"} for k, rec in lf.items()}
        if lf
        else {},
        "champion": cname,
        "scores": scores,
        "note": "The interpolant estimates energy relative to the lowest minimum.",
    }
    (DEST / "scores.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("wrote", DEST / "scores.json")
    print("FIG", FIGS / "elja_occ_lj38_dpair.png")
    print("OUT", DEST)
    verd = [
        s["name"]
        for s in scores
        if s.get("two_basins") and s.get("gm_in_well") and s.get("gm_deeper")
    ]
    print("VERDICT two Wales basins, GM in the deeper well:", verd or "none")


if __name__ == "__main__":
    main()

#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "matplotlib>=3.8"]
# ///
"""Steinhardt Q4/Q6 with 12 nearest neighbours (cluster convention)."""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
BOOK = Path(os.environ.get("LJ38_BOOK", "/tmp/occ-book"))
OUT = ROOT / "docs" / "ceriotti-figs"
MINFILE = BOOK / "lj38_0013.min"
CAND = BOOK / "cand-q6"
N_ATOMS = 38
KNN = 12
GM_E = -173.928427
ICO_E = -173.252378
PES = LinearSegmentedColormap.from_list(
    "ruhi_pes",
    ["#004D40", "#1E88E5", "#D81B60", "#FF655D", "#F1DB4B"],
    N=256,
)


def load_min(path: Path):
    energies, frames = [], []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        nums = [float(x) for x in line.split()]
        energies.append(nums[0])
        frames.append(np.asarray(nums[1:], dtype=np.float64).reshape(N_ATOMS, 3))
    return np.asarray(energies), np.stack(frames, axis=0)


def _factorial(n: int) -> float:
    out = 1.0
    for k in range(2, n + 1):
        out *= k
    return out


def _assoc_legendre(l: int, m: int, x: np.ndarray) -> np.ndarray:
    pmm = np.ones_like(x)
    if m > 0:
        somx2 = np.sqrt(np.clip(1.0 - x * x, 0.0, None))
        fact = 1.0
        for _ in range(m):
            pmm *= -fact * somx2
            fact += 2.0
    if l == m:
        return pmm
    pmmp1 = x * (2 * m + 1) * pmm
    if l == m + 1:
        return pmmp1
    pll = pmmp1
    for ll in range(m + 2, l + 1):
        pll = ((2 * ll - 1) * x * pmmp1 - (ll + m - 1) * pmm) / (ll - m)
        pmm = pmmp1
        pmmp1 = pll
    return pll


def sph_harm_y(l: int, m: int, azim: np.ndarray, polar: np.ndarray) -> np.ndarray:
    abs_m = abs(m)
    norm = np.sqrt((2 * l + 1) / (4.0 * np.pi) * _factorial(l - abs_m) / _factorial(l + abs_m))
    plm = _assoc_legendre(l, abs_m, np.cos(polar))
    y = norm * plm * np.exp(1j * abs_m * azim)
    if m < 0:
        y = ((-1) ** abs_m) * np.conjugate(y)
    return y


def steinhardt_knn(xyz: np.ndarray, l: int, k: int = KNN) -> np.ndarray:
    if xyz.ndim != 3 or xyz.shape[2] != 3 or not 0 < k < xyz.shape[1]:
        raise ValueError("Supply Cartesian structures with more than k atoms")
    n_struct = xyz.shape[0]
    out = np.zeros(n_struct, dtype=np.float64)
    m_vals = np.arange(-l, l + 1)
    for s in range(n_struct):
        pos = xyz[s]
        dvec = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(dvec, axis=2)
        np.fill_diagonal(dist, np.inf)
        nn = np.argpartition(dist, kth=k - 1, axis=1)[:, :k]
        rows = np.repeat(np.arange(len(pos)), k)
        cols = nn.ravel()
        vec = dvec[rows, cols]
        r = dist[rows, cols]
        if not np.all(np.isfinite(r) & (r > 0)):
            raise ValueError("Neighbour distances must be positive and finite")
        polar = np.arccos(np.clip(vec[:, 2] / r, -1.0, 1.0))
        azim = np.arctan2(vec[:, 1], vec[:, 0])
        qlm = np.empty(m_vals.size, dtype=np.complex128)
        for i, m in enumerate(m_vals):
            qlm[i] = sph_harm_y(l, int(m), azim, polar).mean()
        out[s] = float(np.sqrt(4.0 * np.pi / (2 * l + 1) * np.sum(np.abs(qlm) ** 2)))
    return out


def knn(ref, query, k):
    chunk = 400
    dists = np.empty((query.shape[0], k), dtype=np.float64)
    idxs = np.empty((query.shape[0], k), dtype=np.int64)
    for start in range(0, query.shape[0], chunk):
        stop = min(start + chunk, query.shape[0])
        d2 = ((query[start:stop, None, :] - ref[None, :, :]) ** 2).sum(axis=2)
        part = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
        take = np.take_along_axis(d2, part, axis=1)
        order = np.argsort(take, axis=1)
        idxs[start:stop] = np.take_along_axis(part, order, axis=1)
        dists[start:stop] = np.sqrt(np.take_along_axis(take, order, axis=1))
    return dists, idxs


def fill(xy, z, ngrid=150, k=6):
    xmin, xmax = float(xy[:, 0].min()), float(xy[:, 0].max())
    ymin, ymax = float(xy[:, 1].min()), float(xy[:, 1].max())
    dx, dy = max(xmax - xmin, 1e-6), max(ymax - ymin, 1e-6)
    xmin -= 0.08 * dx
    xmax += 0.08 * dx
    ymin -= 0.08 * dy
    ymax += 0.08 * dy
    gx = np.linspace(xmin, xmax, ngrid)
    gy = np.linspace(ymin, ymax, ngrid)
    xx, yy = np.meshgrid(gx, gy)
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    dist, idx = knn(xy, grid, k)
    w = 1.0 / np.clip(dist, 1e-9, None) ** 2
    w /= w.sum(axis=1, keepdims=True)
    field = (w * z[idx]).sum(axis=1).reshape(ngrid, ngrid)
    nn = dist[:, 0].reshape(ngrid, ngrid)
    nn_data = knn(xy, xy, k=2)[0][:, 1]
    pos = nn_data[nn_data > 1e-12]
    span = max(xmax - xmin, ymax - ymin)
    cutoff = max(4.0 * float(np.median(pos)) if pos.size else 0.08 * span, 0.07 * span)
    field = np.where(nn < cutoff, field, np.nan)
    return gx, gy, field


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CAND.mkdir(parents=True, exist_ok=True)
    energy, xyz = load_min(MINFILE)
    gm = int(np.argmin(energy))
    ico = int(np.argmin(np.abs(energy - ICO_E)))
    q4 = steinhardt_knn(xyz, 4)
    q6 = steinhardt_knn(xyz, 6)
    z = energy - float(energy[gm])
    np.savez(CAND / "q4q6_knn12.npz", energy=energy, q4=q4, q6=q6, gm=gm, ico=ico)
    print(f"12-NN Q6 GM={q6[gm]:.4f} ico={q6[ico]:.4f} Q4 GM={q4[gm]:.4f} ico={q4[ico]:.4f}")
    xy = np.column_stack([q4, q6])
    gx, gy, field = fill(xy, z)
    vmax = 5.0
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    mesh = ax.pcolormesh(gx, gy, np.clip(field, 0, vmax), cmap=PES, shading="auto", vmin=0, vmax=vmax)
    ax.scatter(xy[:, 0], xy[:, 1], c=np.clip(z, 0, vmax), s=8, cmap=PES, vmin=0, vmax=vmax, edgecolors="none", alpha=0.65, zorder=20)
    ax.scatter(xy[gm, 0], xy[gm, 1], s=170, marker="*", c="k", edgecolors="white", linewidths=0.7, zorder=50, label=rf"GM ${GM_E:.3f}$")
    ax.scatter(xy[ico, 0], xy[ico, 1], s=95, marker="D", c="k", edgecolors="white", linewidths=0.7, zorder=50, label=rf"ico ${ICO_E:.3f}$")
    ax.legend(loc="best", fontsize=8, frameon=True, fancybox=False, framealpha=1.0, facecolor="white", edgecolor="k")
    ax.set_xlabel(r"$Q_4$ (12-NN)")
    ax.set_ylabel(r"$Q_6$ (12-NN)")
    ax.set_title("LJ38 inherent structures  12-NN $Q_4$–$Q_6$  energy IDW")
    fig.colorbar(mesh, ax=ax, label=r"$E-E_\mathrm{GM}$")
    fig.tight_layout()
    fig.savefig(OUT / "elja_occ_lj38_q6q4_knn.png", dpi=180)
    fig.savefig(CAND / "q6q4_knn.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.scatter(q6, z, c=np.clip(z, 0, vmax), s=8, cmap=PES, vmin=0, vmax=vmax, edgecolors="none", alpha=0.7)
    ax.scatter(q6[gm], z[gm], s=170, marker="*", c="k", edgecolors="white", linewidths=0.7, zorder=50, label=rf"GM ${GM_E:.3f}$")
    ax.scatter(q6[ico], z[ico], s=95, marker="D", c="k", edgecolors="white", linewidths=0.7, zorder=50, label=rf"ico ${ICO_E:.3f}$")
    ax.legend(loc="best", fontsize=8, frameon=True, fancybox=False, framealpha=1.0, facecolor="white", edgecolor="k")
    ax.set_xlabel(r"$Q_6$ (12-NN)")
    ax.set_ylabel(r"$E-E_\mathrm{GM}$")
    ax.set_title("LJ38  12-NN $Q_6$ vs energy")
    fig.tight_layout()
    fig.savefig(OUT / "elja_occ_lj38_q6E_knn.png", dpi=180)
    plt.close(fig)
    print(f"wrote {OUT / 'elja_occ_lj38_q6q4_knn.png'}")


if __name__ == "__main__":
    main()

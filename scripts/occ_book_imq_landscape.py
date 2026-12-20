#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "matplotlib>=3.8", "rgsafemath>=0.9"]
# ///
"""IMQ energy plus leftover occupancy on landscape chi.

Normalise the plane, keep every island (do not drop the GM well),
interpolate champion E with the MethodsX inverse-multiquadric kernel.
Leftover-well occupancy stays as the Ceriotti-class second panel.
"""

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
HIST = BOOK / "lj38_decaf_e.hist"
XYDIR = BOOK / "landscape"

PES = LinearSegmentedColormap.from_list(
    "ruhi_pes",
    ["#004D40", "#1E88E5", "#D81B60", "#FF655D", "#F1DB4B"],
    N=256,
)
GM_E = -173.928427
ICO_E = -173.252378
KT = 0.168


def load_book(path: Path):
    wells, emin = [], []
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        p = line.split()
        wells.append(float(p[1]))
        emin.append(float(p[2]))
    return np.asarray(emin), np.asarray(wells)


def unit_xy(xy: np.ndarray) -> np.ndarray:
    lo = xy.min(0)
    span = np.clip(xy.max(0) - lo, 1e-12, None)
    return (xy - lo) / span


def imq_field(xy, values, ngrid=200, ell=0.07, pad=0.08):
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
    # subsample inducing: all 400 is fine
    ell2 = ell * ell
    field = np.empty((ngrid, ngrid))
    # chunked to stay in RAM
    pts = xy
    val = values
    for i0 in range(0, ngrid, 40):
        i1 = min(i0 + 40, ngrid)
        xs = xx[i0:i1].ravel()
        ys = yy[i0:i1].ravel()
        dx_ = xs[:, None] - pts[:, 0][None, :]
        dy_ = ys[:, None] - pts[:, 1][None, :]
        k = 1.0 / np.sqrt(1.0 + (dx_ * dx_ + dy_ * dy_) / ell2)
        num = k @ val
        den = np.clip(k.sum(1), 1e-12, None)
        field[i0:i1] = (num / den).reshape((i1 - i0, ngrid))
    return gx, gy, field


def occ_fes(xy, weights, cf, ngrid=200, sigma=3.5, pad=0.08):
    x, y = xy[:, 0], xy[:, 1]
    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    dx, dy = max(xmax - xmin, 1e-6), max(ymax - ymin, 1e-6)
    xmin -= pad * dx
    xmax += pad * dx
    ymin -= pad * dy
    ymax += pad * dy
    counts, xe, ye = np.histogram2d(
        x, y, bins=ngrid, range=[[xmin, xmax], [ymin, ymax]], weights=weights
    )
    rho = cf._blur2d(counts.T, sigma=sigma)
    gx = 0.5 * (xe[:-1] + xe[1:])
    gy = 0.5 * (ye[:-1] + ye[1:])
    rmax = float(rho.max()) if float(rho.max()) > 0 else 1.0
    # keep every island
    mask = cf._fill_mask_holes(rho > 0.003 * rmax)
    fes = np.full_like(rho, np.nan)
    on = mask & (rho > 0)
    fes[on] = -KT * np.log(np.clip(rho[on] / rmax, 1e-12, 1))
    return gx, gy, np.clip(fes, 0, 2)


def mark(ax, xy):
    ax.scatter(
        xy[0, 0], xy[0, 1], s=140, marker="*", c="k",
        edgecolors="white", linewidths=0.7, zorder=6, label=rf"GM ${GM_E:.3f}$",
    )
    ax.scatter(
        xy[1, 0], xy[1, 1], s=80, marker="D", c="k",
        edgecolors="white", linewidths=0.7, zorder=6, label=rf"ico ${ICO_E:.3f}$",
    )
    ax.legend(fontsize=8, frameon=True, fancybox=False, loc="best")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    energy, wells = load_book(HIST)
    rel = energy - energy.min()
    import lj38_fields as cf
    names = ["laplace", "gmcenter", "qe", "diffuse", "isomap"]
    for name in names:
        path = XYDIR / f"{name}.xy"
        if not path.exists():
            print("skip", name)
            continue
        xy = unit_xy(np.loadtxt(path))
        gx_e, gy_e, ehat = imq_field(xy, rel, ell=0.06)
        gx_o, gy_o, fes = occ_fes(xy, wells, cf)
        ehat = np.where(np.isfinite(fes), np.clip(ehat, 0, 8), np.nan)
        e_gm = float(ehat[np.abs(gy_e - xy[0, 1]).argmin(), np.abs(gx_e - xy[0, 0]).argmin()])
        e_ico = float(ehat[np.abs(gy_e - xy[1, 1]).argmin(), np.abs(gx_e - xy[1, 0]).argmin()])
        f_gm = cf.fes_at(gx_o, gy_o, fes, xy[0])
        f_ico = cf.fes_at(gx_o, gy_o, fes, xy[1])
        print(name, "Eimq GM/ico", e_gm, e_ico, "Focc GM/ico", f_gm, f_ico)

        fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.9), facecolor="white")
        m0 = axes[0].contourf(
            gx_e, gy_e, ehat, levels=np.linspace(0, 6, 25), cmap=PES, extend="max"
        )
        axes[0].contour(
            gx_e, gy_e, np.where(np.isfinite(ehat), ehat, np.nan),
            levels=np.linspace(0.25, 5.5, 12), colors="#1a1a2e", linewidths=0.35,
        )
        mark(axes[0], xy)
        axes[0].set_title(rf"{name}  IMQ energy")
        fig.colorbar(m0, ax=axes[0], fraction=0.046, pad=0.03).set_label(
            r"$E-E_{\mathrm{GM}}/\varepsilon$"
        )

        m1 = axes[1].contourf(
            gx_o, gy_o, fes, levels=np.linspace(0, 2, 21), cmap=PES, extend="max"
        )
        axes[1].contour(
            gx_o, gy_o, np.where(np.isfinite(fes), fes, np.nan),
            levels=np.linspace(0.15, 1.85, 10), colors="#1a1a2e", linewidths=0.35,
        )
        mark(axes[1], xy)
        axes[1].set_title(rf"{name}  leftover-well occupancy")
        fig.colorbar(m1, ax=axes[1], fraction=0.046, pad=0.03).set_label(r"$F/\varepsilon$")
        dest = OUT / f"elja_occ_lj38_{name}_imq.png"
        fig.tight_layout()
        fig.savefig(dest, dpi=170, facecolor="white")
        plt.close(fig)
        print("wrote", dest)

    # paper single: laplace IMQ energy, GM in the deepest well
    path = XYDIR / "laplace.xy"
    if path.exists():
        xy = unit_xy(np.loadtxt(path))
        gx, gy, ehat = imq_field(xy, rel, ngrid=240, ell=0.055)
        _, _, fes = occ_fes(xy, wells, cf, ngrid=240, sigma=3.2)
        ehat = np.where(np.isfinite(fes), np.clip(ehat, 0, 7), np.nan)
        fig, ax = plt.subplots(figsize=(6.6, 5.6), facecolor="white")
        mesh = ax.contourf(
            gx, gy, ehat, levels=np.linspace(0, 6, 25), cmap=PES, extend="max"
        )
        ax.contour(
            gx, gy, np.where(np.isfinite(ehat), ehat, np.nan),
            levels=np.linspace(0.25, 5.5, 12), colors="#1a1a2e", linewidths=0.4,
        )
        mark(ax, xy)
        ax.set_title("landscape $\\chi$  (Laplacian of the minima graph)")
        fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.03).set_label(
            r"$E-E_{\mathrm{GM}}/\varepsilon$"
        )
        dest = OUT / "elja_occ_lj38_landscape_imq.png"
        fig.tight_layout()
        fig.savefig(dest, dpi=190, facecolor="white")
        plt.close(fig)
        print("wrote", dest)


if __name__ == "__main__":
    main()

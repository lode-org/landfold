#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "matplotlib>=3.8", "pillow", "rgsafemath>=0.9"]
# ///
"""Boltzmann occupancy FES on landfold chi.

Leftover-well invert puts the GM on an empty island. Raw E triangulation
is not occupancy. Weight each packing family (or each quenched minimum)
by n exp(-(E-E_GM)/T) at Ceriotti's LJ38 melting T*=0.18, then the
same KDE occupancy invert as the teaching FES. The GM is the well.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BOOK = Path(os.environ.get("LJ38_BOOK", "/tmp/occ-book"))
OUT = ROOT / "docs" / "ceriotti-figs"
DECAF_E = BOOK / "lj38_decaf_e.hist"
DECAF_ASINH = BOOK / "lj38_decaf_asinh.ld"
DECAF_CER = BOOK / "lj38_decaf_cer.ld"
PROJ = BOOK / "lj38_asinh.proj"
ENERGY = BOOK / "lj38.energy"
CV = BOOK / "lj38.cv"
RENDER = BOOK / "render"

# Ceriotti JCTC 2013 melting temperature for LJ38.
TSTAR = 0.18
GM_E = -173.928427
ICO_E = -173.252378

PES = LinearSegmentedColormap.from_list(
    "ruhi_pes",
    ["#004D40", "#1E88E5", "#D81B60", "#FF655D", "#F1DB4B"],
    N=256,
)
ROW = {"fcc": 0, "ico": 1, "left": 147, "liquid": 36}
LABELS = {
    "fcc": "GM fcc",
    "ico": "ico",
    "left": "other packing",
    "liquid": "liquid",
}
ENERGIES = {"fcc": GM_E, "ico": ICO_E, "left": -170.67, "liquid": -168.05}
SIDX = {"fcc": 0, "ico": 40, "left": 1393, "liquid": 3674}
POS = {
    "fcc": (0.85, 0.34),
    "ico": (0.85, 0.76),
    "left": (0.13, 0.34),
    "liquid": (0.13, 0.76),
}


def load_xy(path: Path) -> np.ndarray:
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        p = line.split()
        rows.append([float(p[0]), float(p[1])])
    return np.asarray(rows)


def load_family_table(path: Path):
    wells, emin = [], []
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        p = line.split()
        wells.append(float(p[1]))
        emin.append(float(p[2]))
    return np.asarray(wells), np.asarray(emin)


def boltz_w(energy: np.ndarray, wells: np.ndarray | None = None, t: float = TSTAR) -> np.ndarray:
    """Give the lowest populated energy unit weight before counting wells."""
    energy = np.asarray(energy, dtype=float)
    if energy.ndim != 1 or not energy.size or not np.isfinite(energy).all():
        raise ValueError("Supply one finite energy per row")
    if not np.isfinite(t) or t <= 0:
        raise ValueError("The reduced temperature must be positive and finite")
    counts = np.ones_like(energy) if wells is None else np.asarray(wells, dtype=float)
    if counts.shape != energy.shape or not np.isfinite(counts).all():
        raise ValueError("Supply one finite well count per energy")
    populated = counts > 0
    if np.any(counts < 0) or not np.any(populated):
        raise ValueError("Nonnegative counts must include at least one occupied well")
    delta = energy[populated] - energy[populated].min()
    weights = np.zeros_like(energy)
    weights[populated] = np.exp(-delta / t) * counts[populated]
    return weights


def kde_fes(xy, weights, cf, ngrid=160, sigma=4.0):
    x, y = xy[:, 0], xy[:, 1]
    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    dx, dy = max(xmax - xmin, 1e-6), max(ymax - ymin, 1e-6)
    xmin -= 0.12 * dx
    xmax += 0.12 * dx
    ymin -= 0.12 * dy
    ymax += 0.12 * dy
    counts, xe, ye = np.histogram2d(
        x, y, bins=ngrid, range=[[xmin, xmax], [ymin, ymax]], weights=weights
    )
    rho = cf._blur2d(counts.T, sigma=sigma)
    gx = 0.5 * (xe[:-1] + xe[1:])
    gy = 0.5 * (ye[:-1] + ye[1:])
    rmax = float(rho.max())
    mask = cf._fill_mask_holes(rho > 0.004 * rmax)
    fes = np.full_like(rho, np.nan)
    on = mask & (rho > 0)
    fes[on] = -np.log(np.clip(rho[on] / rmax, 1e-12, 1))
    return gx, gy, np.clip(fes, 0, 2)


def load_frame(png: Path) -> Image.Image:
    arr = np.asarray(Image.open(png).convert("RGBA")).copy()
    lum = arr[:, :, :3].max(2)
    arr[lum < 40, 3] = 0
    ys, xs = np.where(arr[:, :, 3] > 10)
    if ys.size:
        pad = 8
        arr = arr[
            max(ys.min() - pad, 0) : ys.max() + pad + 1,
            max(xs.min() - pad, 0) : xs.max() + pad + 1,
        ]
    return Image.fromarray(arr)


def paint_fes(ax, gx, gy, fes):
    mesh = ax.contourf(gx, gy, fes, levels=np.linspace(0, 2, 21), cmap=PES, extend="max")
    ax.contour(
        gx,
        gy,
        np.where(np.isfinite(fes), fes, np.nan),
        levels=np.linspace(0.15, 1.85, 10),
        colors="#1a1a2e",
        linewidths=0.35,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return mesh


def mark_gm_ico(ax, xy):
    marks = (
        (xy[0], "*", 110, rf"GM ${GM_E:.3f}$"),
        (xy[1], "D", 70, rf"ico ${ICO_E:.3f}$"),
    )
    handles = []
    for tip, marker, size, lab in marks:
        h = ax.scatter(
            tip[0],
            tip[1],
            s=size,
            marker=marker,
            c="k",
            edgecolors="white",
            linewidths=0.6,
            zorder=6,
            label=lab,
        )
        handles.append(h)
    ax.legend(handles=handles, loc="best", fontsize=8, frameon=True, fancybox=False)


def plot_decaf_cmp(cf) -> None:
    wells, emin = load_family_table(DECAF_E)
    w = boltz_w(emin, wells)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), facecolor="white")
    mesh = None
    for ax, path, title in (
        (axes[0], DECAF_CER, rf"Ceriotti $\chi$  occupancy at $T^*={TSTAR}$"),
        (axes[1], DECAF_ASINH, rf"asinh $\chi$  occupancy at $T^*={TSTAR}$"),
    ):
        xy = load_xy(path)
        gx, gy, fes = kde_fes(xy, w, cf)
        mesh = paint_fes(ax, gx, gy, fes)
        mark_gm_ico(ax, xy)
        ax.set_title(title, fontsize=10)
        print(title, "F(GM)", cf.fes_at(gx, gy, fes, xy[0]), "F(ico)", cf.fes_at(gx, gy, fes, xy[1]))
    cax = fig.add_axes([0.30, 0.08, 0.40, 0.03])
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal")
    cb.set_label(r"$F/kT$  Boltzmann occupancy of leftover wells")
    cb.set_ticks([0, 0.5, 1, 1.5, 2])
    dest = OUT / "elja_occ_lj38_decaf_boltz.png"
    fig.savefig(dest, dpi=160, facecolor="white", bbox_inches="tight")
    print("wrote", dest)


def plot_decaf_teach(cf) -> None:
    wells, emin = load_family_table(DECAF_E)
    w = boltz_w(emin, wells)
    xy = load_xy(DECAF_ASINH)
    cv = np.loadtxt(CV)
    gx, gy, fes = kde_fes(xy, w, cf)
    fig = plt.figure(figsize=(13.0, 9.8), facecolor="white")
    ax = fig.add_axes([0.22, 0.20, 0.56, 0.64])
    ax.set_facecolor("white")
    mesh = paint_fes(ax, gx, gy, fes)
    cax = fig.add_axes([0.30, 0.10, 0.40, 0.026])
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal")
    cb.set_label(rf"$F/kT$  occupancy at $T^*={TSTAR}$ on asinh $\chi$ of DECAF $L^1$", fontsize=11)
    cb.set_ticks([0, 0.5, 1, 1.5, 2])
    for name, (fx, fy) in POS.items():
        j = ROW[name]
        tip = xy[j]
        img = load_frame(RENDER / f"lj38_{name}.png")
        fig.add_artist(
            AnnotationBbox(
                OffsetImage(img, zoom=0.095),
                (fx, fy),
                xycoords="figure fraction",
                frameon=False,
                box_alignment=(0.5, 0.5),
            )
        )
        ax.annotate(
            "",
            xy=tip,
            xycoords="data",
            xytext=(fx, fy),
            textcoords="figure fraction",
            arrowprops=dict(arrowstyle="-", color="k", lw=0.8),
        )
        fval = cf.fes_at(gx, gy, fes, tip)
        hax = fig.add_axes([fx - 0.09, fy - 0.22, 0.18, 0.075])
        bins = np.arange(4, 14)
        hax.bar(bins, cv[SIDX[name]], color="k", width=0.7)
        hax.set_xlim(3.5, 13.5)
        hax.set_xticks(bins)
        hax.set_xticklabels([str(int(b)) for b in bins])
        hax.tick_params(labelsize=6, length=2)
        hax.set_yticks([])
        hax.set_title(f"{LABELS[name]}  {ENERGIES[name]:.3f}  F={fval:.2f}", fontsize=8, pad=2)
        for spine in hax.spines.values():
            spine.set_linewidth(0.45)
        print(name, "F", fval, "boltz", float(w[j] / w.sum()))
    dest = OUT / "elja_occ_lj38_decaf_boltz_teach.png"
    fig.savefig(dest, dpi=170, facecolor="white")
    print("wrote", dest)


def plot_minima_boltz(cf) -> None:
    if not PROJ.is_file():
        print("skip 4042 boltz: no", PROJ)
        return
    xy = load_xy(PROJ)
    e = np.loadtxt(ENERGY)
    w = boltz_w(e)
    gx, gy, fes = kde_fes(xy, w, cf, sigma=5.0)
    gm = xy[int(np.argmin(e))]
    ico = xy[int(np.argmin(np.abs(e - ICO_E)))]
    fig, ax = plt.subplots(figsize=(6.6, 5.4), facecolor="white")
    mesh = paint_fes(ax, gx, gy, fes)
    ax.scatter(gm[0], gm[1], s=120, marker="*", c="k", edgecolors="white", linewidths=0.6, zorder=6, label=rf"GM ${GM_E:.3f}$")
    ax.scatter(ico[0], ico[1], s=70, marker="D", c="k", edgecolors="white", linewidths=0.6, zorder=6, label=rf"ico ${ICO_E:.3f}$")
    ax.legend(loc="best", fontsize=8, frameon=True, fancybox=False)
    ax.set_title(rf"asinh $\chi$ of $n_4\ldots n_{{13}}$  occupancy at $T^*={TSTAR}$")
    cb = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(r"$F/kT$")
    dest = OUT / "elja_occ_lj38_asinh_boltz.png"
    fig.tight_layout()
    fig.savefig(dest, dpi=170, facecolor="white")
    print(
        "wrote",
        dest,
        "F(GM)",
        cf.fes_at(gx, gy, fes, gm),
        "F(ico)",
        cf.fes_at(gx, gy, fes, ico),
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    import lj38_fields as cf
    plot_decaf_cmp(cf)
    plot_decaf_teach(cf)
    plot_minima_boltz(cf)


if __name__ == "__main__":
    main()

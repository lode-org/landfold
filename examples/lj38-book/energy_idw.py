#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.8", "numpy>=1.26", "scipy>=1.11"]
# ///
"""Map quenched energies and their uncertainty on the full projection plane."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist

ROOT = Path(__file__).resolve().parents[2]


def load_xy(path: Path) -> np.ndarray:
    xy = np.loadtxt(path)
    if xy.ndim != 2 or xy.shape[1] < 2:
        raise SystemExit(f"{path}: expected (*, >=2), got {xy.shape}")
    return np.asarray(xy[:, :2], dtype=float)


def load_energy(path: Path) -> np.ndarray:
    energy = np.loadtxt(path)
    return np.asarray(energy, dtype=float).reshape(-1)


def _support(xy, values):
    """Average coincident samples so the result is independent of row order."""
    points, inverse, counts = np.unique(
        xy, axis=0, return_inverse=True, return_counts=True
    )
    sums = np.bincount(inverse.ravel(), weights=values)
    return points, sums / counts


def predict(xy, energy, query, method="gp", *, length=None, noise=0.0025):
    """Return a full mean field, fractional latent variance and kernel length.

    The GP has a constant mean, a unit-amplitude inverse multiquadric kernel
    and a nugget expressed as a fraction of prior variance. IDW uses the six
    nearest distinct sites. It has no posterior variance.
    """
    if method not in {"gp", "idw"}:
        raise ValueError("use gp or idw")
    if len(energy) != len(xy) or len(energy) < 2:
        raise ValueError("provide at least two paired coordinates and energies")
    if not all(np.isfinite(a).all() for a in (xy, energy, query)):
        raise ValueError("coordinates, energies and queries must be finite")
    points, z = _support(xy, energy)
    count = len(points)
    if count < 2:
        raise ValueError("the map needs two distinct projected structures")
    tree = cKDTree(points)
    if method == "idw":
        distance, idx = tree.query(query, k=min(count, 6))
        weights = (distance[:, :1] / np.where(distance > 0, distance, 1)) ** 2
        weights[:, 0] = 1
        return (weights * z[idx]).sum(axis=1) / weights.sum(axis=1), None, None

    if length is None:
        local = tree.query(points, k=min(count, 5))[0]
        length = float(np.median(local[:, -1]))
    if not 0 < length < np.inf or not 0 < noise < np.inf:
        raise ValueError("length and noise must be finite and positive")

    def kernel(x):
        return 1 / np.sqrt(1 + cdist(points, x, "sqeuclidean") / length**2)

    gram = kernel(points)
    gram.flat[:: count + 1] += noise
    factor = cholesky(gram, lower=True)
    mean = z.mean()
    weights = cho_solve((factor, True), z - mean)
    field = np.empty(len(query))
    variance = np.empty_like(field)
    # Each query matrix uses at most 16 MiB, or a single column for larger fits.
    batch = max(1, min(4096, (16 * 1024**2) // (count * gram.itemsize)))
    for begin in range(0, len(query), batch):
        block = slice(begin, begin + batch)
        k = kernel(query[block])
        field[block] = mean + weights @ k
        basis = solve_triangular(factor, k, lower=True)
        variance[block] = 1 - np.einsum("ij,ij->j", basis, basis)
    if np.min(variance) < -1e-10:
        raise ArithmeticError("negative GP variance exceeds roundoff")
    return field, np.maximum(variance, 0), length


def paint(xy, energy, path, title, *, method, gm=None, ico=None, length=None):
    """Show the projection and the ordered measured energies on a common scale."""
    gm = int(np.argmin(energy)) if gm is None else gm
    z = energy - energy[gm]
    span = np.ptp(xy, axis=0)
    width = max(span.max(), 1e-8)
    ratio = np.clip((span[0] + 0.18 * width) / (span[1] + 0.18 * width), 0.94, 2.0)
    extent = np.array([ratio, 1]) * max(span[0] / ratio, span[1]) * 1.21
    centre = (xy.max(axis=0) + xy.min(axis=0)) / 2
    x, y = [
        np.linspace(c - s / 2, c + s / 2, n)
        for c, s, n in zip(centre, extent, (round(390 * ratio), 390), strict=True)
    ]
    grid = np.column_stack([a.ravel() for a in np.meshgrid(x, y)])
    field, uncertainty, scale = predict(xy, z, grid, method, length=length)
    field = field.reshape(len(y), len(x))
    if not np.isfinite(field).all():
        raise ValueError("the fitted field contains missing values")

    cmap = LinearSegmentedColormap.from_list(
        "depth", ["#191939", "#323275", "#265ba1", "#168b9b", "#58b99b", "#d9dc79", "#ffeaba"]
    )
    norm = Normalize(min(0, field.min()), max(field.max(), z.max(), 1e-8))
    map_width = 4.65 * ratio
    w, h = map_width + 4.63, 7.68
    right = map_width + 1.58

    def draw(dark):
        if dark:
            ink, muted, paper = "#e1edf4", "#b1cad8", "#101e2a"
            teal, grid_colour, outline = "#7bdacb", "#385464", paper
        else:
            ink, muted, paper = "#0e2438", "#455c6a", "#f9f8f3"
            teal, grid_colour, outline = "#006b68", "#cdd6d6", "white"
        plt.rcParams.update({
            "font.family": (["Atkinson Hyperlegible Next", "DejaVu Sans"]
                            if "Atkinson Hyperlegible Next" in font_manager.get_font_names()
                            else ["DejaVu Sans"]),
            "text.color": ink, "axes.labelcolor": ink, "axes.edgecolor": muted,
            "xtick.color": muted, "ytick.color": muted, "pdf.fonttype": 42,
        })
        fig = plt.figure(figsize=(w, h), facecolor=paper)
        def panel(left, bottom, width, height):
            return fig.add_axes([left / w, bottom / h, width / w, height / h], facecolor=paper)

        def label(left, bottom, text, size, **kwargs):
            fig.text(left / w, bottom / h, text, fontsize=size, **kwargs)

        model = "Gaussian process" if method == "gp" else "Inverse distance weighting"
        label(0.73, 7.24, "LANDFOLD     /     QUENCHED ENERGY", 10, weight="bold", color=teal)
        label(0.70, 6.72, title, 23, weight="bold")
        label(0.73, 6.39, f"{model}   ·   {len(energy):,} structures", 12, color=muted)
        ax = panel(0.77, 1.47, map_width, 4.65)
        heat = ax.pcolormesh(x, y, field, shading="auto", rasterized=True, cmap=cmap, norm=norm)
        ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), xlabel="Coordinate 1", ylabel="Coordinate 2")
        ax.set_aspect("equal")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.tick_params(labelsize=9)
        keys = []
        if uncertainty is not None:
            variance = uncertainty.reshape(field.shape)
            for level, style in [(0.05, ":"), (0.50, "--"), (0.95, "-")]:
                if variance.min() < level < variance.max():
                    ax.contour(x, y, variance, levels=[level], colors=[ink], linewidths=1.6,
                               linestyles=style, alpha=0.76)
                    ax.contour(x, y, variance, levels=[level], colors=[outline], linewidths=0.8,
                               linestyles=style)
                    keys.append(Line2D([], [], color=ink, ls=style, lw=1.6, label=f"{level:.0%}"))
        dots = dict(cmap=cmap, norm=norm, s=30 if len(z) < 150 else 9,
                    linewidths=0.8, edgecolors="white", zorder=4)
        ax.scatter(*xy.T, c=z, **dots)
        bar = fig.colorbar(heat, cax=panel(0.77, 0.69, map_width, 0.13), orientation="horizontal")
        bar.set_label(r"Energy above the lowest sample  /  $\varepsilon$", size=10)
        bar.ax.tick_params(labelsize=9, length=3)
        bar.outline.set_visible(False)

        order = np.argsort(energy, kind="stable")
        rank = np.argsort(order) + 1
        strip = panel(right, 3.93, 2.55, 1.75)
        strip.spines[["top", "right", "left"]].set_visible(False)
        strip.yaxis.set_major_locator(MaxNLocator(4))
        strip.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        strip.grid(axis="y", color=grid_colour, lw=0.8)
        strip.plot(rank[order], z[order], color=muted, lw=1, zorder=2)
        strip.scatter(rank, z, c=z, **dots)
        strip.margins(x=0.1, y=0.14)
        strip.tick_params(labelsize=9)
        strip.set_xlabel("Rank by energy", fontsize=10)
        label(right, 5.94, r"Sampled energy  /  $\varepsilon$", 13, weight="bold")
        markers = [(gm, "*", "#ffae24", "Lowest sample")]
        if ico is not None and ico != gm:
            markers.append((ico, "D", "#ef6374", "Icosahedral basin"))
        for j, (index, marker, colour, name) in enumerate(markers):
            for plot, loc in [(ax, xy[index]), (strip, (rank[index], z[index]))]:
                size = 210 if marker == "*" else 92
                plot.scatter(*loc, s=size if plot is ax else size * 0.30, marker=marker,
                             edgecolor=ink, lw=1, facecolor=colour, zorder=6)
            height = 3.0 - j * 0.76
            fig.add_artist(Line2D([right / w], [height / h], transform=fig.transFigure,
                                  ls="none", marker=marker, ms=13 if marker == "*" else 8,
                                  mec=ink, mfc=colour))
            label(right + 0.2, height - 0.05, name, 12, weight="bold")
            label(right + 0.2, height - 0.32, rf"E = {energy[index]:.5f} $\varepsilon$", 11, color=muted)
        if keys:
            label(right, 1.28, "Relative variance", 12, weight="bold")
            fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(right / w, 1.16 / h),
                       fontsize=10, frameon=False, handlelength=1.7, ncol=len(keys),
                       columnspacing=0.85, borderaxespad=0, borderpad=0)
            label(right, 0.54, f"Kernel length  {scale:.3g}", 10, color=muted)
        elif uncertainty is None:
            label(right, 1.1, f"Nearest sites   ≤ {min(6, len(z))}", 11, color=muted)
        return fig

    path.parent.mkdir(exist_ok=True, parents=True)
    web = path.suffix.lower() == ".png"
    for dark in (False, True) if web else (False,):
        with plt.rc_context():
            fig = draw(dark)
            try:
                if not dark:
                    fig.savefig(path, dpi=210)
                    if web:
                        fig.savefig(path.with_suffix(".pdf"), dpi=240)
                if web:
                    suffix = "-dark" if dark else ""
                    fig.savefig(path.with_name(f"{path.stem}-web{suffix}.png"), dpi=105)
            finally:
                plt.close(fig)
    print(f"{method}   {path.name}   {field.size} finite cells   minimum {energy[gm]:.8f}")


def reference_match(frame, name):
    """Compare LJ38 pair distances without depending on orientation or atom order."""
    source = ROOT / "examples" / "cosmo-lj38" / f"lj38_{name}.xyz"
    reference = np.loadtxt(source, skiprows=2, usecols=(1, 2, 3))
    return frame.shape == reference.shape and np.allclose(
        np.sort(pdist(frame)), np.sort(pdist(reference)), rtol=5e-4
    )


def reference_index(frames):
    source = ROOT / "examples" / "cosmo-lj38" / "lj38_ico.xyz"
    ref = np.loadtxt(source, skiprows=2, usecols=(1, 2, 3))
    distances = np.sort(pdist(ref))
    return next((i for i, frame in enumerate(frames)
                 if np.allclose(np.sort(pdist(frame)), distances, rtol=5e-4)), None)


def render_maps(xy, energy, path, title, *, method, gm=None, ico=None, length=None):
    if method == "auto":
        method = "both" if len(energy) <= 512 else "idw"
    if method == "both":
        if path.stem.endswith("_gp"):
            path = path.with_name(path.stem.removesuffix("_gp") + "_idw" + path.suffix)
        prefix = path.stem.removesuffix("_idw")
        paint(xy, energy, path, title, method="idw", gm=gm, ico=ico)
        path = path.with_name(prefix + "_gp" + path.suffix)
        method = "gp"
    paint(xy, energy, path, title, method=method, gm=gm, ico=ico, length=length)


def add_method(parser):
    parser.add_argument("--method", choices=("idw", "gp", "both", "auto"), default="idw",
                        help="auto includes a dense GP for up to 512 rows. "
                             "Explicit gp and both use quadratic memory in distinct sites.")
    parser.add_argument("--length", type=float, help="GP correlation length in map units")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xy", required=True, type=Path, help="landfold .proj / .ld")
    ap.add_argument("--energy", required=True, type=Path, help="one energy per row")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--gm-idx", type=int, default=None)
    ap.add_argument("--ico-idx", type=int, default=None)
    ap.add_argument("--title", default="Quenched structures")
    ap.add_argument("--book", type=Path, help="LJ38 book for identifying the icosahedron")
    add_method(ap)
    args = ap.parse_args()

    xy = load_xy(args.xy)
    energy = load_energy(args.energy)
    if energy.shape[0] != xy.shape[0]:
        raise SystemExit(f"energy {energy.shape} vs xy {xy.shape}")
    if len(energy) < 2 or not (np.isfinite(xy).all() and np.isfinite(energy).all()):
        ap.error("need at least two finite energy and coordinate rows")
    gm = int(np.argmin(energy)) if args.gm_idx is None else args.gm_idx
    if not 0 <= gm < len(energy) or energy[gm] != energy.min():
        ap.error("--gm-idx must identify a minimum-energy row")
    if args.ico_idx is not None and not 0 <= args.ico_idx < len(energy):
        ap.error("--ico-idx lies outside the book")
    ico = args.ico_idx
    if args.book is not None:
        from min_to_hist import load_book

        _, frames = load_book(args.book, 38)
        args.title = f"LJ38   /   {args.title}"
        if len(frames) != len(energy):
            ap.error("the coordinate book and the energy column must have the same rows")
        ico = reference_index(frames) if ico is None else ico
    render_maps(xy, energy, args.out, args.title, method=args.method,
                gm=gm, ico=ico, length=args.length)


if __name__ == "__main__":
    main()

#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "matplotlib>=3.8", "scipy>=1.11"]
# ///
"""Compare LJ38 structures by the 703 sorted pair distances per minimum.

Landfold embeds the landmark distances and projects all 4042 structures.
The optional MDS comparison places each structure at the nearest landmark.
The colours indicate energy above the global minimum.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib.tri import LinearTriInterpolator, Triangulation

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import occ_book_dpair as dp

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "docs" / "ceriotti-figs"
MINFILE = Path(os.environ.get("LFSTRUC_MIN", dp.MINFILE))
DEST = Path(os.environ.get("LFSTRUC_DEST", dp.BOOK / "cand-lfstruc"))
LANDFOLD = os.environ.get("LANDFOLD", "landfold")
N_LAND = int(os.environ.get("LFSTRUC_NLAND", "200"))
GM_E = dp.GM_E
ICO_E = dp.ICO_E
ASINH_NORM = 2.0 * float(np.arcsinh(1.0))


def farthest_on_d(dist: np.ndarray, nland: int, must) -> np.ndarray:
    n = dist.shape[0]
    chosen = []
    seen = set()
    for i in must:
        i = int(i)
        if 0 <= i < n and i not in seen:
            chosen.append(i)
            seen.add(i)
    dmin = np.full(n, np.inf)
    for i in chosen:
        dmin = np.minimum(dmin, dist[i])
    nland = min(max(nland, len(chosen)), n)
    while len(chosen) < nland:
        j = int(np.argmax(dmin))
        if j in seen:
            dmin[j] = -1.0
            continue
        chosen.append(j)
        seen.add(j)
        dmin = np.minimum(dmin, dist[j])
    return np.asarray(chosen, dtype=int)


def load_book():
    energy, frames = dp.load_min(MINFILE)
    hd = dp.pair_table(frames)
    if hd.shape != (4042, dp.N_PAIRS):
        raise SystemExit("unexpected SPD shape %s" % (hd.shape,))
    return energy, hd


def write_table(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, arr, fmt="%.8e")
    print("wrote", path, arr.shape)


def stress_asinh(xy: np.ndarray, dist: np.ndarray, sigma: float) -> float:
    """Kruskal-style chi^2 of landfold asinh F(D) vs F(d)."""
    n = xy.shape[0]
    d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(d, 0.0)
    fd = np.arcsinh(dist / sigma) / ASINH_NORM
    fd_ld = np.arcsinh(d / sigma) / ASINH_NORM
    np.fill_diagonal(fd, 0.0)
    np.fill_diagonal(fd_ld, 0.0)
    num = float(((fd - fd_ld) ** 2).sum())
    den = float((fd**2).sum())
    return num / den if den > 0 else float("nan")


def parse_stress(err_text: str) -> float | None:
    for line in err_text.splitlines():
        if line.lower().startswith("# stress"):
            try:
                return float(line.split()[-1])
            except ValueError:
                return None
    return None


def numpy_asinh_mds(dist: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    ash = np.arcsinh(dist / sigma) / ASINH_NORM
    np.fill_diagonal(ash, 0.0)
    return dp.torgerson(ash, 2)


def tri_field(xy: np.ndarray, energy: np.ndarray, ngrid: int = 220):
    """Piecewise-linear energy on the χ triangulation. Exact at samples."""
    rel = np.clip(energy - float(energy.min()), 0.0, None)
    pts, val = dp.unique_sites(xy, rel)
    gx, gy, xx, yy = dp.grid_box(xy, ngrid, 0.08)
    tri = Triangulation(pts[:, 0], pts[:, 1])
    zz = np.asarray(LinearTriInterpolator(tri, val)(xx, yy), dtype=float)
    span = float(np.linalg.norm(xy.max(0) - xy.min(0)))
    mask = dp.support_mask(pts, xx, yy, cutoff=0.08 * max(span, 1e-6))
    field = np.where(mask & np.isfinite(zz), np.clip(zz, 0.0, dp.EMAX), np.nan)
    return gx, gy, field


def project(work: Path, rows: int) -> dict:
    """Run the projection in the caller's allocation and validate every row."""
    binary = shutil.which(LANDFOLD)
    if not binary:
        raise FileNotFoundError(f"Cannot find {LANDFOLD}. Set LANDFOLD to the executable.")
    subprocess.run(
        ["bash", str(SCRIPTS / "occ_book_lfstruc_terra.sh")],
        env={**os.environ, "LANDFOLD": binary, "WORK": str(work)},
        check=True,
    )
    xy = np.loadtxt(work / "all.proj", ndmin=2, usecols=(0, 1))
    if xy.shape != (rows, 2) or not np.isfinite(xy).all():
        raise ValueError("Expected one finite pair of coordinates per structure")
    err = (work / "lm.err").read_text()
    return {"xy": xy, "err": err, "stress": parse_stress(err)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mds", action="store_true", help="use the nearest landmark in classical MDS")
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    energy, hd = load_book()
    gm, ico, d_gm = dp.find_motifs(energy, hd)
    refs = dp.match_refs(hd, energy)
    if refs.get("ico") and abs(refs["ico"]["E"] - ICO_E) < 1e-3:
        ico = int(refs["ico"]["idx"])
        print("ico reset to ref-matched idx", ico)
    print("USING GM", gm, float(energy[gm]), "ICO", ico, float(energy[ico]))

    hist40 = dp.dist_hist(hd, dp.N_BINS)
    write_table(DEST / "struc703.hist", hd)
    write_table(DEST / "struc40.hist", hist40)

    dist = dp.pairwise_l2(hd)
    np.save(DEST / "struc.d.npy", dist)
    pos = dist[dist > 0]
    sigma = float(np.median(pos)) if pos.size else 1.0
    sigma = max(sigma, 1e-9)
    print(
        "D(GM,ico)",
        float(dist[gm, ico]),
        "D med",
        sigma,
        "D max",
        float(dist.max()),
    )
    (DEST / "sigma.txt").write_text("%.10e\n" % sigma)

    land_idx = farthest_on_d(dist, N_LAND, (gm, ico))
    if land_idx[0] != gm or ico not in set(land_idx.tolist()):
        raise SystemExit("landmarks must pin GM and ico")
    d_lm = dist[np.ix_(land_idx, land_idx)]
    q = dist[:, land_idx]
    write_table(DEST / "D_lm.dist", d_lm)
    write_table(DEST / "Q.dist", q)
    np.savetxt(DEST / "land.idx", land_idx, fmt="%d")
    print("landmarks", len(land_idx), "first", land_idx[:8], "ico in", int(np.where(land_idx == ico)[0][0]))

    xy_init, ev_init = numpy_asinh_mds(d_lm, sigma)
    write_table(DEST / "init.xy", xy_init)
    print("init asinh MDS ev", ev_init)

    maps = {}
    meta = {}
    if not args.mds:
        result = project(DEST, len(hd))
        maps["lfstruc"] = result["xy"]
        meta["lfstruc"] = {
            "engine": "landfold",
            "stress": result["stress"],
            "err": result["err"].strip(),
        }
        print("landfold stress", result["stress"])
    else:
        print("Classical MDS and nearest landmark placement")
        xy_lm, ev_lm = numpy_asinh_mds(d_lm, sigma)
        # place every row at the LD of its nearest landmark
        nn = np.argmin(q, axis=1)
        xy_full = xy_lm[nn]
        maps["lfstruc"] = xy_full
        meta["lfstruc"] = {
            "engine": "numpy_asinh_mds",
            "stress": stress_asinh(xy_lm, d_lm, sigma),
            "ev": [float(x) for x in ev_lm],
        }
        write_table(DEST / "mds.xy", xy_full)
        print("MDS eigenvalues", ev_lm, "stress", meta["lfstruc"]["stress"])

    scores = []
    champion = None
    for name, xy in maps.items():
        write_table(DEST / f"{name}.xy", xy)
        gx, gy, field = tri_field(xy, energy, ngrid=220)
        rec = dp.score_energy(name, xy, gx, gy, field, energy, gm, ico)
        rec["engine"] = meta[name].get("engine")
        rec["stress"] = meta[name].get("stress")
        rec["fill"] = "tri"
        scores.append(rec)
        print(
            f"{name:12s} sep_norm={rec['sep_norm']:.4f} wells={rec['n_wells']} "
            f"two={rec['two_basins']} gm_well={rec['gm_in_well']} "
            f"deeper={rec['gm_deeper']} rim={rec['gm_on_rim']} "
            f"Egm={rec['Efill_GM']} Eico={rec['Efill_ico']} "
            f"stress={rec['stress']} verdict={rec['verdict']}"
        )
        dp.save_pair(
            xy,
            gx,
            gy,
            field,
            energy,
            gm,
            ico,
            DEST / f"{name}.png",
            name.replace("_", " "),
        )
        if name == "lfstruc":
            champion = (name, xy, gx, gy, field, rec)

    if champion is None:
        raise SystemExit("no lfstruc map")
    cname, cxy, cgx, cgy, cfield, crec = champion
    title = r"asinh $\chi$ of structure $D$ (sorted pairs)"
    if crec.get("engine") == "numpy_asinh_mds":
        title = r"asinh MDS of structure $D$ (sorted pairs)"
    dp.save_pair(
        cxy,
        cgx,
        cgy,
        cfield,
        energy,
        gm,
        ico,
        DEST / "elja_occ_lj38_lfstruc.png",
        title,
    )
    dp.save_pair(
        cxy,
        cgx,
        cgy,
        cfield,
        energy,
        gm,
        ico,
        FIGS / "elja_occ_lj38_lfstruc.png",
        title,
    )

    payload = {
        "n": int(len(energy)),
        "n_pairs": dp.N_PAIRS,
        "n_bins": dp.N_BINS,
        "n_land": int(len(land_idx)),
        "gm_idx": int(gm),
        "ico_idx": int(ico),
        "E_GM": float(energy[gm]),
        "E_ico": float(energy[ico]),
        "D_gm_ico": float(dist[gm, ico]),
        "sigma": sigma,
        "asinh_norm": ASINH_NORM,
        "n_gm_copies": int((d_gm < 1e-6).sum()),
        "refs": refs,
        "land_idx_head": [int(x) for x in land_idx[:12]],
        "meta": meta,
        "scores": scores,
        "note": "energy fill of structure-D chi; no occupancy leftover invert",
    }
    (DEST / "scores.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("wrote", DEST / "scores.json")
    print("FIG", FIGS / "elja_occ_lj38_lfstruc.png")
    print("OUT", DEST)
    print(
        "VERDICT",
        crec["name"],
        "two_basins",
        crec["two_basins"],
        "gm_in_well",
        crec["gm_in_well"],
        "gm_deeper",
        crec["gm_deeper"],
        "rim",
        crec["gm_on_rim"],
        "pass",
        crec["verdict"],
        "stress",
        crec["stress"],
    )


if __name__ == "__main__":
    main()

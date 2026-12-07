# landfold

**Landscape And Nonlinear Distance Folding Onto Low Dimensions** (MIT).

`landfold` implements sigmoid-distance embedding of high-dimensional molecular landscapes following Ceriotti, Tribello, and Parrinello (*PNAS* **2011**, [10.1073/pnas.1108486108](https://doi.org/10.1073/pnas.1108486108)).

## CLI Subcommands

| Subcommand | Role |
|---|---|
| `embed` | Torgerson MDS initialization + Polak-Ribiere CG (`Solver::Standard`), `--stoch`, `--anneal`, `--replica`, or `--highs` |
| `landmarks` | Gonzalez farthest-point landmark selection with optional `--voronoi` masses |
| `project` | Coarse-to-fine out-of-sample \(\chi\) grid projection with `--refine` |
| `dist` | Pairwise distance computation and histograms |
| `mds` | Classical Torgerson MDS (`--distances` prints sign-invariant pairwise distances) |
| `fes` | Occupancy free-energy surface \(F = -\ln(\rho/\rho_{\max})\) CSV/SVG and coordination-number histograms |

## Installation & Optional Features

- **Rust library & CLI:** `cargo build --release` (optional features: `parallel`, `python`, `plot`, `highs`, `readcon`, `readcon-chemfiles`, `hdf5`).
- **Python bindings:** `pip install landfold` (requires Python >= 3.10 and `numpy>=2.0,<3`).
- **Chemparseplot bridge:** `pip install 'landfold[chemparseplot]'` (`chemparseplot[neb]>=1.15,<2`).

## Ecosystem

- [eindir](https://eindir.rgoswami.me) — Typed ND objective primitives
- [readcon](https://readcon.rgoswami.me) — CON/CONVEL trajectory ingestion (`readcon-core` v0.26.0)
- [chemparseplot](https://chemparseplot.rgoswami.me) — Energy and FES representation plotting
- [rgpycrumbs](https://rgpycrumbs.rgoswami.me) — Chemical physics CLI visualization helpers

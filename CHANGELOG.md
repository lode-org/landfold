# Changelog

## [Unreleased]

## [0.9.0](https://github.com/lode-org/landfold/tree/v0.9.0) - 2026-12-31

- Depend on `rgsafemath-core` 0.25 and route production elementary and gamma
  computations across transfer functions, embedding kernels, Gaussian process
  fits, and scaling routines through certified `rgsafemath_core` kernels.
  Enforce `clippy.toml` disallowed-methods checks against uncertified host
  `f64` elementary methods.
- Allow `rgmin` 2.4. A new project can take the newest `rgmin` together with
  landfold again.

## [0.8.0](https://github.com/lode-org/landfold/tree/v0.8.0) - 2026-12-30

- Depend on `rgmin` 2.3 and `eindir-core` 0.8. Another crate can now take the
  newest rgmin 2 and `rgpot-core` 4.1 together with landfold. Rust code that
  hands an objective to landfold needs `eindir-core` 0.8 too.
- Read provenance records of rgpot and eindir with objective layout 1, as
  rgpot 3.8 and 4.0 write them, and with layout 3, as rgpot 4.1 writes them.
  Every other layout is refused. `EINDIR_OBJECTIVE_LAYOUTS` names the two.

## [0.7.0](https://github.com/lode-org/landfold/tree/v0.7.0) - 2026-12-30

- Added exact prefix screening and a shared grid geometry bank for grouped projection.
- Depend on `rgsafemath-core` 0.20 and re-export `division_cutoff_ge` from `rgsafemath_core`.

## [0.6.2](https://github.com/lode-org/landfold/tree/v0.6.2) - 2026-12-28

- Read the commit in `EINDIR_REVISION` from the `eindir-core` package that
  Cargo.lock names, instead of from a list that knew only 0.6.0. A build with
  another release had `unknown`, and `Provenance` refused it as the revision of
  an rgpot record. A build that finds no commit now prints a warning.
  When another crate depends on landfold, the lock of that crate counts.
- Depend on `rgmin` before 2.3. That release takes `eindir-core` 0.8, and a
  build without the lock of landfold took it and did not compile.

## [0.6.1](https://github.com/lode-org/landfold/tree/v0.6.1) - 2026-12-24

- Depend on `rgsafemath-core` 0.12. The lock takes `rgmin` 2.2.1 and
  `rgdesc-core` 0.4.4, which ask for the same version.
- Factor the covariance of the field GP with the `SpdFactor` of
  `rgsafemath-core` instead of a second Cholesky factorization. The message
  for a covariance that is not positive definite names the pivot that failed.

## [0.6.0](https://github.com/lode-org/landfold/tree/v0.6.0) - 2026-12-23

- Exit 0 and print nothing when a result written to the standard output meets
  a closed pipe. A full disk and every other write error are still printed
  and still exit nonzero.
- Read structures with readcon-core 0.27.3 from crates.io instead of 0.27.2
  from GitHub. One flag in the `pbc` entry of an extended XYZ file, as in
  `pbc=T`, counts for all three axes; it was refused. An axis without a
  lattice vector is open, also where the entry calls it periodic.
- Compute the descriptors with rgdesc-core 0.4. `featurize::rgdesc_core`
  re-exports this version, so code that builds its own plans moves to it. A
  `CellSpec` with a negative diagonal entry now finds all its neighbours. The
  chiral moment of `pair-angular-chiral` sums over all neighbours of an atom;
  it stopped after eight, and which eight depended on the order of the atoms.
- Minimize the stress with rgmin 2 from crates.io, the successor of
  xtsci-optimize. `Solver::Xtsci` is now `Solver::Rgmin` and
  `cg::minimize_xtsci` is `cg::minimize_rgmin`. Both take an
  `rgmin::Method`. The minimizer needs fewer steps and ends at another point
  within its tolerance: for 200 landmarks of LJ38 the stress is 0.0150839
  instead of 0.0150833, and a landmark moves by at most 0.11 in a map 18
  wide. With `tol = 1e-9` in `CgOpts` both give 0.0150812.
- Take eindir-core 0.6.0 from crates.io instead of a later commit on GitHub.
  Its objectives have layout 1, like those of rgpot 3.8 and rgmin, so
  landfold accepts the provenance records of these libraries. The later
  commit has layout 3. `EINDIR_REVISION` names the commit of the release.
- Take start coordinates with a stride in `minimize_stochastic`, for example a
  view that runs backwards. It panicked.
- Build a `ChiObjective` with `ChiObjective::try_new`, which returns an error
  where `ChiObjective::new` panics: for `d = 0` and for a number of coordinates
  that overflows. The panic names `d`.

## [0.5.0](https://github.com/lode-org/landfold/tree/v0.5.0) - 2026-12-23

- Remove the Cargo feature `plot`. It added plotters to the build and no
  code used it. `landfold fes --svg` draws the quick map, and chemparseplot
  draws the figures for a page.
- Put an empty hole of `landfold fes --floor` at the highest free energy of
  the map. It had the lowest, so an unsampled bin looked like the deepest
  basin.
- Compute the descriptors of a structure file with `landfold describe`:
  SOAP, ACE, Steinhardt order or pair functions from rgdesc, one row per
  frame for `embed`, `landmarks` and `project`. In Rust,
  `featurize_con_frames` takes the frames of a file, `featurize_trajectory`
  takes coordinates and `descriptor_plan` selects a descriptor by its name.
  The command needs the features `rgdesc` and `readcon`. The
  [worked example](https://landfold.rgoswami.me/getting-started.html#map-the-frames-of-a-structure-file)
  bends a water molecule.
- Keep the cell and the periodic axes of an extended XYZ file. The lattice
  vectors of a cell with an angle other than 90 degrees were transposed, and
  `pbc="F F F"` counted as periodic.
- Keep the complete engine stamp of an eOn run in a provenance record, with
  the length unit and the frame IDs of its structures.
  `Provenance::to_eon_artifact` and `Provenance::from_eon_artifact` exchange
  the record with the `landfoldArtifacts` entries of eOn's `JobResult`.
  `Provenance` and `EngineCompatibility` have new public fields, so code that
  builds them field by field must name these.
- Refuse a provenance record of eOn, rgpot or eindir when its protocol or its
  objective ABI is not the one of this build. `landfold fes` and the Python
  `*_result` functions check the record before they read a point.
- Write the provenance record of a structure file from an eOn run with
  `landfold provenance`: the SHA-256 digest of the file, its length unit, the
  frame IDs and the engine stamp in `results.dat`. In Rust, `eon_provenance`
  returns the record. Both need the feature `readcon`. The
  [worked example](https://landfold.rgoswami.me/getting-started.html#trace-a-map-to-its-eon-run)
  follows a small band of platinum.
- Exchange a result with eOn's `JobResult` from Python. `to_eon_artifact`
  turns the schema and the provenance of a result into an entry of
  `landfoldArtifacts`, and `from_eon_artifact` returns both.
- Fetch the published releases again when `docs/build.py` builds the manual.
  The download site refuses the default agent of urllib with status 403.
- Read HDF5 files with hdf5-metno 0.15.5. With 0.14.1 a crafted file could
  overwrite the stack of the program that reads it
  ([RUSTSEC-2026-0719](https://rustsec.org/advisories/RUSTSEC-2026-0719)).
  Only builds with the feature `hdf5` are affected.
- Use rgsafemath-core 0.11. The LJ38 example writes the same landmarks, map,
  projections and free energies as with 0.9, byte for byte.

## [0.4.1](https://github.com/lode-org/landfold/tree/v0.4.1) - 2026-12-19

- Keep Gaussian prototype labels unchanged when a descriptor is expressed
  in very small or very large units. Centre the coordinates before scaling
  so a constant column cannot hide a small separation along another axis.
  The [worked example](https://landfold.rgoswami.me/getting-started.html)
  follows two pairs across three choices of units.
- Select the structure nearest the subset centroid even when one
  descriptor is a large constant or the distances exceed the floating-point
  range. The tie tolerance stays in the original units.
- Use relative weights for mean shift. A sum larger than the floating-point
  range no longer changes the partition.
- Combine partial stresses, weights and gradients in fixed row order
  with compensated sums from rgsafemath. The LJ38 example includes a
  [check with one and two workers](https://landfold.rgoswami.me/getting-started.html#does-the-number-of-workers-change-the-map).
- Use the scaled norm in rgsafemath-core 0.9 for the HiGHS gradient check.
- Use scaled norms for the four LJ38 reference fingerprints, the largest
  residual force and the separation between sorted pair spectra. The force
  and duplicate cutoffs both stay at 0.0001 in reduced units.
- Draw both LJ38 maps with the published chemparseplot package. Both
  scripts read the projected frames in place, so a change of labels or
  colours leaves the coordinates untouched.
- Share the binned density estimate across the LJ38 comparison scripts.
  The reference labels in the comparisons use the same ten smooth
  coordination counts as the sample. The basin coordinate comes from
  chemparseplot.
- Use chemparseplot 1.18.3 or later in the two occupancy comparisons.
  A rounded CSV grid and the native array select the same 300 cells.
  The axes include both projected minima without adding them to the fit.
- Plot the full fit to LJ38 occupancy costs with its uncertainty contours.
  Save predictions, relative variance and all four projected structures
  alongside the [map](examples/cosmo-lj38/README.org#fit-the-occupancy-cost).
- Compare 3,451 measured committors with an inverse multiquadric
  Gaussian process fitted to log odds. The probability map and its
  contours use one fit. Export the training indices and the entire grid.
- Compute lengths in the research scripts with the same scaled reduction
  as the examples. The scripts declare their Python dependencies for
  `uv run --script`, including rgsafemath for vectors and rows.
- Run the SOAP comparison with the installed executable and the tracked
  descriptor routines. Keep the projected coordinates for the energy
  scores. A requested illustration with a moved marker has its own file.
- Restore the triangulated energy grid in the two-scale descriptor
  script and preserve its support mask outside the convex hull.
- Keep code samples and BibTeX entries intact in the plain text manual.

## [0.4.0](https://github.com/lode-org/landfold/tree/v0.4.0) - 2026-12-19

- Use rgsafemath for Euclidean distances, angles and compensated sums.
  Axis coordinates, basin probabilities and field predictions keep their
  scale when the units of a trajectory change. Strided inputs work too.
- Resolve symmetric sketch-map landmarks without collapsing a regular
  triangle to a single point.
- Read trajectories with readcon-core 0.27.2. Build the optional Chemfiles
  library from source with the host C++ toolchain.
- Build with Rust 1.89 or newer. Exercise the optional descriptor, readcon,
  Chemfiles and HDF5 paths alongside the Python bindings.
- Open the searchable references and the release statistics from the
  [manual](https://landfold.rgoswami.me/). The reading control keeps
  the scientific notation and figures in place.

## [0.3.0](https://github.com/lode-org/landfold/tree/v0.3.0) - 2026-12-16

- Add optional trajectory featurization (`--features rgdesc`).
  `landfold::featurize` computes periodic or open-boundary SOAP, ACE,
  pair, and Steinhardt matrices with `rgdesc-core` 0.1.1 and can fit a
  DECAF embedding from SOAP frames.
- Lock that crate from crates.io so `--locked` builds resolve the feature.

## [0.2.0](https://github.com/lode-org/landfold/tree/v0.2.0) - 2026-12-13

- Reproduce [six energy maps from 64 quenches](https://landfold.rgoswami.me/minima).
  Each view has a printable figure, a full-size PNG and a web preview.
  Compare the complete Gaussian process surface and variance contours
  with inverse distance weighting on the same minima.
- Draw [free energy and committor maps](https://landfold.rgoswami.me/getting-started)
  and compare the probabilities with the molecular geometries.
- Read and export [the method references](https://landfold.rgoswami.me/references)
  in BibTeX and CSL JSON. The manual supports offline builds from cached data.

- Add descriptor-agnostic DECAF with projectable classical MDS,
  broken-stick dimension selection, the paper bandwidth heuristic,
  mean-shift classes, fuzzy memberships, and medoid representatives.
- Add `BandwidthChoice::SeparatingGap`, which keeps a far-tail wiggle or a
  shoulder ripple from becoming the DECAF bandwidth. A gapless cloud uses its
  median nearest-neighbor distance, so a disordered embedding is not reported
  as one class. `BandwidthChoice::Paper` stays the published first minimum,
  and the default.
- Add `gaussian_prototype_partition` and `subset_medoid` for a weighted
  Gaussian partition of centered rows and a score-aware subset medoid.
- `pairwise_euclid` accepts a single coordinate column. That Gram is
  column-major, and both paths now read it in standard layout.
- Add `sketchmap`: a 2-D sketch-map fitted from a dissimilarity matrix, with
  out-of-sample projection by distance rows, embedding novelty and
  farthest-point landmarks. `SketchMapMinimizer::FixedStep`, the default, is
  the unnormalized fixed-step stress descent from classical MDS that amsel
  shipped; `SketchMapMinimizer::ConjugateGradient` runs `embed`.

## 0.1.0

MIT crate **landfold** (Landscape And Nonlinear Distance Folding Onto
Low Dimensions).

- Transfer functions, Euclid GEMM pairwise, χ with analytic gradient
- Default solver: Polak-Ribiere CG. Extra arms: stochastic pairs,
  annealing, replica exchange
- Torgerson and Halko MDS init, out-of-sample project, Gonzalez
  landmarks, FES invert
- C++ oracle goldens (`cpp_parity`), CPython `python` feature on
  pyo3 0.29
- Format-neutral `FrameBatch` ingestion through optional readcon,
  readcon-chemfiles, and Chemparseplot-compatible HDF5 adapters, with
  stable identities, units, cells, metadata, path observables, and gradients
- Runnable Python Chemparseplot HDF5 bridge with versioned Landfold results

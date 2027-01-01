# Landfold

Map high-dimensional structures onto a plane, project new configurations
onto that same map and see which measurements separate them.

![Measured probability of reaching basin B across 3,451 LJ38 frames, with four cluster structures and their coordination fingerprints](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/8b9739e6946cd01ffa137db6d5064d98d557aee0/landfold/lj38_committor-web.png)

The compact red region contains frames likely to reach basin B first.
Blue cells favour A. The numbered structures are independent projections.
The [companion density map](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/8b9739e6946cd01ffa137db6d5064d98d557aee0/landfold/lj38_fes-web.png) shows how
the sample density varies across the occupied cells.

[Watch the two packings and the projection in motion](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/8b9739e6946cd01ffa137db6d5064d98d557aee0/atlas/molecular-landscapes.mp4#t=7.5,22.5),
[watch the full film on Odysee](https://odysee.com/@rgvids/molecular-landscapes)
or [download the plates](https://huggingface.co/datasets/HaoZeke/plot-docs/tree/8b9739e6946cd01ffa137db6d5064d98d557aee0/atlas).
The film compares both structures on the same length scale.

[Download the Linux CLI or CPython 3.12 wheel of version 0.4.1](https://landfold.rgoswami.me/downloads/v0.4.1/)
or build the current version from source with Rust 1.89 or newer. The
[distance example](https://landfold.rgoswami.me/getting-started.html)
checks the same geometry across 400 orders of magnitude with
[rgsafemath](https://rgsafemath.rgoswami.me/).

## Reproduce the measured maps

With Rust and [uv](https://docs.astral.sh/uv/) installed, run these commands
from the repository root. The [LJ38 example](examples/cosmo-lj38/README.org)
includes the data and writes Portable Network Graphics (PNG), PDF, SVG and
the underlying grid to `examples/cosmo-lj38/out/`.

```sh
cargo build --release --locked --bin landfold
bash examples/cosmo-lj38/run.sh
```

## Where does the map extrapolate?

![Measured LJ38 committors beside the Gaussian process prediction with dashed uncertainty contours](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/c4acdfb16f0addd5640761d37f1fe982be231be0/landfold/lj38_committor_chemgp-web.png)

On the left are all 3,451 frames. On the right the dots mark the 400
used to fit the log odds. Colour gives the probability of reaching B first.
Dashed contours show relative variance in the log odds.

Keep the projected coordinates in place and run both fits.

```sh
uv run --script scripts/committor_chemgp.py --out examples/cosmo-lj38/out
uv run --script scripts/oos_chemgp.py --out examples/cosmo-lj38/out
```

[Compare committors, PDF](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/c4acdfb16f0addd5640761d37f1fe982be231be0/landfold/lj38_committor_chemgp.pdf) · [Training frames and arrays](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/c4acdfb16f0addd5640761d37f1fe982be231be0/landfold/lj38_committor_chemgp.npz) · [Occupancy fit, PDF](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/c4acdfb16f0addd5640761d37f1fe982be231be0/landfold/lj38_oos_chemgp.pdf)

[Download the printable figures](https://huggingface.co/datasets/HaoZeke/plot-docs/tree/8b9739e6946cd01ffa137db6d5064d98d557aee0/landfold) in PDF, PNG or SVG.
The example adapts [M. Ceriotti's exercise 5](https://github.com/lab-cosmo/sampling-tutorial/tree/bf9b1018215102021847ffb374706defbbe0c16e/ex5) under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Landfold (Landscape And Nonlinear Distance Folding Onto Low Dimensions)
implements sketch-map following Ceriotti, Tribello and
Parrinello, *Proceedings of the National Academy of Sciences* **2011**,
[10.1073/pnas.1108486108](https://doi.org/10.1073/pnas.1108486108).
Each published kernel cites its paper in rustdoc.

## CLI

```
landfold embed -D 10 -d 2 --fun-hd ceriotti,5,8,1 --fun-ld ceriotti,5,2,2 \
    --preopt 100 --grid 8,21,201 --gopt 10 -v < hd.dat
landfold landmarks -D 30 -n 200 --mode minmax --seed 1 --indices < hd.dat
landfold project -D 30 -d 2 --high-file lm.hd --low-file lm.ld \
    --grid 1.0,21,201 --refine 3 < frames.dat
landfold dist -D 30 < hd.dat
landfold dist -D 30 -d 2 --low-file lm.ld --nbin 80 < hd.dat
landfold mds -D 30 -d 2 --distances < hd.dat
landfold fes --input ld.dat --svg fes.svg --csv fes.csv \
    --frames frames.xyz --cn-csv cn.csv
landfold describe --input frames.con --descriptor soap > hd.dat
landfold provenance --input neb.con --results results.dat --run-id band > record.json
rgpycrumbs landfold plot-energy --input cloud.energy.csv \
    --output energy.png --frame rmsd --method grad_imq
rgpycrumbs landfold plot-fes --input fes.csv --output fes.png \
    --kt 0.168 --fmax 2 --method grad_imq
```

Energy on the 2D plane is the MethodsX representation
(`plot.representation.plot_energy`, `rgpycrumbs landfold plot-energy`).
`landfold fes --svg` is the occupancy heatmap. Occupancy publication
figures use `plot.landfold.plot_fes` via `rgpycrumbs landfold plot-fes`.

`--stoch`, `--anneal`, `--replica`, and `--highs` (needs
`--features highs`) are extra solver arms. `--highs` is
bound-constrained L-BFGS-QP via HiGHS.
For the HiGHS arm, the `--trust` option sets the per-coordinate trust radius
and `--box lo,hi` applies uniform coordinate bounds. Without `--trust`, the
CLI scales the initial radius from the low-D coordinate span; an explicit
value remains absolute.
`Solver::Standard` (full-pair Polak-Ribiere CG) stays the default.
`landfold mds` is the Torgerson (1952)
initialiser; `--distances` prints pairwise distances of the embedding
(the C++ Torgerson pairwise invariant).

`--stretch refs.cv` lengthens high-D distances along a named contrast
(two reference rows). \(\alpha\) is the maximum a posteriori (MAP)
estimate of a one-dimensional posterior: pair labels (same class /
different) are Bernoulli with probability \(F(D(\alpha))\), the same
transfer as χ, flat prior on \(\alpha\ge 0\). The plug-in median of
\((\sigma^2-D_0^2)/p^2\) is printed as `plugin` and is biased high. Pass
`--alpha` only to override.

`landfold embed --phate` is Moon et al., *Nat. Biotechnol.* **37**, 1482
(2019), [10.1038/s41587-019-0336-3](https://doi.org/10.1038/s41587-019-0336-3):
locally scaled diffusion (Rohrdanz, Zheng, Maggioni, Clementi,
*J. Chem. Phys.* **134**, 124116 (2011)) raised to a von Neumann
entropy time, then Torgerson multidimensional scaling (MDS) of the
information-potential distance. `landfold project --phate` places new rows
by a Nyström potential and a metric MDS fit against the stored landmark
map. This diffusion-potential arm operates on transition probabilities
directly without a Ceriotti transfer or χ stress.

The `--nearfar` arm replaces the Ceriotti transfer with identity on the
near band `D≤σ` and the far band `D≥τ` (where Ceriotti's sigmoid sends
every large `D` toward 1, collapsing far-pair separation) plus a Riesz
`s=2` energy (Saff-Kuijlaars) for spacing. Cuts default to the pairwise
25th and 75th percentiles, preserving metric distances rather than
flattening by rank.

`landfold embed --bands` keeps all three scales: identity on `D≤σ`,
Ceriotti χ on the mid window (default HD `ceriotti,knee,8,1` and LD
`ceriotti,knee,2,2` when `--fun-hd` is identity), PaCMAP
`1/(1+d²)` repulsion on `D≥τ`, and identity on the `--pin-k`
largest far pairs (the diameter). A target `d=D` on every far pair
is 2-D isometric MDS of the tail and shrinks the
transition-state ensemble (TSE) tip gap. `--warm` steps run mid χ only so
the lobes form before far repulsion. `--init` starts from an existing map
and, with default knobs, is a short polish (`riesz=0`, `warm=0`,
`far-weight=0.5`, 80 steps): that is the TSE run that beats Ceriotti tip
gap and `|corr ξ|`. Riesz `s=2` is near-band only.

For a linear contrast map on the same TSE sample,
`landfold embed --axis refs.cv` projects onto the contrast of two
reference rows: \(s_1(x)=(x-a)\cdot u/\|b-a\|\) so \(s_1(a)=0\),
\(s_1(b)=1\), and remaining coordinates come from residual principal
components. Lean `axis_diff` verifies isometry along that one-dimensional
subspace, and `landfold project --axis` reapplies the same formula. Because
the TSE file `ts.all` omits the crystal structures, occupancy of that
sample reflects only transition frames; a sample that includes the
references recovers the basins, with \(s_1(1-s_1)\) as the two-well field
along that contrast coordinate.

`landfold embed --pacmap --w1 --uniform` is near-to-near / far-to-far
(Wang, Huang, Rudin, Shaposhnik, *J. Mach. Learn. Res.* **22**, 2021) on
the 1-Wasserstein metric of the coordination histograms, then a
rank-uniform map of each coordinate. `landfold project --pacmap` is k-NN
interpolation of that landmark map.

`asinh,sigma` is a non-saturating transfer:
\(F(x)=\mathrm{asinh}(x/\sigma)/(2\,\mathrm{asinh}\,1)\), so \(F(\sigma)=1/2\)
and far distances stay ordered. Use it on the published landmark
path (`--init-f --preopt`), not as a polish of a Ceriotti map.
`ts,sigma,a,b` is Ceriotti `(sigma,a,b)` on `[0, σ]` and the
asinh tail past `σ`, matched at `F(σ)=1/2`. Near pairs follow
the 2011 sigmoid; far distances stay ordered.
`--midweight` restricts χ to mid-scale pairs `F(D)(1-F(D))`.
The quality figure is the 2011 joint \(P(D,d)\).

To map a scalar observable on that same 2011 quality figure, we compute
the MethodsX field with `landfold field --refs a,b --low-file chi.ld`. In
contrast to occupancy inversion, this fit yields the basin coordinate
\(\xi=d(x,a)/(d(x,a)+d(x,b))\) of the high-D descriptors via a type-II MAP
inverse-multiquadric GP (ChemGP negative log-likelihood (NLL) on
\(\log\ell\)), and the result reports posterior variance as reliability.

`landfold embed --gapsplit` is the map licensed by
`lean/LandfoldAlg`: the second eigenfunction `ψ` of the locally
scaled walk, then Ceriotti χ only on pairs with `|Δψ| ≤ τ`. The
displayed coordinates are `(ψ, s)`. Stretch *inserts* a named coordinate;
gap-split *removes* the coordinate the sample already carries. See
`lean/Statement.md`.

`landfold embed --preopt` / `--grid` / `--gopt` is the C++ `dimred`
mix-down path (identity MDS, then sigmoid χ, then pointwise grid).
`-v` writes `# Error in fitting LD points:` on stdout. `landfold
project` places new high-D rows by a coarse then fine χ grid and
optional `--refine` Polak-Ribiere steps; `--print-error` appends χ
and the nearest-landmark distance. `landfold landmarks` is C++
`dimlandmark` (`--mode stride|random|minmax|resample|staged`;
`--voronoi` for Voronoi masses). `landfold dist --low-file` is
`dimdist`: the joint \(P(D,d)\) histogram Ceriotti used as the
quality picture.
`landfold fes` writes `F = -kT ln(rho/rhomax)` as CSV/SVG; `--frames`
plus `--cn-csv` is the coordination histogram of the cluster-FES
figure class. `--blur`, `--floor`, and `--fmax` match that panel.

The public Ceriotti comparison script runs the bundled LJ38 teaching set
and the beta-hairpin landmark set when the external sketch-map examples are
available:

```
LANDFOLD=target/release/landfold \
SKETCHMAP_PROTEIN=/path/to/sketchmap/examples/protein \
scripts/ceriotti_public_bench.sh
```

The Ceriotti comparison script reports stress and wall time for the
standard, rgmin L-BFGS, and HiGHS arms, including a published-map polish
with an explicit trust radius.

## Clustering atomic environments

`decaf_from_descriptors` implements the descriptor-independent stages of
Density-based Clustering of Atomic Environments (DECAF), following Lai et
al., *J. Chem. Phys.* **159**, 024129 (2023),
[10.1063/5.0160369](https://doi.org/10.1063/5.0160369). It accepts
descriptor rows and uses Euclidean dissimilarity;
`decaf_from_dissimilarity` accepts a precomputed matrix. The default uses
Eq. 5 broken-stick dimensionality and the paper's Gaussian-smoothed
first-minimum kernel width with `sigma_smear = 0.0092`.
`BandwidthChoice::SeparatingGap` counts a dip only when it is a gap between
modes, and partitions a gapless cloud at its median nearest-neighbor
distance instead of its diameter, so a disordered embedding is not one
class. Explicit dimensions and kernel widths are available through
`DecafOptions`.

The partition routine `gaussian_prototype_partition` subtracts the mean
from descriptor rows, merges near-duplicate prototypes inside a
caller-supplied fraction of the cloud radius, and runs a weighted Gaussian
mean shift at a second fraction of that radius. `subset_medoid` is the row
nearest the centroid of a caller-supplied index subset. Distances within
`1e-12` are ties, broken by the higher optional score and then by the
smaller index.

The fitted `Decaf` value retains the Eq. 3 eigenvalue-weighted projector for
out-of-sample embedding, hard mean-shift labels, normalized fuzzy
memberships, and one observed medoid representative per class. It is generic
over descriptors. With the feature `rgdesc`, `decaf_from_soap_frames` computes
the Smooth Overlap of Atomic Positions (SOAP) rows of the frames first.

C++ goldens are `tests/goldens/cpp_oracle.txt`, rebuilt on the remote
builder by `scripts/gen_cpp_goldens.sh` against the HaoZeke `addLocks`
tree (`SKMAP_SRC`). `cargo test --release --test cpp_parity` loads that file.

## Python

`--features python` binds `embed_euclid`, `project_euclid`,
`farthest_euclid`, `fes_xy`, `pairwise_euclid`, `mds_euclid`,
`suggest_scale`, and `joint_hist`. The corresponding `*_result` functions
return dictionaries tagged with `landfold.*.v1` schemas and retain stress,
density, χ, nearest-landmark diagnostics, and caller-supplied source metadata
for plotting adapters. pyo3/numpy stay on 0.29 so the graph
shares one major with dlpk 0.4.1. dlpk's `pyo3` feature stays off
(`pyo3-ffi` is `links = "python"`). Build the wheel with uv and the
Rust toolchain. Use a clean `dist` directory to select the wheel
from this build.

```bash
uv run --no-project --python 3.12 --with 'maturin>=1.7,<2' \
  maturin build --locked --release -i python --out dist
wheels=("$PWD"/dist/landfold-*.whl)
uv run --no-project --python 3.12 --with "${wheels[0]}[chemparseplot]" \
  python -c "import landfold; print(landfold.fes_xy.__doc__)"
```

The structured dictionaries use `coordinates` plus `stress` for embeddings,
`coordinates` plus `chi`, `nearest_distance`, and `nearest_index` for
projections, and `x`, `y`, `free_energy`, and `density` for free-energy
surface (FES) results. Each includes a `schema` key and a `metadata`
dictionary. The `*_result` functions require `metadata["provenance"]` with
schema `landfold.provenance.v1`, `run_id`, a `sha256:`-prefixed input
digest, `engine_id`, `protocol_family`, protocol major/minor, ABI layout,
and DLPack major/minor fields. `rgpot` records also require the exact
40-digit `eindir_revision`. This keeps a low-dimensional plot joinable to
the exact anneal/rgpot source without making Landfold evaluate the
objective engine. Landfold reads the objective layouts 1, of rgpot 3.8 and
4.0, and 3, of rgpot 4.1. A record of eOn, rgpot or eindir with another
protocol, layout or ABI raises `ValueError` before any numerical work.

A record from `landfold provenance` also carries the engine provenance
metadata, the length unit, and the frame IDs of an eOn run. `to_eon_artifact`
turns the schema and the record of a result into an entry of
`landfoldArtifacts` in eOn's `JobResult`, and `from_eon_artifact` returns
both:

```python
entry = landfold.to_eon_artifact(result["schema"], result["metadata"]["provenance"])
schema, record = landfold.from_eon_artifact(entry)
```

```
bash scripts/check_pyo3_pin.sh
cargo tree -e features --features python
```

`landfold --help` records the pin. The CLI binary links only Rust crates
and leaves pyo3 confined to the Python extension.
Python builds expose `landfold.eindir_revision`, the commit of the
`eindir-core` in `Cargo.lock`. When another crate depends on landfold, the
build uses the lock above its target folder; set `LANDFOLD_EINDIR_REVISION`
there if the target folder is elsewhere and the crate locks or replaces
`eindir-core` differently. The build reads it from the package that Cargo
downloaded or vendored, or from the lock for a Git source. A path dependency
names no commit, and neither does a package made from a checkout with
uncommitted changes: set `LANDFOLD_EINDIR_REVISION` at build time. This
variable also replaces a commit that the build finds. The HDF5 bridge copies
the value into provenance.

## Trajectory readers and plotting adapters

The optional `readcon` feature reads canonical `.con` and `.convel` files
through `readcon-core` while keeping complete `ConFrame` values available
for headers, units, atom IDs, and optional sections:

```
cargo add --git https://github.com/lode-org/landfold landfold --features readcon
cargo add --git https://github.com/lode-org/landfold landfold --features readcon-chemfiles
cargo add --git https://github.com/lode-org/landfold landfold --features hdf5
```

`readcon-chemfiles` adds foreign trajectory ingress through readcon's
chemfiles conversion layer. Use `read_con_frames` or
`read_trajectory_frames` when frame metadata is needed (`read_frames` selects
one of them from the name of the file), and the corresponding
`*_positions` helpers when a validated `(n_atoms, 3)` array is the algorithm
input. `read_con_batch` and `read_trajectory_batch` expose the same inputs as a
format-neutral `FrameBatch`, retaining frame IDs, atom IDs, the length unit, and
typed per-frame JSON metadata in `FrameBatch::metadata`. The `.con` and
Chemfiles adapters also preserve stable per-atom chemical symbols in
`FrameBatch::atom_symbols`.
All frames in a trajectory must retain the same atom IDs, symbols, and count.

This feature builds Chemfiles from source with the host C++ toolchain.
It uses the same readcon import path as the Python wheels. If CMake
version rejects Chemfiles' legacy minimum-version declaration, configure the
native build with `CMAKE_POLICY_VERSION_MINIMUM=3.5`. The lean `readcon`
feature works without Chemfiles or CMake.

Using the lean `readcon` feature, `landfold provenance` and
`eon_provenance` write the provenance record of a structure file from an
eOn run: its SHA-256 digest, the engine metadata in `results.dat`, the
length unit, and the frame IDs. `landfold fes` copies the record into a
map, and `Provenance::to_eon_artifact` turns it into an entry of
`landfoldArtifacts` in eOn's `JobResult`. The
[manual](https://landfold.rgoswami.me/getting-started.html) traces a small
band of platinum.

With the feature `rgdesc`, `landfold describe` and
`featurize::featurize_con_frames` compute one row of SOAP, Atomic Cluster
Expansion (ACE), Steinhardt, or pair descriptors for every frame. Each
frame brings its own species, cell, and periodic directions. The
[manual](https://landfold.rgoswami.me/getting-started.html) maps the 31
frames of a bending water molecule.

The adapter functions are also re-exported at the crate root when their
feature is enabled, so `landfold::read_con_batch` and
`landfold::read_trajectory_batch` are available without importing the module.

Those re-exported adapters return a `FrameBatch`, and
`FrameBatch::flattened_points` converts that contract to one
`(n_atoms * 3)` row per frame for distance embedding. The inverse
`FrameBatch::from_flattened_points` validates HDF5/NumPy-style arrays
before restoring frame and atom identity:

```rust
let batch = landfold::FrameBatch::from_flattened_points(
    points,
    atom_ids,
    frame_ids,
    Some("angstrom".into()),
)?;
let embedding = landfold::embed_points(batch.flattened_points()?.view(), &metric, &opts)?;
```

The optional `hdf5` feature reads the chemparseplot interchange layout directly
in Rust. It consumes `/path/images`, and optionally `/path/frame_ids`,
`/path/energies`, `/path/f_para`, `/path/rxn_coord`, `/path/gradients`, `/metadata/atom_ids`,
`/metadata/atomic_numbers`, and `/metadata/cell`, returning the same validated
`FrameBatch`. `/metadata/atom_symbols` is also accepted for stable chemical
identity. Atomic numbers, symbols, and a finite 3-by-3 cell are retained as
typed fields; Chemparseplot's flattened nine-element cell representation is
normalized to that same 3-by-3 field. Per-image gradients are retained as
`FrameBatch::gradients` with shape `(n_frames, 3 * n_atoms)`.
`/metadata/length_unit` is retained as `FrameBatch::length_unit` when present;
string metadata accepts variable-length Unicode or American Standard Code
for Information Interchange (ASCII) and fixed-width ASCII datasets up to
1024 bytes per value.
Per-image path observables are available through
`FrameBatch::frame_metadata` when present:

```rust
let batch = landfold::read_hdf5_batch(path)?;
```

HDF5 is an optional native dependency. `readcon` remains the canonical
`.con` reader, `readcon-chemfiles` remains the broad foreign-format
ingress, and all three adapters converge on `FrameBatch` before embedding.
The Rust HDF5 adapter retains coordinate identity and the scalar path
observables needed for profile analysis; the Python ChemGP bridge also
forwards richer source metadata around the same coordinate contract.

For ChemGP nudged elastic band (NEB) HDF5 files, the runnable
[`examples/chemparseplot_hdf5.py`](examples/chemparseplot_hdf5.py) bridge uses
`chemparseplot.parse.trajectory.hdf5.load_neb_result`, rearranges its image
path, and forwards source metadata to `embed_euclid_result`. The bridge
records explicit frame and atom IDs, preserves optional ChemGP metadata
such as atomic numbers and cells, and retains finite per-image `energies`,
`f_para`, and `rxn_coord` under `metadata["path_observables"]`. It also
retains the validated flattened force-gradient array under
`metadata["path_gradients"]`, storing `None` whenever the source omits a
length unit rather than guessing one.

## License

Massachusetts Institute of Technology (MIT) license. See `CITATION.cff` for
the papers to cite with the method.

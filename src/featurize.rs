//! Descriptor matrices of atomic frames, computed by `rgdesc-core`.
//!
//! A trajectory becomes one row per frame, for any [`Descriptor`] plan: SOAP,
//! ACE, inverse distances, Morse pairs, the pair-angular-chiral spectrum or
//! Steinhardt order parameters. Every map of this crate takes the matrix.
//!
//! ```
//! use landfold::featurize::featurize_trajectory;
//! use landfold::featurize::rgdesc_core::{CellSpec, SoapConfig, SoapDescriptor};
//! use landfold::{
//!     DecafOptions, Euclid, IterOpts, PacmapOpts, PhateOpts, decaf_from_descriptors, embed_points,
//!     pacmap_embed, phate_embed,
//! };
//!
//! // A bond that grows from 1.0 to 1.2.
//! let frames: Vec<_> = (0..12)
//!     .map(|k| vec![[0.0; 3], [1.0 + 0.2 * f64::from(k) / 11.0, 0.0, 0.0]])
//!     .collect();
//! let plan = SoapDescriptor::new(SoapConfig::default()).unwrap();
//! let soap = featurize_trajectory(&plan, &frames, None, CellSpec::Free)?;
//!
//! let classes = decaf_from_descriptors(soap.view(), &DecafOptions::default())?;
//! let sketch_map = embed_points(soap.view(), &Euclid, &IterOpts::default())?.low;
//! let (phate, _) = phate_embed(soap.view(), &Euclid, &PhateOpts::default())?;
//! let pacmap = pacmap_embed(soap.view(), &Euclid, &PacmapOpts::default())?;
//! # assert_eq!(classes.labels().len(), 12);
//! # assert!([sketch_map, phate, pacmap].iter().all(|map| map.dim() == (12, 2)));
//! # Ok::<(), landfold::LandfoldError>(())
//! ```

use crate::decaf::{Decaf, DecafOptions, decaf_from_descriptors};
use crate::error::{LandfoldError, Result};
use ndarray::Array2;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
#[cfg(feature = "readcon")]
use readcon_core::{
    helpers::symbol_to_atomic_number,
    types::{ConFrame, FrameHeader},
};
use rgdesc_core::{
    AceConfig, AceDescriptor, CellSpec, DescError, Descriptor, InverseDistanceConfig,
    InverseDistanceDescriptor, MorsePairConfig, MorsePairDescriptor, PairAngularChiralConfig,
    PairAngularChiralDescriptor, SoapConfig, SoapDescriptor, SteinhardtConfig,
    SteinhardtDescriptor, SystemView,
};
use serde_json::Value;

/// The crate that defines the plans, their settings and the cells.
pub use rgdesc_core;

/// The names that [`descriptor_plan`] knows.
pub const DESCRIPTORS: [&str; 6] = [
    "soap",
    "ace",
    "inverse-distance",
    "morse-pair",
    "pair-angular-chiral",
    "steinhardt",
];

fn refused(error: DescError) -> LandfoldError {
    LandfoldError::Msg(format!("rgdesc: {error}"))
}

/// Build a plan from its name in [`DESCRIPTORS`].
///
/// `settings` is a JSON object with the fields of the configuration in
/// `rgdesc-core` that differ from its defaults, for example
/// `{"cutoff": 5.0, "species_vocab": [1, 8]}` for `soap`.
///
/// # Errors
///
/// An unknown name, a field that the configuration does not have, or a value
/// that it refuses.
pub fn descriptor_plan(name: &str, settings: &Value) -> Result<Box<dyn Descriptor>> {
    let unreadable =
        |error: serde_json::Error| LandfoldError::Parse(format!("settings of {name}: {error}"));
    macro_rules! plan {
        ($config:ty, $new:expr) => {{
            let defaults = serde_json::to_value(<$config>::default()).map_err(unreadable)?;
            let config: $config =
                serde_json::from_value(replace_fields(defaults, settings)?).map_err(unreadable)?;
            Box::new($new(config).map_err(refused)?)
        }};
    }
    Ok(match name {
        "soap" => plan!(SoapConfig, SoapDescriptor::new),
        "ace" => plan!(AceConfig, AceDescriptor::new),
        "inverse-distance" => plan!(InverseDistanceConfig, |config| Ok(
            InverseDistanceDescriptor::new(config)
        )),
        "morse-pair" => plan!(MorsePairConfig, MorsePairDescriptor::new),
        "pair-angular-chiral" => plan!(PairAngularChiralConfig, PairAngularChiralDescriptor::new),
        "steinhardt" => plan!(SteinhardtConfig, SteinhardtDescriptor::new),
        _ => {
            return Err(LandfoldError::Msg(format!(
                "unknown descriptor {name}, expected one of {}",
                DESCRIPTORS.join(", ")
            )));
        }
    })
}

fn replace_fields(mut config: Value, settings: &Value) -> Result<Value> {
    let (Some(fields), Some(changes)) = (config.as_object_mut(), settings.as_object()) else {
        return Err(LandfoldError::Parse(
            "descriptor settings must be a JSON object".into(),
        ));
    };
    for (name, value) in changes {
        let Some(field) = fields.get_mut(name) else {
            let known: Vec<_> = fields.keys().map(String::as_str).collect();
            return Err(LandfoldError::Parse(format!(
                "unknown descriptor setting {name}, expected one of {}",
                known.join(", ")
            )));
        };
        *field = value.clone();
    }
    Ok(config)
}

/// Evaluate `plan` on every frame: one row per frame.
///
/// The frames share the species and the cell.
///
/// # Errors
///
/// No frame, a frame that the plan refuses, or rows of different length. The
/// pair plans and the aggregation `PerAtom` give a row that grows with the
/// number of atoms, so they need the same number in every frame.
pub fn featurize_trajectory(
    plan: &dyn Descriptor,
    frames: &[Vec<[f64; 3]>],
    species: Option<&[u32]>,
    cell: CellSpec,
) -> Result<Array2<f64>> {
    matrix(frames.len(), |frame| {
        row(plan, &frames[frame], species, cell)
    })
}

/// Evaluate `plan` on the frames of a CON file, or of any other trajectory
/// that [`crate::read_frames`] reads, such as the extended XYZ files of ASE.
///
/// Every frame brings its own species, cell and periodic axes. A frame without
/// a periodic axis, or with a cell of zeros, is an isolated cluster. An element
/// symbol outside the periodic table counts as the atomic number 0. Fixed atoms
/// count like all others. The columns of a plan that depends on the order of
/// the atoms follow the atom IDs.
///
/// # Errors
///
/// As [`featurize_trajectory`], and for a cell that does not exist.
#[cfg(feature = "readcon")]
pub fn featurize_con_frames(plan: &dyn Descriptor, frames: &[ConFrame]) -> Result<Array2<f64>> {
    matrix(frames.len(), |frame| {
        let frame = &frames[frame];
        let stored = crate::readcon::frame_positions(frame)?;
        if frame.atom_data.len() != stored.nrows() {
            return Err(LandfoldError::Shape("readcon atom symbols and IDs"));
        }
        let mut positions = Vec::with_capacity(stored.nrows());
        let mut species = Vec::with_capacity(stored.nrows());
        for atom in atom_order(frame) {
            let symbol = frame.atom_data[atom].symbol.trim();
            positions.push([0, 1, 2].map(|axis| stored[[atom, axis]]));
            species.push(
                u32::try_from(symbol_to_atomic_number(symbol))
                    .map_err(|_| LandfoldError::Shape("atomic number"))?,
            );
        }
        row(plan, &positions, Some(&species), frame_cell(&frame.header)?)
    })
}

/// A CON file groups the atoms by element. The order before that is the one of
/// the atom IDs, or the order in the file when an ID repeats.
#[cfg(feature = "readcon")]
fn atom_order(frame: &ConFrame) -> Vec<usize> {
    let ids = &frame.atom_ids;
    let stored: Vec<usize> = (0..ids.len()).collect();
    let mut order = stored.clone();
    order.sort_by_key(|&atom| ids[atom]);
    let repeats = order.windows(2).any(|pair| ids[pair[0]] == ids[pair[1]]);
    if repeats { stored } else { order }
}

/// The stored lattice vectors, or else the vectors from lengths and angles.
#[cfg(feature = "readcon")]
fn frame_cell(header: &FrameHeader) -> Result<CellSpec> {
    let periodic = header.pbc_effective();
    let empty = match header.lattice_vectors() {
        Some(vectors) => vectors == [[0.0; 3]; 3],
        None => header.boxl == [0.0; 3],
    };
    if empty || periodic == [false; 3] {
        return Ok(CellSpec::Free);
    }
    let vectors = header.cell_matrix();
    if vectors.iter().flatten().any(|value| !value.is_finite()) {
        return Err(LandfoldError::Msg(format!(
            "no cell has the lengths {:?} and the angles {:?}",
            header.boxl, header.angles
        )));
    }
    Ok(CellSpec::Triclinic { vectors, periodic })
}

fn row(
    plan: &dyn Descriptor,
    positions: &[[f64; 3]],
    species: Option<&[u32]>,
    cell: CellSpec,
) -> Result<Vec<f64>> {
    if positions.iter().flatten().any(|value| !value.is_finite()) {
        return Err(LandfoldError::Msg("positions must be finite".into()));
    }
    SystemView::new(positions, species, cell, None)
        .and_then(|system| plan.compute(&system))
        .map_err(refused)
}

/// Stack the rows of all frames. The first frame that fails names the error.
fn matrix(n_frames: usize, row: impl Fn(usize) -> Result<Vec<f64>> + Sync) -> Result<Array2<f64>> {
    let row = |frame: usize| {
        row(frame).map_err(|error| LandfoldError::Msg(format!("frame {frame}: {error}")))
    };
    #[cfg(feature = "parallel")]
    let rows: Vec<_> = (0..n_frames).into_par_iter().map(row).collect();
    #[cfg(not(feature = "parallel"))]
    let rows: Vec<_> = (0..n_frames).map(row).collect();
    let rows = rows.into_iter().collect::<Result<Vec<_>>>()?;
    let Some(first) = rows.first() else {
        return Err(LandfoldError::Msg(
            "a descriptor matrix needs at least one frame".into(),
        ));
    };
    let width = first.len();
    if let Some((frame, row)) = rows.iter().enumerate().find(|(_, row)| row.len() != width) {
        return Err(LandfoldError::Msg(format!(
            "frame {frame} has {} descriptor values and frame 0 has {width}",
            row.len()
        )));
    }
    Array2::from_shape_vec((n_frames, width), rows.concat())
        .map_err(|_| LandfoldError::Shape("descriptor matrix"))
}

/// Compute a `[n_frames, d_desc]` SOAP descriptor matrix across a trajectory.
pub fn featurize_soap_trajectory(
    frames: &[Vec<[f64; 3]>],
    species: Option<&[u32]>,
    cell: CellSpec,
    cfg: SoapConfig,
) -> Result<Array2<f64>> {
    let plan = SoapDescriptor::new(cfg).map_err(refused)?;
    featurize_trajectory(&plan, frames, species, cell)
}

/// Compute a `[n_frames, d_desc]` ACE (\(\nu = 3\)) descriptor matrix across a trajectory.
pub fn featurize_ace_trajectory(
    frames: &[Vec<[f64; 3]>],
    species: Option<&[u32]>,
    cell: CellSpec,
    cfg: AceConfig,
) -> Result<Array2<f64>> {
    let plan = AceDescriptor::new(cfg).map_err(refused)?;
    featurize_trajectory(&plan, frames, species, cell)
}

/// Featurize frames with `rgdesc` SOAP and directly fit a `landfold::Decaf` embedding.
pub fn decaf_from_soap_frames(
    frames: &[Vec<[f64; 3]>],
    species: Option<&[u32]>,
    cell: CellSpec,
    cfg: SoapConfig,
    opts: &DecafOptions,
) -> Result<Decaf> {
    let mat = featurize_soap_trajectory(frames, species, cell, cfg)?;
    decaf_from_descriptors(mat.view(), opts)
}

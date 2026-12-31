// Dense numerical kernels use shared integer indices across several arrays.
#![allow(clippy::needless_range_loop)]
// Negated floating-point comparisons deliberately reject unordered NaN values.
#![allow(clippy::neg_cmp_op_on_partial_ord)]
// Validation clauses retain the same grouping as their documented constraints.
#![allow(clippy::nonminimal_bool)]
// Mathematical entry points keep their parameters explicit and named.
#![allow(clippy::too_many_arguments)]
// Production elementary math routes through rgsafemath_core certified functions.
#![deny(clippy::disallowed_methods)]

//! landfold: Landscape And Nonlinear Distance Folding Onto Low Dimensions.
//!
//! Implements the transfer-function MDS of Ceriotti, Tribello and Parrinello
//! (PNAS 2011, DOI 10.1073/pnas.1108486108). Pairwise distances are mapped
//! through a generalised sigmoid, then a low-dimensional layout is fitted by
//! conjugate-gradient on the mismatch of transformed distances.
//!
//! Hot path: Rayon pairwise distances, GEMM Euclidean Gram matrix, analytic
//! χ gradient, Polak-Ribiere CG. Embeddings export as DLPack via `dlpk`.
//! Optional `--features python` binds CPython on pyo3/numpy 0.29 so the
//! graph shares one major with dlpk 0.4.1; dlpk's `pyo3` feature stays off.

pub mod anneal;
pub mod array;
pub mod artifact;
pub mod axis;
pub mod bands;
pub mod cg;
pub mod chi_obj;
pub mod decaf;
pub mod error;
#[cfg(feature = "rgdesc")]
pub mod featurize;
pub mod fieldgp;
pub mod floor;
pub mod gapsplit;
#[cfg(feature = "hdf5")]
pub mod hdf5;
#[cfg(feature = "highs")]
pub mod highs_slp;
pub mod hist;
pub mod io;
pub mod iter;
pub mod landmark;
pub mod landscape;
pub mod mds;
pub mod metric;
pub mod nearfar;
pub mod pacmap;
pub mod pairwise;
pub mod phate;
pub mod project;
mod project_grouped;
pub mod prototype;
pub mod provenance;
#[cfg(feature = "readcon")]
pub mod readcon;
pub mod replica;
pub mod scale;
pub mod search;
pub mod sketchmap;
pub mod stress;
pub mod trajectory;
pub mod transfer;

pub use anneal::AnnealOpts;
pub use array::to_dlpack;
pub use artifact::{
    EMBEDDING_SCHEMA, FES_CSV_KT_HEADER, FES_CSV_PROVENANCE_HEADER, FES_CSV_SCHEMA_HEADER,
    FES_SCHEMA, PROJECTION_SCHEMA,
};
pub use axis::{AxisModel, axis_embed, axis_fit, axis_project, double_well};
pub use bands::{BandOpts, BandReport, bands_embed};
pub use chi_obj::{ChiObjective, UNBOUNDED as CHI_UNBOUNDED};
pub use decaf::{
    BandwidthChoice, Decaf, DecafOptions, DecafPrediction, DimensionChoice, decaf_from_descriptors,
    decaf_from_dissimilarity,
};
pub use error::{LandfoldError, Result};
pub use fieldgp::{FieldGp, FieldPredict, basin_coordinate, fit_imq_map, imq, predict_imq};
pub use floor::occupancy_map_floor;
pub use gapsplit::{GapReport, gap_pair_weights, gap_split_embed, suggest_tau};
#[cfg(feature = "hdf5")]
pub use hdf5::read_hdf5_batch;
#[cfg(feature = "highs")]
pub use highs_slp::HighsOpts;
pub use hist::{
    FesCsvMetadata, FreeEnergy, Histogram1d, Histogram2d, coordination_histogram,
    coordination_numbers, fes_from_points, joint_pairwise_hist, parse_fes_csv_header,
};
pub use io::{PointSet, read_points, read_points_path, write_plumed, write_points};
pub use iter::{Embedding, IterOpts, Solver, embed, embed_points, embed_sigma_schedule};
pub use landmark::{
    LandmarkMode, Landmarks, farthest_point, farthest_point_ifirst, select_landmarks,
    voronoi_weights,
};
pub use landscape::{
    LandscapeOpts, LandscapeReport, landscape_attractors, landscape_committor, landscape_embed,
    landscape_qe,
};
pub use mds::{
    ClassicalMdsModel, MdsDimension, MdsMode, MdsReport, broken_stick_dimension, classical_mds,
    mds_from_points, randomized_mds,
};
pub use metric::{Dot, Euclid, Fisher, L1, Metric, Periodic, Sphere, Stretch, Wasserstein1};
pub use nearfar::{NearFarOpts, nearfar_embed};
pub use pacmap::{PacmapOpts, knn_project, pacmap_embed, rank_uniform};
pub use pairwise::{apply_transfer, pairwise, pairwise_euclid};
pub use phate::{PhateModel, PhateOpts, phate_embed, phate_project, slow_mode};
pub use project::{
    ProjOpts, ProjReport, division_cutoff_ge, project_many, project_many_report,
    project_many_report_grouped, project_one, project_report,
};
pub use prototype::{
    PrototypeCollapse, SUBSET_MEDOID_TIE_TOL, collapse_prototypes, gaussian_prototype_partition,
    subset_medoid,
};
pub use provenance::{
    EINDIR_OBJECTIVE_LAYOUTS, EON_COMPATIBILITY_SCHEMA, EngineCompatibility, PROVENANCE_SCHEMA,
    Provenance,
};
#[cfg(feature = "readcon")]
pub use readcon::{
    eon_provenance, frame_positions, frames_batch, frames_positions, read_con_batch,
    read_con_frames, read_con_positions, read_frames,
};
#[cfg(feature = "readcon-chemfiles")]
pub use readcon::{read_trajectory_batch, read_trajectory_frames, read_trajectory_positions};
pub use replica::ReplicaOpts;
pub use scale::{ScaleReport, StretchReport, suggest_alpha, suggest_scale};
pub use search::StochOpts;
pub use sketchmap::{SketchMap2d, SketchMapExponents, SketchMapMinimizer};
pub use stress::{Stress, StressEval, query_chi};
pub use trajectory::FrameBatch;
pub use transfer::{FUN_SPEC_HELP, Transfer, TransferMode};

#[cfg(feature = "python")]
mod python;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
/// Commit of the `eindir-core` that this build links, or `unknown` when its
/// source names none, as a path dependency, and no override is provided.
pub const EINDIR_REVISION: &str = env!("LANDFOLD_EINDIR_REVISION");

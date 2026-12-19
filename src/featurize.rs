//! Optional `rgdesc-core` atomistic featurization front-end for `landfold`.
//!
//! Converts trajectories of 3D atomic frames directly into SOAP or ACE descriptor
//! matrices ready for `landfold::decaf_from_descriptors` and `sketchmap` embedding.

use crate::decaf::{Decaf, DecafOptions, decaf_from_descriptors};
use crate::error::{LandfoldError, Result};
use ndarray::Array2;
use rgdesc_core::{
    AceConfig, AceDescriptor, CellSpec, Descriptor, SoapConfig, SoapDescriptor, SystemView,
};

/// Compute a `[n_frames, d_desc]` SOAP descriptor matrix across a trajectory.
pub fn featurize_soap_trajectory(
    frames: &[Vec<[f64; 3]>],
    species: Option<&[u32]>,
    cell: CellSpec,
    cfg: SoapConfig,
) -> Result<Array2<f64>> {
    if frames.is_empty() {
        return Err(LandfoldError::Msg(
            "featurize_soap_trajectory requires at least one frame".into(),
        ));
    }
    let plan = SoapDescriptor::new(cfg)
        .map_err(|e| LandfoldError::Msg(format!("rgdesc SOAP config: {e}")))?;
    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(frames.len());
    for frame in frames {
        let sys = SystemView::new(frame, species, cell, None)
            .map_err(|e| LandfoldError::Msg(format!("rgdesc system: {e}")))?;
        let v = plan
            .compute(&sys)
            .map_err(|e| LandfoldError::Msg(format!("rgdesc eval: {e}")))?;
        rows.push(v);
    }
    let d = rows[0].len();
    let mut out = Array2::<f64>::zeros((rows.len(), d));
    for (r, row) in rows.iter().enumerate() {
        if row.len() != d {
            return Err(LandfoldError::Msg(
                "inconsistent descriptor dimension across frames".into(),
            ));
        }
        for c in 0..d {
            out[[r, c]] = row[c];
        }
    }
    Ok(out)
}

/// Compute a `[n_frames, d_desc]` ACE (\(\nu = 3\)) descriptor matrix across a trajectory.
pub fn featurize_ace_trajectory(
    frames: &[Vec<[f64; 3]>],
    species: Option<&[u32]>,
    cell: CellSpec,
    cfg: AceConfig,
) -> Result<Array2<f64>> {
    if frames.is_empty() {
        return Err(LandfoldError::Msg(
            "featurize_ace_trajectory requires at least one frame".into(),
        ));
    }
    let plan = AceDescriptor::new(cfg)
        .map_err(|e| LandfoldError::Msg(format!("rgdesc ACE config: {e}")))?;
    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(frames.len());
    for frame in frames {
        let sys = SystemView::new(frame, species, cell, None)
            .map_err(|e| LandfoldError::Msg(format!("rgdesc system: {e}")))?;
        let v = plan
            .compute(&sys)
            .map_err(|e| LandfoldError::Msg(format!("rgdesc eval: {e}")))?;
        rows.push(v);
    }
    let d = rows[0].len();
    let mut out = Array2::<f64>::zeros((rows.len(), d));
    for (r, row) in rows.iter().enumerate() {
        for c in 0..d {
            out[[r, c]] = row[c];
        }
    }
    Ok(out)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn landfold_featurize_soap_trajectory_smoke() {
        let frames: Vec<Vec<[f64; 3]>> = (0..6)
            .map(|k| {
                let s = 0.08 * (k as f64);
                vec![[0.0, 0.0, 0.0], [1.1 + s, 0.0, 0.0], [2.2, 0.3 + s, 0.0]]
            })
            .collect();
        let z = [1u32, 6, 7];
        let mat =
            featurize_soap_trajectory(&frames, Some(&z), CellSpec::Free, SoapConfig::default())
                .unwrap();
        assert_eq!(mat.nrows(), 6);
        assert!(mat.ncols() > 0);
        assert!(mat.iter().all(|v| v.is_finite()));
    }
}

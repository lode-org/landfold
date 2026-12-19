//! Weighted Gaussian partition of centered descriptor rows.
//!
//! Near-duplicate rows collapse to prototypes ([`collapse_prototypes`]). A Gaussian mean shift then
//! runs at a caller-supplied fraction of the cloud radius, and each input
//! row receives the label of its prototype.

use ndarray::{Array2, ArrayView1, ArrayView2};
use rgsafemath_core::{Sum2, blue_norm2};

use crate::error::{LandfoldError, Result};

/// Distances within this absolute tolerance of the minimum are tied.
pub const SUBSET_MEDOID_TIE_TOL: f64 = 1.0e-12;

const MEAN_SHIFT_ITERS: usize = 120;
const MEAN_SHIFT_TOLERANCE: f64 = 1.0e-6;
const MEAN_SHIFT_MERGE_FACTOR: f64 = 0.5;
const MEAN_SHIFT_KERNEL_CUTOFF: f64 = 32.0;

/// Rows collapsed to prototypes by [`collapse_prototypes`].
#[derive(Clone, Debug, PartialEq)]
pub struct PrototypeCollapse {
    /// One row per prototype: the first row of its group in sweep order.
    pub prototypes: Vec<Vec<f64>>,
    /// Summed weight of the rows of each prototype.
    pub weights: Vec<f64>,
    /// Number of input rows of each prototype.
    pub counts: Vec<usize>,
    /// Prototype of each input row.
    pub row_to_prototype: Vec<usize>,
}

/// Collapse rows that lie within an absolute distance of a prototype.
///
/// Rows are swept in lexicographic order of all columns, so a permutation
/// of the input keeps the same groups. A row joins the first prototype
/// within `tolerance` of it, else it starts a new prototype. The rows are
/// used as given: nothing is centered and `tolerance` is a distance, not a
/// fraction. `weights` defaults to one per row. This is the collapse
/// [`gaussian_prototype_partition`] runs before its mean shift.
pub fn collapse_prototypes(
    points: ArrayView2<f64>,
    weights: Option<&[f64]>,
    tolerance: f64,
) -> Result<PrototypeCollapse> {
    let n = points.nrows();
    if n == 0 {
        return Err(LandfoldError::Empty);
    }
    if points.ncols() == 0 {
        return Err(LandfoldError::Shape(
            "prototype rows must have at least one feature",
        ));
    }
    if points.iter().any(|value| !value.is_finite()) {
        return Err(LandfoldError::Msg("prototype rows must be finite".into()));
    }
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(LandfoldError::Msg(
            "prototype tolerance must be finite and nonnegative".into(),
        ));
    }
    let weights = row_weights(weights, n)?;
    Ok(collapse_rows(points, &weights, tolerance))
}

/// Partition centered descriptor rows.
///
/// Columns are centered first. The cloud scale is the largest distance from
/// that centroid. Rows within `dedup_fraction` of that scale collapse to one
/// prototype and their weights add. Gaussian mean shift then uses bandwidth
/// `bandwidth_fraction` of the same scale, kernel `exp(-1/2 d²/h²)`, and
/// merges modes that finish within half a bandwidth. Each input row gets one
/// label. `weights` defaults to one per row. A zero scale, or a zero
/// bandwidth fraction, returns the prototype labels without shifting.
///
/// ```
/// use landfold::gaussian_prototype_partition;
/// use ndarray::array;
///
/// for unit in [1e-200, 1.0, 1e200] {
///     let points = array![[0., 0.], [0., 0.25], [0., 3.], [0., 3.25]] * unit;
///     let labels = gaussian_prototype_partition(points.view(), None, 0.0, 0.25).unwrap();
///     assert_eq!(labels, [0, 0, 1, 1]);
/// }
/// ```
pub fn gaussian_prototype_partition(
    points: ArrayView2<f64>,
    weights: Option<&[f64]>,
    dedup_fraction: f64,
    bandwidth_fraction: f64,
) -> Result<Vec<usize>> {
    let n = points.nrows();
    let width = points.ncols();
    if n == 0 {
        return Err(LandfoldError::Empty);
    }
    if width == 0 {
        return Err(LandfoldError::Shape(
            "prototype rows must have at least one feature",
        ));
    }
    if points.iter().any(|value| !value.is_finite()) {
        return Err(LandfoldError::Msg("prototype rows must be finite".into()));
    }
    if !dedup_fraction.is_finite() || dedup_fraction < 0.0 {
        return Err(LandfoldError::Msg(
            "prototype dedup fraction must be finite and nonnegative".into(),
        ));
    }
    if !bandwidth_fraction.is_finite() || bandwidth_fraction < 0.0 {
        return Err(LandfoldError::Msg(
            "prototype bandwidth fraction must be finite and nonnegative".into(),
        ));
    }
    let mut weights = row_weights(weights, n)?;
    if dedup_fraction == 0.0 && bandwidth_fraction == 0.0 {
        return Ok(collapse_rows(points, &weights, 0.0).row_to_prototype);
    }
    let Some(centered) = unit_radius_cloud(points) else {
        return Ok(vec![0; n]);
    };
    // Only relative weights enter the shift. A group of large, finite
    // observations can have a total weight outside the floating-point range.
    let peak = weights.iter().copied().fold(0.0, f64::max);
    if peak > 0.0 {
        for weight in &mut weights {
            *weight /= peak;
        }
    }
    let PrototypeCollapse {
        prototypes,
        weights: prototype_weights,
        row_to_prototype,
        ..
    } = collapse_rows(centered.view(), &weights, dedup_fraction);
    if bandwidth_fraction == 0.0 {
        return Ok(row_to_prototype);
    }
    let prototype_labels =
        weighted_gaussian_shift(&prototypes, &prototype_weights, bandwidth_fraction)?;
    Ok(row_to_prototype
        .into_iter()
        .map(|prototype| prototype_labels[prototype])
        .collect())
}

/// Medoid of a caller-supplied subset.
///
/// The medoid is the subset row closest to the subset centroid. Distances
/// within [`SUBSET_MEDOID_TIE_TOL`] of that minimum are tied. The higher
/// score wins a tie, and a remaining tie keeps the smaller row index. With
/// no scores, the smaller index wins every tie. A zero-width matrix uses
/// scores only. `scores`, when supplied, has one value per row of `points`.
pub fn subset_medoid(
    points: ArrayView2<f64>,
    indices: &[usize],
    scores: Option<&[f64]>,
) -> Result<usize> {
    if indices.is_empty() {
        return Err(LandfoldError::Empty);
    }
    if points.iter().any(|value| !value.is_finite()) {
        return Err(LandfoldError::Msg("medoid points must be finite".into()));
    }
    if let Some(scores) = scores {
        if scores.len() != points.nrows() {
            return Err(LandfoldError::Shape(
                "medoid scores must have one value per row",
            ));
        }
        if scores.iter().any(|score| !score.is_finite()) {
            return Err(LandfoldError::Msg("medoid scores must be finite".into()));
        }
    }
    let mut seen = vec![false; points.nrows()];
    for &index in indices {
        if index >= points.nrows() {
            return Err(LandfoldError::Msg(format!(
                "medoid index {index} is outside {} rows",
                points.nrows()
            )));
        }
        if seen[index] {
            return Err(LandfoldError::Msg(format!(
                "medoid index {index} is repeated"
            )));
        }
        seen[index] = true;
    }

    let mut ordered = indices.to_vec();
    ordered.sort_unstable();
    let mut best = ordered[0];
    let Some(center) = ScaledCenter::of(points, ordered.iter().copied()) else {
        for &member in &ordered[1..] {
            if score_is_higher(scores, member, best) {
                best = member;
            }
        }
        return Ok(best);
    };

    // The public tie tolerance is absolute in the input units.
    let tie = SUBSET_MEDOID_TIE_TOL / center.extent;
    let mut distances = Vec::with_capacity(ordered.len());
    let mut min_distance = f64::INFINITY;
    for &member in &ordered {
        let distance = crate::metric::norm_of(
            points
                .row(member)
                .iter()
                .enumerate()
                .map(|(axis, &x)| center.displacement(axis, x)),
        );
        if distance < min_distance {
            min_distance = distance;
        }
        distances.push(distance);
    }
    let mut selected = false;
    for (offset, &member) in ordered.iter().enumerate() {
        if distances[offset] - min_distance > tie {
            continue;
        }
        if !selected || score_is_higher(scores, member, best) {
            best = member;
            selected = true;
        }
    }
    Ok(best)
}

fn score_is_higher(scores: Option<&[f64]>, member: usize, best: usize) -> bool {
    scores.is_some_and(|scores| scores[member] > scores[best])
}

fn row_weights(weights: Option<&[f64]>, rows: usize) -> Result<Vec<f64>> {
    match weights {
        Some(values) if values.len() == rows => {
            if values
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
            {
                return Err(LandfoldError::Msg(
                    "prototype weights must be finite and nonnegative".into(),
                ));
            }
            Ok(values.to_vec())
        }
        Some(_) => Err(LandfoldError::Shape(
            "prototype weights must have one value per row",
        )),
        None => Ok(vec![1.0; rows]),
    }
}

/// Work relative to each coordinate's midrange. This removes constant
/// offsets and keeps displacements between opposite extrema representable.
/// A single scale preserves the relative lengths along different axes.
struct ScaledCenter {
    origin: Vec<f64>,
    extent: f64,
    mean: Vec<f64>,
}

impl ScaledCenter {
    fn of(
        points: ArrayView2<f64>,
        members: impl ExactSizeIterator<Item = usize> + Clone,
    ) -> Option<Self> {
        let mut origin = Vec::with_capacity(points.ncols());
        let mut extent = 0.0_f64;
        for column in points.columns() {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for i in members.clone() {
                lo = lo.min(column[i]);
                hi = hi.max(column[i]);
            }
            let mid = lo.midpoint(hi);
            extent = extent.max(hi - mid).max(mid - lo);
            origin.push(mid);
        }
        if extent == 0.0 {
            return None;
        }
        let mut mean = Vec::with_capacity(points.ncols());
        for (column, &mid) in points.columns().into_iter().zip(&origin) {
            let mut total = Sum2::new();
            for i in members.clone() {
                total.add((column[i] - mid) / extent);
            }
            mean.push(total.value() / members.len() as f64);
        }
        Some(Self {
            origin,
            extent,
            mean,
        })
    }

    fn displacement(&self, axis: usize, value: f64) -> f64 {
        (value - self.origin[axis]) / self.extent - self.mean[axis]
    }
}

fn unit_radius_cloud(points: ArrayView2<f64>) -> Option<Array2<f64>> {
    let center = ScaledCenter::of(points, 0..points.nrows())?;
    let mut centered = Array2::from_shape_fn(points.dim(), |(i, j)| {
        center.displacement(j, points[(i, j)])
    });
    let radius = centered
        .rows()
        .into_iter()
        .map(|row| blue_norm2(row.as_slice().expect("owned row-major cloud")))
        .fold(0.0_f64, f64::max);
    centered.mapv_inplace(|x| x / radius);
    Some(centered)
}

fn euclidean(point: ArrayView1<f64>, centroid: &[f64]) -> f64 {
    crate::metric::stable_euclid(point.iter(), centroid.iter())
}

fn row_lexicographic(points: &ArrayView2<f64>, left: usize, right: usize) -> std::cmp::Ordering {
    for axis in 0..points.ncols() {
        let order = points[(left, axis)].total_cmp(&points[(right, axis)]);
        if order != std::cmp::Ordering::Equal {
            return order;
        }
    }
    std::cmp::Ordering::Equal
}

fn collapse_rows(points: ArrayView2<f64>, weights: &[f64], tolerance: f64) -> PrototypeCollapse {
    let n = points.nrows();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&left, &right| row_lexicographic(&points, left, right));
    let mut prototypes: Vec<Vec<f64>> = Vec::new();
    let mut prototype_weights = Vec::new();
    let mut counts = Vec::new();
    let mut row_to_prototype = vec![0usize; n];
    let mut window_start = 0usize;
    for row in order {
        let leading = points[(row, 0)];
        while window_start < prototypes.len() && leading - prototypes[window_start][0] > tolerance {
            window_start += 1;
        }
        let mut matched = None;
        for prototype in window_start..prototypes.len() {
            if euclidean(points.row(row), &prototypes[prototype]) <= tolerance {
                matched = Some(prototype);
                break;
            }
        }
        if let Some(prototype) = matched {
            prototype_weights[prototype] += weights[row];
            counts[prototype] += 1;
            row_to_prototype[row] = prototype;
        } else {
            let prototype = prototypes.len();
            prototypes.push(points.row(row).to_vec());
            prototype_weights.push(weights[row]);
            counts.push(1);
            row_to_prototype[row] = prototype;
        }
    }
    PrototypeCollapse {
        prototypes,
        weights: prototype_weights,
        counts,
        row_to_prototype,
    }
}

fn weighted_gaussian_shift(
    prototypes: &[Vec<f64>],
    weights: &[f64],
    bandwidth: f64,
) -> Result<Vec<usize>> {
    let count = prototypes.len();
    let width = prototypes.first().map_or(0, Vec::len);
    let support = (2.0 * MEAN_SHIFT_KERNEL_CUTOFF).sqrt();
    let distance = |a: &[f64], b: &[f64]| crate::metric::stable_euclid(a.iter(), b.iter());
    let mut seeds: Vec<usize> = (0..count).collect();
    seeds.sort_by(|&left, &right| {
        weights[right]
            .total_cmp(&weights[left])
            .then(left.cmp(&right))
    });

    let mut centers: Vec<Vec<f64>> = Vec::new();
    let mut labels = vec![0usize; count];
    for &seed in &seeds {
        let mut position = prototypes[seed].clone();
        let mut next = vec![0.0; width];
        let mut numerator = vec![Sum2::new(); width];
        for _ in 0..MEAN_SHIFT_ITERS {
            numerator.fill(Sum2::new());
            let mut denominator = Sum2::new();
            for (index, prototype) in prototypes.iter().enumerate() {
                let ratio = distance(&position, prototype) / bandwidth;
                if ratio <= support {
                    let weight = weights[index] * (-0.5 * ratio * ratio).exp();
                    denominator.add(weight);
                    for (sum, &x) in numerator.iter_mut().zip(prototype) {
                        sum.add_prod(weight, x);
                    }
                }
            }
            let total = denominator.value();
            if total <= 0.0 {
                break;
            }
            for (x, sum) in next.iter_mut().zip(&numerator) {
                *x = sum.value() / total;
            }
            let shift = distance(&position, &next);
            if !shift.is_finite() {
                return Err(LandfoldError::Msg(
                    "prototype mean shift left the finite range".into(),
                ));
            }
            std::mem::swap(&mut position, &mut next);
            if shift / bandwidth <= MEAN_SHIFT_TOLERANCE {
                break;
            }
        }
        let mut matched = None;
        for (label, center) in centers.iter().enumerate() {
            if distance(&position, center) / bandwidth <= MEAN_SHIFT_MERGE_FACTOR {
                matched = Some(label);
                break;
            }
        }
        if let Some(label) = matched {
            labels[seed] = label;
        } else {
            labels[seed] = centers.len();
            centers.push(position);
        }
    }
    Ok(labels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use std::collections::{BTreeMap, BTreeSet};

    fn partition_sets(points: &Array2<f64>, labels: &[usize]) -> BTreeSet<BTreeSet<Vec<u64>>> {
        let mut grouped: BTreeMap<usize, BTreeSet<Vec<u64>>> = BTreeMap::new();
        for (row, label) in labels.iter().copied().enumerate() {
            let bits = (0..points.ncols())
                .map(|axis| points[(row, axis)].to_bits())
                .collect();
            grouped.entry(label).or_default().insert(bits);
        }
        grouped.into_values().collect()
    }

    #[test]
    fn prototype_labels_do_not_depend_on_the_descriptor_unit() {
        for unit in [1.0, 1e-200, 1e200] {
            let rows = array![[0.0, 0.0], [0.0, 0.25], [0.0, 3.0], [0.0, 3.25]] * unit;
            let result = gaussian_prototype_partition(rows.view(), None, 0.0, 0.25).unwrap();
            assert_eq!(result, [0, 0, 1, 1], "length unit {unit:e}");
            let distinct = collapse_prototypes(rows.view(), None, 0.1 * unit).unwrap();
            assert_eq!(distinct.counts, [1, 1, 1, 1]);
        }
        // Binary units put both gaps exactly on the inclusive cutoff.
        for unit in [1.0, 2.0_f64.powi(-664), 2.0_f64.powi(664)] {
            let rows = array![[0.0, 0.0], [0.0, 0.25], [0.0, 3.0], [0.0, 3.25]] * unit;
            let pairs = collapse_prototypes(rows.view(), None, 0.25 * unit).unwrap();
            assert_eq!(pairs.counts, [2, 2]);
        }
    }

    #[test]
    fn prototype_radius_ignores_constant_columns_at_the_float_limit() {
        let rows = array![[f64::MAX, 0.0], [f64::MAX, 0.0], [f64::MAX, 1.0e-200]];
        let labels = gaussian_prototype_partition(rows.view(), None, 0.0, 0.05).unwrap();
        assert_eq!(labels, [0, 0, 1]);
        let opposite = array![[-f64::MAX], [0.0], [f64::MAX]];
        let labels = gaussian_prototype_partition(opposite.view(), None, 0.0, 0.1).unwrap();
        assert_eq!(labels, [0, 1, 2]);
    }

    #[test]
    fn duplicates_share_a_label_and_a_distant_row_does_not() {
        let points = array![[0.0, 0.0], [0.0, 0.0], [4.0, 0.0]];
        let labels = gaussian_prototype_partition(points.view(), None, 0.0, 0.05).unwrap();
        assert_eq!(labels[0], labels[1]);
        assert_ne!(labels[0], labels[2]);

        let shifted = points.map(|value| value + 3.0);
        let shifted_labels = gaussian_prototype_partition(shifted.view(), None, 0.0, 0.05).unwrap();
        assert_eq!(labels, shifted_labels);
    }

    #[test]
    fn near_duplicates_collapse_when_the_bandwidth_fraction_is_zero() {
        let points = array![[0.0], [1.0e-6], [1.0]];
        let collapsed = gaussian_prototype_partition(points.view(), None, 1.0e-4, 0.0).unwrap();
        assert_eq!(collapsed[0], collapsed[1]);
        assert_ne!(collapsed[0], collapsed[2]);

        let distinct = gaussian_prototype_partition(points.view(), None, 0.0, 0.0).unwrap();
        assert_ne!(distinct[0], distinct[1]);
        assert_ne!(distinct[0], distinct[2]);
    }

    #[test]
    fn a_heavier_neighbor_pulls_the_midpoint_into_one_class() {
        let points = array![[0.0], [1.0], [0.35]];
        let equal = gaussian_prototype_partition(points.view(), None, 0.0, 0.35).unwrap();
        assert_eq!(equal[0], equal[2]);
        assert_ne!(equal[0], equal[1]);

        let heavy_right =
            gaussian_prototype_partition(points.view(), Some(&[1.0, 80.0, 1.0]), 0.0, 0.35)
                .unwrap();
        assert!(heavy_right.iter().all(|label| *label == heavy_right[0]));
    }

    #[test]
    fn only_relative_weights_matter_for_strided_rows() {
        let data = array![[0.0, 50.0], [1.0, 30.0], [0.35, 20.0]];
        let rows = data.slice(ndarray::s![.., 0..1]);
        for peak in [1.0, 1.0e-200, f64::MAX] {
            let equal = gaussian_prototype_partition(rows, Some(&[peak; 3]), 0.0, 0.35).unwrap();
            assert_eq!(equal[0], equal[2]);
            assert_ne!(equal[0], equal[1]);

            let weights = [peak / 80.0, peak, peak / 80.0];
            let heavy = gaussian_prototype_partition(rows, Some(&weights), 0.0, 0.35).unwrap();
            assert_eq!(heavy, [0, 0, 0]);
        }
    }

    #[test]
    fn identical_rows_are_one_class() {
        let points = Array2::from_elem((4, 2), 1.5);
        let labels = gaussian_prototype_partition(points.view(), None, 1.0e-9, 0.025).unwrap();
        assert_eq!(labels, vec![0, 0, 0, 0]);
    }

    #[test]
    fn partition_rejects_bad_shapes_and_weights() {
        let points = array![[0.0], [1.0]];
        assert!(gaussian_prototype_partition(points.view(), None, -0.1, 0.1).is_err());
        assert!(gaussian_prototype_partition(points.view(), Some(&[1.0]), 0.0, 0.1).is_err());
        assert!(
            gaussian_prototype_partition(points.view(), Some(&[1.0, f64::NAN]), 0.0, 0.1).is_err()
        );
        let empty = Array2::<f64>::zeros((0, 2));
        assert!(gaussian_prototype_partition(empty.view(), None, 0.0, 0.1).is_err());
    }

    #[test]
    fn collapse_keeps_absolute_distances_and_counts_rows() {
        let points = array![[5.0, 0.0], [5.0 + 1.0e-7, 0.0], [9.0, 0.0], [5.0, 0.0]];
        let collapse = collapse_prototypes(points.view(), None, 1.0e-6).unwrap();
        assert_eq!(collapse.prototypes, vec![vec![5.0, 0.0], vec![9.0, 0.0]]);
        assert_eq!(collapse.counts, vec![3, 1]);
        assert_eq!(collapse.weights, vec![3.0, 1.0]);
        assert_eq!(collapse.row_to_prototype, vec![0, 0, 1, 0]);

        let weighted =
            collapse_prototypes(points.view(), Some(&[0.5, 1.0, 2.0, 0.25]), 1.0e-6).unwrap();
        assert_eq!(weighted.weights, vec![1.75, 2.0]);
        assert_eq!(weighted.counts, vec![3, 1]);

        let distinct = collapse_prototypes(points.view(), None, 0.0).unwrap();
        assert_eq!(distinct.counts, vec![2, 1, 1]);
        assert_eq!(distinct.row_to_prototype, vec![0, 1, 2, 0]);
    }

    #[test]
    fn collapse_matches_the_partition_without_a_shift() {
        let points = array![[0.0, 1.5], [0.0, 0.0], [0.0, 0.6], [2.0, 2.0], [2.1, 2.0]];
        let mean: Vec<f64> = (0..2)
            .map(|axis| points.column(axis).sum() / points.nrows() as f64)
            .collect();
        let centered =
            Array2::from_shape_fn(points.dim(), |(row, axis)| points[(row, axis)] - mean[axis]);
        let scale = centered
            .rows()
            .into_iter()
            .map(|row| row.iter().map(|value| value * value).sum::<f64>().sqrt())
            .fold(0.0, f64::max);
        let labels = gaussian_prototype_partition(points.view(), None, 0.4, 0.0).unwrap();
        let collapse = collapse_prototypes(centered.view(), None, 0.4 * scale).unwrap();
        assert_eq!(labels, collapse.row_to_prototype);
    }

    #[test]
    fn collapse_rejects_empty_rows_and_bad_tolerances() {
        let empty = Array2::<f64>::zeros((0, 2));
        assert!(collapse_prototypes(empty.view(), None, 0.1).is_err());
        let featureless = Array2::<f64>::zeros((2, 0));
        assert!(collapse_prototypes(featureless.view(), None, 0.1).is_err());
        let points = array![[0.0], [1.0]];
        assert!(collapse_prototypes(points.view(), None, -0.1).is_err());
        assert!(collapse_prototypes(points.view(), None, f64::NAN).is_err());
        assert!(collapse_prototypes(points.view(), Some(&[1.0]), 0.1).is_err());
        let infinite = array![[0.0], [f64::INFINITY]];
        assert!(collapse_prototypes(infinite.view(), None, 0.1).is_err());
    }

    #[test]
    fn subset_medoid_breaks_distance_ties_by_score_then_index() {
        let points = array![[0.0, 0.0], [2.0, 0.0], [1.0, 0.0]];
        assert_eq!(subset_medoid(points.view(), &[0, 1, 2], None).unwrap(), 2);
        assert_eq!(subset_medoid(points.view(), &[1, 0], None).unwrap(), 0);
        assert_eq!(
            subset_medoid(points.view(), &[0, 1], Some(&[0.0, 1.0, 0.0])).unwrap(),
            1
        );
        assert_eq!(
            subset_medoid(points.view(), &[1, 0], Some(&[0.5, 0.5, 9.0])).unwrap(),
            0
        );
        assert_eq!(
            subset_medoid(points.view(), &[2, 0, 1], Some(&[10.0, 10.0, 0.0])).unwrap(),
            2
        );

        let scores_only = Array2::<f64>::zeros((3, 0));
        assert_eq!(
            subset_medoid(scores_only.view(), &[2, 0, 1], Some(&[1.0, 3.0, 2.0])).unwrap(),
            1
        );
        assert_eq!(subset_medoid(scores_only.view(), &[2, 0], None).unwrap(), 0);
    }

    #[test]
    fn subset_medoid_ignores_a_constant_coordinate_and_unselected_extrema() {
        let points = Array2::from_shape_fn((11, 2), |(i, j)| match (i, j) {
            (10, _) => -f64::MAX,
            (_, 0) => 2.0_f64.powi(500),
            _ => i as f64,
        });
        let subset: Vec<_> = (0..10).rev().collect();
        assert_eq!(subset_medoid(points.view(), &subset, None).unwrap(), 4);
        let scores: Vec<_> = (0..11).map(|i| i as f64).collect();
        let chosen = subset_medoid(points.view(), &subset, Some(&scores)).unwrap();
        assert_eq!(chosen, 5);
    }

    #[test]
    fn subset_medoid_compares_distances_beyond_the_float_limit() {
        let m = f64::MAX;
        let points = array![[-m, -m], [m, m], [m, -m], [-m, m], [0.9 * m, 0.9 * m]];
        let chosen = subset_medoid(points.view(), &[0, 1, 2, 3, 4], None).unwrap();
        assert_eq!(chosen, 4);
    }

    #[test]
    fn subset_medoid_rejects_empty_repeated_and_out_of_range_indices() {
        let points = array![[0.0], [1.0]];
        assert!(subset_medoid(points.view(), &[], None).is_err());
        assert!(subset_medoid(points.view(), &[0, 0], None).is_err());
        assert!(subset_medoid(points.view(), &[2], None).is_err());
        assert!(subset_medoid(points.view(), &[0], Some(&[1.0])).is_err());
    }

    #[test]
    fn permuted_rows_with_a_shared_first_coordinate_keep_one_partition() {
        let rows = [[0.0, 1.5], [0.0, 0.0], [0.0, 0.6]];
        let mut paired = BTreeSet::new();
        paired.insert(vec![0.0_f64.to_bits(), 0.0_f64.to_bits()]);
        paired.insert(vec![0.0_f64.to_bits(), 0.6_f64.to_bits()]);
        let mut expected = BTreeSet::new();
        expected.insert(paired);
        expected.insert(BTreeSet::from([vec![0.0_f64.to_bits(), 1.5_f64.to_bits()]]));

        let orders = [[0usize, 1, 2], [1, 2, 0], [2, 0, 1], [1, 0, 2]];
        for order in orders {
            let points = Array2::from_shape_fn((3, 2), |(row, axis)| rows[order[row]][axis]);
            let labels = gaussian_prototype_partition(points.view(), None, 1.2, 0.0).unwrap();
            assert_eq!(partition_sets(&points, &labels), expected);
        }
    }

    #[test]
    fn subset_medoid_tie_uses_the_minimum_distance_not_a_chain() {
        let near = 0.9e-12;
        let far = 1.8e-12;
        assert!(near <= SUBSET_MEDOID_TIE_TOL);
        assert!(far > SUBSET_MEDOID_TIE_TOL);
        assert!(far - near <= SUBSET_MEDOID_TIE_TOL);
        let points = array![[0.0, 0.0], [near, 0.0], [far, 0.0], [-(near + far), 0.0],];
        let chosen =
            subset_medoid(points.view(), &[0, 1, 2, 3], Some(&[0.0, 1.0, 3.0, 2.0])).unwrap();
        assert_eq!(chosen, 1);
    }

    #[test]
    fn centroid_distance_uses_a_scaled_norm_at_extreme_magnitudes() {
        let huge = 1.0e200;
        let large_distance = euclidean(array![huge, 0.0].view(), &[0.0, 0.0]);
        assert!(large_distance.is_finite());
        assert!((large_distance / huge - 1.0).abs() < 1.0e-12);

        let tiny = 1.0e-200;
        let small_distance = euclidean(array![tiny, tiny].view(), &[0.0, 0.0]);
        assert!(small_distance.is_finite() && small_distance > 0.0);
        assert!((small_distance / tiny - 2.0_f64.sqrt()).abs() < 1.0e-12);

        let points = array![[huge, huge], [0.0, huge], [0.0, huge]];
        assert_eq!(subset_medoid(points.view(), &[0, 1, 2], None).unwrap(), 1);
    }
}

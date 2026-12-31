//! Length-scale suggestion from a high-D pairwise histogram.
//!
//! Ceriotti, Tribello and Parrinello, *J. Chem. Theory Comput.* **9**,
//! 1521 (2013), Appendix A: \(\sigma\) is the mid-scale between short
//! thermal (Gaussian-in-\(D\)) distances and long uniform-in-\(D\)
//! distances. The knee of the empirical CDF is that mid-scale.

use ndarray::{ArrayView1, ArrayView2};

use crate::error::{LandfoldError, Result};
use crate::metric::stable_euclid;
use crate::transfer::Transfer;
use rgsafemath_core::{
    Sum2, blue_norm2, exp_certified, hypot_certified, ln_certified, ln1p_certified, sum2,
};

/// Quantiles and the CDF-knee suggestion for `--fun-hd` / `--fun-ld`.
#[derive(Clone, Copy, Debug)]
pub struct ScaleReport {
    pub n_pairs: usize,
    pub q25: f64,
    pub q50: f64,
    pub q75: f64,
    pub knee: f64,
}

/// Finite off-diagonal pairwise distances.
pub fn suggest_scale(distances: &[f64]) -> Result<ScaleReport> {
    let mut xs: Vec<f64> = distances
        .iter()
        .copied()
        .filter(|x| x.is_finite() && *x > 0.0)
        .collect();
    if xs.len() < 3 {
        return Err(LandfoldError::Msg(
            "scale suggestion needs at least three positive pairwise distances".into(),
        ));
    }
    xs.sort_by(f64::total_cmp);
    let n = xs.len();
    let q25 = xs[(n * 25) / 100];
    let q50 = xs[n / 2];
    let q75 = xs[(n * 75) / 100];
    let knee = cdf_knee(&xs);
    Ok(ScaleReport {
        n_pairs: n,
        q25,
        q50,
        q75,
        knee,
    })
}

/// Maximum deviation of the empirical CDF from the chord of its endpoints.
fn cdf_knee(sorted: &[f64]) -> f64 {
    let first = sorted[0];
    let last = sorted[sorted.len() - 1];
    let span = last - first;
    if !(span > 0.0) {
        return first;
    }
    let n = sorted.len() as f64;
    let mut best_i = 0;
    let mut best_dev = -1.0;
    for (i, &x) in sorted.iter().enumerate() {
        let cdf = (i as f64 + 1.0) / n;
        let chord = (x - first) / span;
        let dev = (cdf - chord).abs();
        if dev > best_dev {
            best_dev = dev;
            best_i = i;
        }
    }
    sorted[best_i]
}

/// Posterior for the stretch weight.
///
/// Pair labels (same named class / different) are a Bernoulli with
/// success probability \(F(D(\alpha))\), the Ceriotti transfer already
/// used in χ. A flat prior on \(\alpha\ge 0\) gives a one-dimensional
/// posterior. `alpha` is the MAP; `alpha_lo` / `alpha_hi` are the 16th
/// and 84th percentiles. The plug-in median of \((\sigma^2-D_0^2)/p^2\)
/// is `alpha_plugin` and is biased high: it drops every between-class
/// pair that already sits past \(\sigma\).
#[derive(Clone, Copy, Debug)]
pub struct StretchReport {
    pub alpha: f64,
    pub alpha_lo: f64,
    pub alpha_hi: f64,
    pub alpha_plugin: f64,
    pub n_between: usize,
    pub n_within: usize,
    pub n_used: usize,
    pub median_within: f64,
    pub median_between: f64,
    pub sigma: f64,
}

pub fn suggest_alpha(
    points: ArrayView2<f64>,
    ref_a: ArrayView1<f64>,
    ref_b: ArrayView1<f64>,
    tfun: &Transfer,
) -> Result<StretchReport> {
    let sigma = tfun.xsigmoid_params().map(|(s, _, _)| s).unwrap_or(1.0);
    suggest_alpha_sigma(points, ref_a, ref_b, sigma, Some(tfun))
}

fn suggest_alpha_sigma(
    points: ArrayView2<f64>,
    ref_a: ArrayView1<f64>,
    ref_b: ArrayView1<f64>,
    sigma: f64,
    tfun: Option<&Transfer>,
) -> Result<StretchReport> {
    let n = points.nrows();
    let d = points.ncols();
    if n < 2 || d == 0 {
        return Err(LandfoldError::Empty);
    }
    if ref_a.len() != d || ref_b.len() != d {
        return Err(LandfoldError::MetricSize {
            left: d,
            right: ref_a.len(),
        });
    }
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err(LandfoldError::Msg(
            "stretch suggestion needs a finite sigma > 0".into(),
        ));
    }
    if points
        .iter()
        .chain(ref_a.iter())
        .chain(ref_b.iter())
        .any(|v| !v.is_finite())
    {
        return Err(LandfoldError::Msg(
            "stretch suggestion needs finite coordinates".into(),
        ));
    }
    let mut axis: Vec<f64> = (0..d).map(|k| ref_a[k] - ref_b[k]).collect();
    let norm = blue_norm2(&axis);
    if !(norm > 0.0 && norm.is_finite()) {
        return Err(LandfoldError::Msg(
            "stretch references must have a finite, nonzero separation".into(),
        ));
    }
    for v in &mut axis {
        *v /= norm;
    }
    let lab: Vec<_> = points
        .rows()
        .into_iter()
        .map(|row| {
            stable_euclid(row.iter(), ref_a.iter()) <= stable_euclid(row.iter(), ref_b.iter())
        })
        .collect();
    if lab.iter().all(|&t| t) || lab.iter().all(|&t| !t) {
        return Err(LandfoldError::Msg(
            "stretch suggestion needs points on both sides of the references".into(),
        ));
    }
    let mut within = Vec::new();
    let mut between = Vec::new();
    let mut alphas = Vec::new();
    let mut pair_w: Vec<(f64, f64)> = Vec::new();
    let mut pair_b: Vec<(f64, f64)> = Vec::new();
    // Keep lengths in the input units. Squaring can lose an entire
    // class of pairs even when the dimensionless stretch is moderate.
    for i in 0..n {
        for j in 0..i {
            let left = points.row(i);
            let right = points.row(j);
            let d0 = stable_euclid(left.iter(), right.iter());
            if !d0.is_finite() {
                continue;
            }
            let mut projection = Sum2::new();
            for ((&x, &y), &u) in left.iter().zip(right.iter()).zip(&axis) {
                projection.add_prod(x - y, u);
            }
            let along = projection.value().abs();
            if lab[i] == lab[j] {
                within.push(d0);
                if along > 0.0 {
                    pair_w.push((d0, along));
                }
            } else {
                between.push(d0);
                if along > 0.0 {
                    pair_b.push((d0, along));
                    if d0 < sigma {
                        // Factor sigma² - d0² before normalising so the
                        // small difference survives near the threshold.
                        let ratio = ((sigma - d0) / sigma) * (1.0 + d0 / sigma);
                        let stretch = ratio.sqrt() / (along / sigma);
                        let alpha = stretch * stretch;
                        if alpha.is_finite() {
                            alphas.push(alpha);
                        }
                    }
                }
            }
        }
    }
    if between.is_empty() {
        return Err(LandfoldError::Msg(
            "stretch suggestion found no between-class pairs".into(),
        ));
    }
    within.sort_by(f64::total_cmp);
    between.sort_by(f64::total_cmp);
    alphas.sort_by(f64::total_cmp);
    let alpha_plugin = if alphas.is_empty() {
        0.0
    } else {
        alphas[alphas.len() / 2]
    };
    let (alpha, alpha_lo, alpha_hi) = if let Some(tf) = tfun {
        map_alpha(&pair_w, &pair_b, tf)?
    } else {
        (alpha_plugin, alpha_plugin, alpha_plugin)
    };
    Ok(StretchReport {
        alpha,
        alpha_lo,
        alpha_hi,
        alpha_plugin,
        n_between: between.len(),
        n_within: within.len(),
        n_used: alphas.len(),
        median_within: median(&within),
        median_between: median(&between),
        sigma,
    })
}

/// MAP and 16/84 posterior percentiles of α under a flat prior on α≥0
/// and Bernoulli pair labels with success probability F(D(α)).
fn map_alpha(
    pair_w: &[(f64, f64)],
    pair_b: &[(f64, f64)],
    tfun: &Transfer,
) -> Result<(f64, f64, f64)> {
    const NGRID: usize = 201;
    const AMAX: f64 = 20.0;
    let mut nll = vec![0.0; NGRID];
    let mut best = 0usize;
    let mut best_v = f64::INFINITY;
    for g in 0..NGRID {
        let alpha = AMAX * (g as f64) / ((NGRID - 1) as f64);
        let mut loss = Sum2::new();
        let scale = alpha.sqrt();
        for &(d0, along) in pair_b {
            let d = hypot_certified(d0, scale * along);
            let f = tfun.f(d).clamp(1e-12, 1.0 - 1e-12);
            loss.add(-ln_certified(f));
        }
        for &(d0, along) in pair_w {
            let d = hypot_certified(d0, scale * along);
            let f = tfun.f(d).clamp(1e-12, 1.0 - 1e-12);
            loss.add(-ln1p_certified(-f));
        }
        let mut v = loss.value();
        if !v.is_finite() {
            v = f64::INFINITY;
        }
        nll[g] = v;
        if v < best_v {
            best_v = v;
            best = g;
        }
    }
    if !best_v.is_finite() {
        return Err(LandfoldError::Msg("stretch posterior is non-finite".into()));
    }
    let mut post = vec![0.0; NGRID];
    for g in 0..NGRID {
        post[g] = exp_certified(-(nll[g] - best_v));
    }
    let z = sum2(&post);
    if !(z > 0.0 && z.is_finite()) {
        return Err(LandfoldError::Msg(
            "stretch posterior could not be normalised".into(),
        ));
    }
    for w in &mut post {
        *w /= z;
    }
    let mut cdf = 0.0;
    let mut lo = 0.0;
    let mut hi = AMAX;
    let mut seen_lo = false;
    for g in 0..NGRID {
        let alpha = AMAX * (g as f64) / ((NGRID - 1) as f64);
        cdf += post[g];
        if !seen_lo && cdf >= 0.16 {
            lo = alpha;
            seen_lo = true;
        }
        if cdf >= 0.84 {
            hi = alpha;
            break;
        }
    }
    let map = AMAX * (best as f64) / ((NGRID - 1) as f64);
    Ok((map, lo, hi))
}

fn median(sorted: &[f64]) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[sorted.len() / 2]
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn knee_sits_between_a_tight_cluster_and_a_far_tail() {
        let mut d = vec![1.0; 80];
        d.extend(std::iter::repeat_n(10.0, 20));
        let s = suggest_scale(&d).unwrap();
        assert!(s.knee >= 1.0 && s.knee <= 10.0);
        assert_relative_eq!(s.q50, 1.0, epsilon = 1e-12);
        assert_eq!(s.n_pairs, 100);
    }

    #[test]
    fn rejects_empty_and_nonpositive() {
        assert!(suggest_scale(&[]).is_err());
        assert!(suggest_scale(&[0.0, 0.0]).is_err());
    }

    #[test]
    fn map_alpha_is_positive_when_the_sigmoid_cannot_tell_the_classes_apart() {
        use crate::transfer::Transfer;
        use ndarray::array;
        let pts = array![[0.0, 0.0], [0.1, 0.0], [3.0, 0.0], [3.1, 0.0]];
        let tf = Transfer::xsigmoid(5.0, 8.0, 1.0).unwrap();
        let s = suggest_alpha(
            pts.view(),
            array![0.0, 0.0].view(),
            array![3.0, 0.0].view(),
            &tf,
        )
        .unwrap();
        assert!(s.alpha >= 0.0);
        assert!(s.alpha_lo <= s.alpha_hi);
        assert!(s.n_between >= 1);
        assert!(s.alpha.is_finite());
    }

    #[test]
    fn plugin_alpha_is_zero_when_every_between_pair_already_sits_past_sigma() {
        use crate::transfer::Transfer;
        use ndarray::array;
        let pts = array![[0.0, 0.0], [0.1, 0.0], [20.0, 0.0], [20.1, 0.0]];
        let tf = Transfer::xsigmoid(5.0, 8.0, 1.0).unwrap();
        let s = suggest_alpha(
            pts.view(),
            array![0.0, 0.0].view(),
            array![20.0, 0.0].view(),
            &tf,
        )
        .unwrap();
        assert_eq!(s.alpha_plugin, 0.0);
        assert!(s.median_between > 5.0);
    }
}

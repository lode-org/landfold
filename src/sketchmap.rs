//! Two-dimensional sketch-map over a dissimilarity matrix, with a fixed-step
//! stress descent and out-of-sample projection.
//!
//! Sketch-map (Ceriotti, Tribello and Parrinello, PNAS 108, 13023 (2011))
//! passes high-D and low-D distances through sigmoid switch functions, so
//! only intermediate length scales contribute to the stress. This module
//! fits a 2-D map from a precomputed symmetric distance matrix, for inputs
//! that live in dissimilarity space rather than in fixed-length coordinates,
//! and projects a new point from its distance row to the landmarks.
//!
//! Two stress minimizers are selectable by [`SketchMapMinimizer`]:
//!
//! - [`SketchMapMinimizer::FixedStep`], the default, is unnormalized
//!   fixed-step gradient descent from classical MDS of the switched
//!   distances. It evaluates the Ceriotti switch with `powf` throughout and
//!   accepts a leading exponent below 1.
//! - [`SketchMapMinimizer::ConjugateGradient`] runs [`crate::embed`]: the
//!   gradient is divided by the pair-weight mass and the step is a line
//!   search, so the map differs from the fixed-step one.
//!
//! The public switch [`sigmoid_switch`] is [`Transfer::xsigmoid`] where that
//! transfer accepts the parameters. A finite leading exponent below 1 uses
//! the `powf` formula. Any other rejection, and a non-finite evaluation, is 0.
//!
//! High-D switch: `F(r) = 1 - (1 + (2^{a/b}-1)(r/sigma)^a )^{-b/a}`;
//! the low-D switch `G` uses the same form with `(a', b', sigma')`.
//! Stress: `sum_{i<j} (F(D_ij) - G(d_ij))^2` over landmark pairs.

use crate::metric::Metric;
use crate::transfer::Transfer;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

/// Exponents `a` and `b` of the two switches, Eq. 2 of Ceriotti, Tribello
/// and Parrinello (2011): near 0 a switch grows as `r^a`, and far out it
/// approaches 1 as `1 - r^-b`. The paper reads them off the histogram of
/// high-D distances (`F` near 0 where the histogram is that of a
/// D-dimensional Gaussian, near 1 where it is that of uniform points) and
/// matches the switched short-range histograms by taking `a_low / 2` close
/// to `a_high / D`. Ceriotti, Tribello and Parrinello, J. Chem. Theory
/// Comput. 9, 1521 (2013), App. B, take `a_high = D` as a first guess and
/// `b_low = b_high`. A dissimilarity matrix has no dimension D, so there
/// is no default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SketchMapExponents {
    /// High-D exponent `a`.
    pub a_high: f64,
    /// High-D exponent `b`.
    pub b_high: f64,
    /// Low-D exponent `a`.
    pub a_low: f64,
    /// Low-D exponent `b`.
    pub b_low: f64,
}

impl SketchMapExponents {
    /// Eq. 2 is a switch from 0 to 1 only for finite `a, b > 0`.
    pub fn is_valid(&self) -> bool {
        [self.a_high, self.b_high, self.a_low, self.b_low]
            .iter()
            .all(|v| v.is_finite() && *v > 0.0)
    }
}

/// Sigmoid switch `1 - (1 + (2^{a/b}-1)(r/sigma)^a )^{-b/a}`.
///
/// Uses landfold's Ceriotti transfer when that transfer accepts `sigma`,
/// `a` and `b`. A finite `0 < a < 1` uses the historical formula. Returns 0
/// when `r`, `sigma`, `a`, or `b` is not finite and positive, when `2^{a/b}`
/// is not finite, or when the evaluation is not finite.
#[inline]
pub fn sigmoid_switch(r: f64, sigma: f64, a: f64, b: f64) -> f64 {
    switch_value(r, sigma, a, b, true)
}

/// Analytic derivative `dG/dr` of the sigmoid switch.
#[cfg(test)]
#[inline]
fn sigmoid_switch_deriv(r: f64, sigma: f64, a: f64, b: f64) -> f64 {
    switch_value(r, sigma, a, b, false)
}

fn positive_finite(r: f64, sigma: f64, a: f64, b: f64) -> bool {
    r.is_finite()
        && r > 0.0
        && sigma.is_finite()
        && sigma > 0.0
        && a.is_finite()
        && a > 0.0
        && b.is_finite()
        && b > 0.0
}

fn switch_value(r: f64, sigma: f64, a: f64, b: f64, value: bool) -> f64 {
    if !positive_finite(r, sigma, a, b) {
        return 0.0;
    }
    if let Ok(transfer) = Transfer::xsigmoid(sigma, a, b) {
        let out = if value { transfer.f(r) } else { transfer.df(r) };
        return if out.is_finite() { out } else { 0.0 };
    }
    // Landfold refuses a finite leading exponent below 1. A non-finite
    // `2^{a/b}` is a different rejection and stays 0.
    if !(a < 1.0) {
        return 0.0;
    }
    let out = if value {
        fixed_step_switch(r, sigma, a, b)
    } else {
        fixed_step_switch_deriv(r, sigma, a, b)
    };
    if out.is_finite() { out } else { 0.0 }
}

/// Euclidean distance between two rows.
///
/// Finite rows of equal length use landfold's Euclidean metric. A
/// non-finite coordinate keeps the previous sum-of-squares value, which
/// that metric rejects.
#[inline]
pub fn row_l2(a: ArrayView1<f64>, b: ArrayView1<f64>) -> f64 {
    let finite = a.len() == b.len() && a.iter().chain(b.iter()).all(|v| v.is_finite());
    if finite {
        return crate::metric::stable_euclid(a.iter(), b.iter());
    }
    a.iter()
        .zip(b.iter())
        .map(|(u, v)| (u - v).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Pairwise high-D Euclidean distance matrix (n x n).
///
/// Finite points with more than one column go through
/// [`crate::pairwise_euclid`]. A single column uses
/// [`crate::pairwise()`]: the Gram matrix of that shape is column-major,
/// and the parallel GEMM path of `pairwise_euclid` rejects it. An empty or
/// non-finite cloud, which both functions reject, is filled from [`row_l2`].
pub fn pairwise_l2(x: ArrayView2<f64>) -> Array2<f64> {
    if x.nrows() > 0 && x.iter().all(|v| v.is_finite()) {
        let distances = if x.ncols() > 1 && x.is_standard_layout() {
            crate::pairwise_euclid(x)
        } else {
            crate::pairwise(x, &crate::Euclid)
        };
        if let Ok(distances) = distances {
            return distances;
        }
    }
    let n = x.nrows();
    let mut d = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in (i + 1)..n {
            let dij = row_l2(x.row(i), x.row(j));
            d[[i, j]] = dij;
            d[[j, i]] = dij;
        }
    }
    d
}

/// Median of the strictly positive off-diagonal entries (automatic sigma).
pub fn median_pairwise(d: ArrayView2<f64>) -> f64 {
    let n = d.nrows();
    let mut vals = Vec::with_capacity(n * n / 2);
    for i in 0..n {
        for j in (i + 1)..n {
            let v = d[[i, j]];
            if v.is_finite() && v > 0.0 {
                vals.push(v);
            }
        }
    }
    if vals.is_empty() {
        return 1.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    vals[vals.len() / 2].max(1e-9)
}

/// Fitted 2-D sketch-map over landmark states.
#[derive(Clone, Debug)]
pub struct SketchMap2d {
    /// Embedded landmark coordinates, shape (n, 2).
    pub embedded: Array2<f64>,
    /// High-D switch scale.
    pub sigma_high: f64,
    /// Low-D switch scale.
    pub sigma_low: f64,
    /// High-D sigmoid exponent `a`.
    pub a_high: f64,
    /// High-D sigmoid exponent `b`.
    pub b_high: f64,
    /// Low-D sigmoid exponent `a`.
    pub a_low: f64,
    /// Low-D sigmoid exponent `b`.
    pub b_low: f64,
}

/// Stress minimizer for [`SketchMap2d::fit_from_distances_with`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SketchMapMinimizer {
    /// Unnormalized fixed-step gradient descent from classical MDS.
    ///
    /// Each step subtracts `lr` times the raw pair-sum gradient of
    /// `sum_{i<j} (F(D_ij) - G(d_ij))^2` and recenters. This is the default.
    /// `n_iters` of 0 returns the centered classical-MDS start.
    #[default]
    FixedStep,
    /// landfold's pair-normalized Polak-Ribiere conjugate gradient.
    ///
    /// The gradient is divided by the pair-weight mass and the step is a
    /// line search, so the embedding differs from [`Self::FixedStep`].
    /// A leading exponent below 1 returns no map, which is that transfer's
    /// domain.
    ConjugateGradient,
}

impl SketchMap2d {
    /// Fit a 2-D sketch-map from a symmetric dissimilarity matrix by
    /// gradient descent on the sketch-map stress, initialized from
    /// classical MDS on the switched dissimilarities. `sigma` of 0 or
    /// non-finite selects the median pairwise distance. Returns `None`
    /// for fewer than 3 states, a non-square matrix, or exponents that
    /// fail [`SketchMapExponents::is_valid`].
    ///
    /// This is [`SketchMapMinimizer::FixedStep`]. The pair-normalized
    /// conjugate gradient is [`Self::fit_from_distances_with`].
    pub fn fit_from_distances(
        d_high: ArrayView2<f64>,
        n_iters: usize,
        lr: f64,
        sigma: f64,
        exponents: SketchMapExponents,
    ) -> Option<Self> {
        Self::fit_from_distances_with(
            d_high,
            n_iters,
            lr,
            sigma,
            exponents,
            SketchMapMinimizer::FixedStep,
        )
    }

    /// [`fit_from_distances`](Self::fit_from_distances) with an explicit minimizer.
    pub fn fit_from_distances_with(
        d_high: ArrayView2<f64>,
        n_iters: usize,
        lr: f64,
        sigma: f64,
        exponents: SketchMapExponents,
        minimizer: SketchMapMinimizer,
    ) -> Option<Self> {
        match minimizer {
            SketchMapMinimizer::FixedStep => {
                Self::fit_fixed_step(d_high, n_iters, lr, sigma, exponents)
            }
            SketchMapMinimizer::ConjugateGradient => {
                Self::fit_conjugate_gradient(d_high, n_iters, lr, sigma, exponents)
            }
        }
    }

    fn fit_fixed_step(
        d_high: ArrayView2<f64>,
        n_iters: usize,
        lr: f64,
        sigma: f64,
        exponents: SketchMapExponents,
    ) -> Option<Self> {
        let n = d_high.nrows();
        if n < 3 || d_high.ncols() != n || !exponents.is_valid() {
            return None;
        }
        let sigma_high = if sigma.is_finite() && sigma > 0.0 {
            sigma
        } else {
            median_pairwise(d_high)
        };
        let sigma_low = sigma_high;
        let SketchMapExponents {
            a_high: a_h,
            b_high: b_h,
            a_low: a_l,
            b_low: b_l,
        } = exponents;

        let mut fmat = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in (i + 1)..n {
                let f = fixed_step_switch(d_high[[i, j]], sigma_high, a_h, b_h);
                fmat[[i, j]] = f;
                fmat[[j, i]] = f;
            }
        }

        let mut embedded = classical_mds_2d(fmat.view())?;
        center_rows_2d(&mut embedded);

        let lr = lr.max(1e-8);
        for _ in 0..n_iters {
            let mut grad = Array2::<f64>::zeros((n, 2));
            for i in 0..n {
                for j in (i + 1)..n {
                    let dx = embedded[[i, 0]] - embedded[[j, 0]];
                    let dy = embedded[[i, 1]] - embedded[[j, 1]];
                    let dij = (dx * dx + dy * dy).sqrt().max(1e-12);
                    let g = fixed_step_switch(dij, sigma_low, a_l, b_l);
                    let diff = g - fmat[[i, j]];
                    let dg_dd = fixed_step_switch_deriv(dij, sigma_low, a_l, b_l);
                    let coef = 2.0 * diff * dg_dd / dij;
                    grad[[i, 0]] += coef * dx;
                    grad[[i, 1]] += coef * dy;
                    grad[[j, 0]] -= coef * dx;
                    grad[[j, 1]] -= coef * dy;
                }
            }
            for i in 0..n {
                embedded[[i, 0]] -= lr * grad[[i, 0]];
                embedded[[i, 1]] -= lr * grad[[i, 1]];
            }
            center_rows_2d(&mut embedded);
        }

        Some(Self {
            embedded,
            sigma_high,
            sigma_low,
            a_high: a_h,
            b_high: b_h,
            a_low: a_l,
            b_low: b_l,
        })
    }

    /// landfold pair-normalized conjugate gradient. Returns `None` when the
    /// transfer cannot be built (`a < 1`) or the distance matrix is rejected.
    fn fit_conjugate_gradient(
        d_high: ArrayView2<f64>,
        n_iters: usize,
        lr: f64,
        sigma: f64,
        exponents: SketchMapExponents,
    ) -> Option<Self> {
        let n = d_high.nrows();
        if n < 3 || d_high.ncols() != n || !exponents.is_valid() {
            return None;
        }
        let sigma_high = if sigma.is_finite() && sigma > 0.0 {
            sigma
        } else {
            median_pairwise(d_high)
        };
        let sigma_low = sigma_high;
        let tfun_hd = Transfer::xsigmoid(sigma_high, exponents.a_high, exponents.b_high).ok()?;
        let tfun_ld = Transfer::xsigmoid(sigma_low, exponents.a_low, exponents.b_low).ok()?;
        let step = if lr.is_finite() { lr.max(1e-8) } else { 1e-8 };
        let points = Array2::from_shape_fn((n, 1), |(i, _)| i as f64);
        let cg = crate::cg::CgOpts {
            maxiter: n_iters,
            istep: step,
            ..crate::cg::CgOpts::default()
        };
        let opts = crate::IterOpts {
            lowdim: 2,
            imix: 0.0,
            tfun_hd,
            tfun_ld,
            cg,
            solver: crate::Solver::Standard,
            center: true,
            preopt: 0,
            gopt: 0,
            global: None,
            midweight: false,
            pair_weights: None,
            init_transformed: true,
            stress_faithful: false,
        };
        let (embedding, _) = crate::embed(
            points.view(),
            &crate::Euclid,
            &opts,
            None,
            None,
            Some(d_high),
        )
        .ok()?;
        Some(Self {
            embedded: embedding.low,
            sigma_high,
            sigma_low,
            a_high: exponents.a_high,
            b_high: exponents.b_high,
            a_low: exponents.a_low,
            b_low: exponents.b_low,
        })
    }

    /// Fit from Euclidean point coordinates (n x dim); convenience for
    /// spectra already flattened to fixed length, and for tests.
    pub fn fit(
        points: ArrayView2<f64>,
        n_iters: usize,
        lr: f64,
        exponents: SketchMapExponents,
    ) -> Option<Self> {
        if points.nrows() < 3 || points.ncols() < 1 {
            return None;
        }
        let d = pairwise_l2(points);
        Self::fit_from_distances(d.view(), n_iters, lr, 0.0, exponents)
    }

    /// Out-of-sample projection given the new state's high-D distances
    /// to every landmark (few gradient steps from the nearest landmark).
    /// A budget of zero still takes one step.
    pub fn project_from_distances(
        &self,
        d_to_landmarks: ArrayView1<f64>,
        n_iters: usize,
    ) -> Array1<f64> {
        let n = self.embedded.nrows();
        assert_eq!(d_to_landmarks.len(), n);
        let mut best_i = 0usize;
        let mut best_d = f64::INFINITY;
        let mut f_to_l = vec![0.0; n];
        for i in 0..n {
            let d = d_to_landmarks[i];
            f_to_l[i] = fixed_step_switch(d, self.sigma_high, self.a_high, self.b_high);
            if d < best_d {
                best_d = d;
                best_i = i;
            }
        }
        let mut y0 = self.embedded[[best_i, 0]];
        let mut y1 = self.embedded[[best_i, 1]];
        let lr = 0.05 * self.sigma_low.max(1e-6);
        for _ in 0..n_iters.max(1) {
            let mut g0 = 0.0;
            let mut g1 = 0.0;
            for i in 0..n {
                let dx = y0 - self.embedded[[i, 0]];
                let dy = y1 - self.embedded[[i, 1]];
                let dij = (dx * dx + dy * dy).sqrt().max(1e-12);
                let g = fixed_step_switch(dij, self.sigma_low, self.a_low, self.b_low);
                let diff = g - f_to_l[i];
                let dg_dd = fixed_step_switch_deriv(dij, self.sigma_low, self.a_low, self.b_low);
                let coef = 2.0 * diff * dg_dd / dij;
                g0 += coef * dx;
                g1 += coef * dy;
            }
            y0 -= lr * g0;
            y1 -= lr * g1;
        }
        Array1::from_vec(vec![y0, y1])
    }

    /// Embedding-space novelty of a projected point: its distance to
    /// the nearest landmark embedding, normalized by the median
    /// landmark nearest-neighbor spacing. Values well above 1 mean the
    /// point sits outside the explored cloud (a frontier state that
    /// deserves a deeper discovery budget); values below 1 mean the
    /// surrounding region is already covered.
    pub fn novelty(&self, y: ArrayView1<f64>) -> f64 {
        let n = self.embedded.nrows();
        if n == 0 {
            return f64::INFINITY;
        }
        let mut d_min = f64::INFINITY;
        let mut nn = vec![f64::INFINITY; n];
        for i in 0..n {
            let dx = y[0] - self.embedded[[i, 0]];
            let dy = y[1] - self.embedded[[i, 1]];
            let d = (dx * dx + dy * dy).sqrt();
            if d < d_min {
                d_min = d;
            }
            for j in 0..n {
                if i == j {
                    continue;
                }
                let ddx = self.embedded[[i, 0]] - self.embedded[[j, 0]];
                let ddy = self.embedded[[i, 1]] - self.embedded[[j, 1]];
                let dd = (ddx * ddx + ddy * ddy).sqrt();
                if dd < nn[i] {
                    nn[i] = dd;
                }
            }
        }
        nn.retain(|v| v.is_finite() && *v > 0.0);
        if nn.is_empty() {
            return f64::INFINITY;
        }
        nn.sort_by(|a, b| a.total_cmp(b));
        let med = nn[nn.len() / 2].max(1e-12);
        d_min / med
    }
}

/// Ceriotti switch used by the fixed-step minimizer and projection.
///
/// [`sigmoid_switch`] evaluates landfold's transfer. That transfer refuses
/// `a < 1` and takes small integer powers with `powi`. This form is `powf`
/// throughout. A non-finite `2^{a/b}` or a non-finite value is 0. The
/// published maps were fitted with this descent.
#[inline]
fn fixed_step_switch(r: f64, sigma: f64, a: f64, b: f64) -> f64 {
    if !positive_finite(r, sigma, a, b) {
        return 0.0;
    }
    let c = rgsafemath_core::pow_certified(2.0_f64, a / b) - 1.0;
    if !c.is_finite() {
        return 0.0;
    }
    let t = 1.0 + c * rgsafemath_core::pow_certified(r / sigma, a);
    let out = 1.0 - rgsafemath_core::pow_certified(t, -b / a);
    if out.is_finite() { out } else { 0.0 }
}

/// Analytic derivative `dG/dr` of [`fixed_step_switch`].
#[inline]
fn fixed_step_switch_deriv(r: f64, sigma: f64, a: f64, b: f64) -> f64 {
    if !positive_finite(r, sigma, a, b) {
        return 0.0;
    }
    let c = rgsafemath_core::pow_certified(2.0_f64, a / b) - 1.0;
    if !c.is_finite() {
        return 0.0;
    }
    let u = r / sigma;
    let term = 1.0 + c * rgsafemath_core::pow_certified(u, a);
    let out = (b / sigma)
        * c
        * rgsafemath_core::pow_certified(u, a - 1.0)
        * rgsafemath_core::pow_certified(term, -b / a - 1.0);
    if out.is_finite() { out } else { 0.0 }
}

fn center_rows_2d(y: &mut Array2<f64>) {
    let n = y.nrows() as f64;
    let m0: f64 = y.column(0).sum() / n;
    let m1: f64 = y.column(1).sum() / n;
    for i in 0..y.nrows() {
        y[[i, 0]] -= m0;
        y[[i, 1]] -= m1;
    }
}

/// Classical MDS to 2-D from a symmetric dissimilarity matrix
/// (double-centering plus power iteration for the top two eigenpairs).
fn classical_mds_2d(dist: ArrayView2<f64>) -> Option<Array2<f64>> {
    let n = dist.nrows();
    if n < 2 {
        return None;
    }
    let mut d2 = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            d2[[i, j]] = dist[[i, j]] * dist[[i, j]];
        }
    }
    let mut row_mean = vec![0.0; n];
    let mut col_mean = vec![0.0; n];
    let mut total = 0.0;
    for i in 0..n {
        for j in 0..n {
            row_mean[i] += d2[[i, j]];
            col_mean[j] += d2[[i, j]];
            total += d2[[i, j]];
        }
    }
    for i in 0..n {
        row_mean[i] /= n as f64;
        col_mean[i] /= n as f64;
    }
    total /= (n * n) as f64;
    // Equal row means leave a uniform power iterate in the null space.
    // Resolve the eigenspace directly on small landmark sets. A seeded
    // range finder keeps the cost quadratic on larger distance matrices.
    if total > 0.0
        && row_mean
            .iter()
            .all(|x| (x - total).abs() <= f64::EPSILON * n as f64 * total)
    {
        return if n <= 256 {
            crate::classical_mds(dist, 2)
        } else {
            crate::randomized_mds(dist, 2, 12, 42)
        }
        .ok()
        .map(|(points, _)| points);
    }
    let mut b = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            b[[i, j]] = -0.5 * (d2[[i, j]] - row_mean[i] - col_mean[j] + total);
        }
    }
    let mut y = Array2::<f64>::zeros((n, 2));
    for k in 0..2 {
        let mut v = Array1::from_elem(n, 1.0 / (n as f64).sqrt());
        if k == 1 {
            let prev = y.column(0).to_owned();
            let dot: f64 = v.iter().zip(prev.iter()).map(|(a, b)| a * b).sum();
            for i in 0..n {
                v[i] -= dot * prev[i];
            }
            let norm = v.dot(&v).sqrt().max(1e-15);
            v.mapv_inplace(|z| z / norm);
        }
        let mut lambda = 0.0;
        for _ in 0..80 {
            let mut w = Array1::zeros(n);
            for i in 0..n {
                let mut acc = 0.0;
                for j in 0..n {
                    acc += b[[i, j]] * v[j];
                }
                w[i] = acc;
            }
            if k == 1 {
                let prev = y.column(0).to_owned();
                let dot: f64 = w.iter().zip(prev.iter()).map(|(a, b)| a * b).sum();
                for i in 0..n {
                    w[i] -= dot * prev[i];
                }
            }
            let norm = w.dot(&w).sqrt().max(1e-15);
            v = w / norm;
            let mut num = 0.0;
            for i in 0..n {
                let mut acc = 0.0;
                for j in 0..n {
                    acc += b[[i, j]] * v[j];
                }
                num += v[i] * acc;
            }
            lambda = num;
        }
        let scale = lambda.max(0.0).sqrt();
        for i in 0..n {
            y[[i, k]] = scale * v[i];
        }
    }
    Some(y)
}

/// Dissimilarity lookup for Gonzalez farthest-point sampling.
///
/// Point coordinate 0 is the row index. A non-finite or negative entry is
/// reported as 0 so the library's nonnegative metric still runs; such an
/// entry never wins a strict farthest-point comparison.
struct DistanceLookup<'a> {
    distances: ArrayView2<'a, f64>,
}

impl Metric for DistanceLookup<'_> {
    fn dist_unchecked(&self, a: &[f64], b: &[f64]) -> f64 {
        let i = a[0] as usize;
        let j = b[0] as usize;
        let value = self.distances[(i, j)];
        if value.is_finite() && value >= 0.0 {
            value
        } else {
            0.0
        }
    }
}

/// Select up to `max_landmarks` diverse indices from a symmetric
/// dissimilarity matrix (Gonzalez farthest-point sampling).
///
/// The selection is [`crate::farthest_point`] with the first row as the
/// seed. `max_landmarks` of 0, or an empty matrix, returns no indices. A
/// request larger than the matrix is clamped to the matrix order.
pub fn farthest_point_landmarks_from_distances(
    d: ArrayView2<f64>,
    max_landmarks: usize,
) -> Vec<usize> {
    let n = d.nrows();
    if n == 0 || max_landmarks == 0 || d.ncols() != n {
        return Vec::new();
    }
    let k = max_landmarks.min(n);
    let points = Array2::from_shape_fn((n, 1), |(i, _)| i as f64);
    crate::farthest_point(points.view(), &DistanceLookup { distances: d }, k, None, 0)
        .map(|landmarks| landmarks.index)
        .unwrap_or_default()
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {

    use super::*;
    use ndarray::array;

    /// The exponents these tests ran with when the library fixed them: the
    /// rule of [`SketchMapExponents`] for a 4-D input (`a_high = D`,
    /// `a_low = 2 a_high / D`, `b_low = b_high`) with `b_high = 2`.
    const EXPONENTS: SketchMapExponents = SketchMapExponents {
        a_high: 4.0,
        b_high: 2.0,
        a_low: 2.0,
        b_low: 2.0,
    };

    fn mds_refuses_fewer_than_two_points(dist: ArrayView2<f64>) {
        assert!(crate::classical_mds(dist, 2).is_err());
    }

    #[test]
    fn sigmoid_is_zero_at_origin_and_increases() {
        let s0 = sigmoid_switch(0.0, 1.0, 4.0, 2.0);
        let s1 = sigmoid_switch(1.0, 1.0, 4.0, 2.0);
        let s2 = sigmoid_switch(2.0, 1.0, 4.0, 2.0);
        assert!((s0 - 0.0).abs() < 1e-15);
        assert!(s1 > s0);
        assert!(s2 > s1);
        assert!(s2 < 1.0);
    }

    #[test]
    fn sigmoid_deriv_matches_finite_difference() {
        let (sigma, a, b) = (1.3, 4.0, 2.0);
        for &r in &[0.2, 0.7, 1.0, 1.9, 3.4] {
            let h = 1e-6;
            let fd = (sigmoid_switch(r + h, sigma, a, b) - sigmoid_switch(r - h, sigma, a, b))
                / (2.0 * h);
            let an = sigmoid_switch_deriv(r, sigma, a, b);
            assert!((fd - an).abs() < 1e-6, "r={r}: fd={fd} analytic={an}");
        }
    }

    #[test]
    fn sketchmap_separates_two_clusters_in_2d() {
        let mut pts = Array2::<f64>::zeros((10, 4));
        for i in 0..5 {
            pts[[i, 0]] = -2.0 + 0.05 * i as f64;
            pts[[i, 1]] = -2.0;
            pts[[i + 5, 0]] = 2.0 + 0.05 * i as f64;
            pts[[i + 5, 1]] = 2.0;
        }
        let sm = SketchMap2d::fit(pts.view(), 40, 0.05, EXPONENTS).expect("fit");
        let mut m0 = [0.0; 2];
        let mut m1 = [0.0; 2];
        for i in 0..5 {
            m0[0] += sm.embedded[[i, 0]];
            m0[1] += sm.embedded[[i, 1]];
            m1[0] += sm.embedded[[i + 5, 0]];
            m1[1] += sm.embedded[[i + 5, 1]];
        }
        for v in m0.iter_mut().chain(m1.iter_mut()) {
            *v /= 5.0;
        }
        let sep = ((m0[0] - m1[0]).powi(2) + (m0[1] - m1[1]).powi(2)).sqrt();
        assert!(sep > 0.5, "clusters should separate, sep={sep}");
        // OOS by distances to landmarks: a point in cluster 0.
        let x = array![-2.0, -2.0, 0.0, 0.0];
        let mut d = Array1::zeros(10);
        for i in 0..10 {
            d[i] = row_l2(x.view(), pts.row(i));
        }
        let y = sm.project_from_distances(d.view(), 30);
        let d0 = ((y[0] - m0[0]).powi(2) + (y[1] - m0[1]).powi(2)).sqrt();
        let d1 = ((y[0] - m1[0]).powi(2) + (y[1] - m1[1]).powi(2)).sqrt();
        assert!(d0 < d1, "OOS should land near cluster 0: {d0} vs {d1}");
        // In-cluster point is not novel; a far outlier is.
        let nov_in = sm.novelty(y.view());
        let far = Array1::from_vec(vec![50.0, 50.0]);
        let nov_out = sm.novelty(far.view());
        assert!(nov_out > nov_in, "outlier must score more novel");
    }

    #[test]
    fn fit_from_distances_matches_fit_on_euclidean_input() {
        let pts = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [3.0, 3.0], [3.1, 2.9],];
        let d = pairwise_l2(pts.view());
        let a = SketchMap2d::fit(pts.view(), 30, 0.05, EXPONENTS).expect("fit");
        let b = SketchMap2d::fit_from_distances(d.view(), 30, 0.05, 0.0, EXPONENTS)
            .expect("fit_from_distances");
        // `fit` runs the same operations on the same matrix, so the two
        // embeddings agree bit for bit.
        assert_eq!(a.embedded, b.embedded);
    }

    #[test]
    fn fit_keeps_the_given_exponents() {
        let pts = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [3.0, 3.0], [3.1, 2.9],];
        let e = SketchMapExponents {
            a_high: 6.0,
            b_high: 3.0,
            a_low: 2.0,
            b_low: 5.0,
        };
        let sm = SketchMap2d::fit(pts.view(), 5, 0.05, e).expect("fit");
        assert_eq!(
            (sm.a_high, sm.b_high, sm.a_low, sm.b_low),
            (e.a_high, e.b_high, e.a_low, e.b_low)
        );
    }

    #[test]
    fn fit_refuses_exponents_outside_eq_2() {
        let d = pairwise_l2(array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]].view());
        let ok = EXPONENTS;
        assert!(SketchMap2d::fit_from_distances(d.view(), 1, 0.05, 0.0, ok).is_some());
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            for e in [
                SketchMapExponents { a_high: bad, ..ok },
                SketchMapExponents { b_high: bad, ..ok },
                SketchMapExponents { a_low: bad, ..ok },
                SketchMapExponents { b_low: bad, ..ok },
            ] {
                let fit = SketchMap2d::fit_from_distances(d.view(), 1, 0.05, 0.0, e);
                assert!(fit.is_none(), "{e:?}");
            }
        }
    }

    #[test]
    fn farthest_point_landmarks_are_diverse() {
        let pts = array![
            [0.0, 0.0],
            [0.1, 0.0],
            [10.0, 0.0],
            [0.0, 10.0],
            [10.0, 10.0],
        ];
        let d = pairwise_l2(pts.view());
        let picks = farthest_point_landmarks_from_distances(d.view(), 4);
        assert_eq!(picks.len(), 4);
        // The near-duplicate of point 0 (index 1) must be picked last if
        // at all: the corners win first.
        assert!(!picks[..3].contains(&1), "picks={picks:?}");
    }

    #[test]
    fn landmarks_match_landfold_farthest_point() {
        let pts = array![
            [0.0, 0.0],
            [0.1, 0.0],
            [10.0, 0.0],
            [0.0, 10.0],
            [10.0, 10.0],
        ];
        let d = pairwise_l2(pts.view());
        let picks = farthest_point_landmarks_from_distances(d.view(), 4);
        let landmarks = crate::farthest_point(pts.view(), &crate::Euclid, 4, None, 0).unwrap();
        assert_eq!(picks, landmarks.index);
    }

    #[test]
    fn switch_matches_the_landfold_transfer() {
        let transfer = Transfer::xsigmoid(1.3, 4.0, 2.0).unwrap();
        for &r in &[0.2, 1.0, 1.9, 3.4] {
            let value = sigmoid_switch(r, 1.3, 4.0, 2.0);
            let slope = sigmoid_switch_deriv(r, 1.3, 4.0, 2.0);
            assert!((value - transfer.f(r)).abs() < 1e-12, "r={r}");
            assert!((slope - transfer.df(r)).abs() < 1e-12, "r={r}");
        }
        assert!(Transfer::xsigmoid(1.0, 0.5, 2.0).is_err());
    }

    #[test]
    fn sigmoid_switch_matches_develop_below_unit_exponent() {
        // Values of the Ceriotti `powf` formula on amsel develop 9e674d23,
        // where this module was written.
        // landfold rejects every row because `0 < a < 1`.
        let cases = [
            (1.0, 1.0, 0.5, 2.0, 0.4999999999999999, 0.15910358474628547),
            (0.3, 1.3, 0.25, 3.0, 0.384084212916608, 0.24379423315992585),
            (2.5, 0.7, 0.9, 1.5, 0.7993850054573293, 0.07445631345986618),
            (
                1.0,
                2.0,
                1.0e-3,
                4.0,
                0.4997598198532288,
                0.00034646983325689124,
            ),
            (0.8, 0.8, 0.1, 0.2, 0.5, 0.03661165235168156),
            (4.0, 1.1, 0.999, 2.5, 0.8542790184833184, 0.0488918297494172),
        ];
        for (r, sigma, a, b, value, slope) in cases {
            let got = sigmoid_switch(r, sigma, a, b);
            let deriv = sigmoid_switch_deriv(r, sigma, a, b);
            assert!(
                (got - value).abs() <= 1e-12,
                "value r={r} sigma={sigma} a={a} b={b}: got={got} develop={value}"
            );
            assert!(
                (deriv - slope).abs() <= 1e-12,
                "deriv r={r} sigma={sigma} a={a} b={b}: got={deriv} develop={slope}"
            );
        }
    }

    #[test]
    fn sigmoid_switch_guards_overflowing_power_of_two() {
        // `2^{10000/1}` is not finite. 16c1bcfe returned 0; an unguarded
        // fallback is NaN at `r = 0.5` and 1 at `r = sigma`.
        assert_eq!(sigmoid_switch(0.5, 1.0, 10000.0, 1.0), 0.0);
        assert_eq!(sigmoid_switch(1.0, 1.0, 10000.0, 1.0), 0.0);
        assert_eq!(sigmoid_switch_deriv(0.5, 1.0, 10000.0, 1.0), 0.0);
        assert_eq!(sigmoid_switch_deriv(1.0, 1.0, 10000.0, 1.0), 0.0);
    }

    #[test]
    fn sigmoid_switch_guards_non_finite_inputs() {
        // A non-finite argument or `b = 0` makes the fallback derivative NaN.
        let non_finite = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        for r in non_finite {
            assert_eq!(sigmoid_switch(r, 1.0, 0.5, 2.0), 0.0, "r={r}");
            assert_eq!(sigmoid_switch_deriv(r, 1.0, 0.5, 2.0), 0.0, "r={r}");
        }
        for sigma in non_finite {
            assert_eq!(sigmoid_switch(1.0, sigma, 2.0, 2.0), 0.0, "sigma={sigma}");
            assert_eq!(
                sigmoid_switch_deriv(1.0, sigma, 2.0, 2.0),
                0.0,
                "sigma={sigma}"
            );
        }
        for a in non_finite {
            assert_eq!(sigmoid_switch(1.0, 1.0, a, 2.0), 0.0, "a={a}");
            assert_eq!(sigmoid_switch_deriv(1.0, 1.0, a, 2.0), 0.0, "a={a}");
        }
        for b in non_finite {
            assert_eq!(sigmoid_switch(1.0, 1.0, 2.0, b), 0.0, "b={b}");
            assert_eq!(sigmoid_switch_deriv(1.0, 1.0, 2.0, b), 0.0, "b={b}");
        }
        assert_eq!(sigmoid_switch(1.0, 1.0, 2.0, 0.0), 0.0);
        assert_eq!(sigmoid_switch_deriv(1.0, 1.0, 2.0, 0.0), 0.0);
    }

    #[test]
    fn sigmoid_switch_guards_negative_exponents() {
        // The value is 0. The unguarded derivative is about -0.414 and 0.189.
        assert_eq!(sigmoid_switch(1.0, 1.0, -1.0, 2.0), 0.0);
        assert_eq!(sigmoid_switch_deriv(1.0, 1.0, -1.0, 2.0), 0.0);
        assert_eq!(sigmoid_switch(1.0, 1.0, 0.5, -2.0), 0.0);
        assert_eq!(sigmoid_switch_deriv(1.0, 1.0, 0.5, -2.0), 0.0);
    }

    #[test]
    fn sigmoid_switch_guards_vanishing_ratio_power() {
        // `(r/sigma)^{a-1}` overflows. The value is 0, so the slope is 0.
        assert_eq!(sigmoid_switch(1.0e-300, 1.0e100, 0.5, 2.0), 0.0);
        assert_eq!(sigmoid_switch_deriv(1.0e-300, 1.0e100, 0.5, 2.0), 0.0);
    }

    #[test]
    fn sigmoid_switch_guards_non_finite_coefficient() {
        // `0 < a < 1` still reaches the historical formula, and `2^{a/b}` overflows.
        assert_eq!(sigmoid_switch(1.0, 1.0, 0.5, 1.0e-8), 0.0);
        assert_eq!(sigmoid_switch_deriv(1.0, 1.0, 0.5, 1.0e-8), 0.0);
    }

    #[test]
    fn cov9_rest_sketchmap_switch_median_and_fit_reject_the_bad_inputs() {
        assert_eq!(sigmoid_switch(1.0, 1.0, 2.0, 2.0), 0.5);
        assert_eq!(sigmoid_switch(f64::NAN, 1.0, 2.0, 2.0), 0.0);
        assert_eq!(sigmoid_switch(1.0, f64::NAN, 2.0, 2.0), 0.0);
        assert_eq!(sigmoid_switch(1.0, 0.0, 2.0, 2.0), 0.0);
        assert_eq!(sigmoid_switch(1.0, 1.0, 0.0, 2.0), 0.0);
        assert_eq!(sigmoid_switch(1.0, 1.0, 2.0, -1.0), 0.0);
        assert_eq!(sigmoid_switch(-1.0, 1.0, 2.0, 2.0), 0.0);
        assert_eq!(sigmoid_switch_deriv(0.0, 1.0, 0.5, 2.0), 0.0);
        assert_eq!(sigmoid_switch_deriv(1.0, 0.0, 2.0, 2.0), 0.0);

        let zeros = array![[0.0, 0.0], [0.0, 0.0]];
        assert_eq!(median_pairwise(pairwise_l2(zeros.view()).view()), 1.0);
        let missing = array![[0.0, f64::NAN], [f64::NAN, 0.0]];
        assert_eq!(median_pairwise(missing.view()), 1.0);
        let negative = array![[0.0, -5.0], [-5.0, 0.0]];
        assert_eq!(median_pairwise(negative.view()), 1.0);
        let four = array![[0.0, 4.0], [4.0, 0.0]];
        assert_eq!(median_pairwise(four.view()), 4.0);

        let three = pairwise_l2(array![[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]].view());
        let fitted =
            SketchMap2d::fit_from_distances(three.view(), 0, 0.05, 2.0, EXPONENTS).unwrap();
        assert_eq!(fitted.sigma_high, 2.0);
        let from_median =
            SketchMap2d::fit_from_distances(three.view(), 0, 0.05, f64::NAN, EXPONENTS).unwrap();
        assert_eq!(from_median.sigma_high, median_pairwise(three.view()));
        let pair = pairwise_l2(array![[0.0, 0.0], [1.0, 0.0]].view());
        assert!(SketchMap2d::fit_from_distances(pair.view(), 1, 0.05, 1.0, EXPONENTS).is_none());
        let wide = Array2::<f64>::zeros((3, 2));
        assert!(SketchMap2d::fit_from_distances(wide.view(), 1, 0.05, 1.0, EXPONENTS).is_none());
        assert!(SketchMap2d::fit(array![[0.0], [1.0]].view(), 1, 0.05, EXPONENTS).is_none());
        assert!(
            SketchMap2d::fit(Array2::<f64>::zeros((3, 0)).view(), 1, 0.05, EXPONENTS).is_none()
        );

        let piled = SketchMap2d {
            embedded: array![[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
            sigma_high: 1.0,
            sigma_low: 1.0,
            a_high: 2.0,
            b_high: 2.0,
            a_low: 2.0,
            b_low: 2.0,
        };
        assert!(piled.novelty(array![1.0, 0.0].view()).is_infinite());
        let empty = Array2::<f64>::zeros((0, 0));
        assert!(farthest_point_landmarks_from_distances(empty.view(), 3).is_empty());
        assert!(farthest_point_landmarks_from_distances(three.view(), 0).is_empty());
    }

    #[test]
    fn cov11_mid_sketchmap_empty_and_coincident_landmarks_pin_novelty() {
        let empty = SketchMap2d {
            embedded: Array2::<f64>::zeros((0, 2)),
            sigma_high: 1.0,
            sigma_low: 1.0,
            a_high: 2.0,
            b_high: 2.0,
            a_low: 2.0,
            b_low: 2.0,
        };
        assert_eq!(
            empty.novelty(array![3.0, 4.0].view()).to_bits(),
            f64::INFINITY.to_bits()
        );
        let mixed = SketchMap2d {
            embedded: array![[0.0, 0.0], [0.0, 0.0], [4.0, 0.0]],
            sigma_high: 1.0,
            sigma_low: 1.0,
            a_high: 2.0,
            b_high: 2.0,
            a_low: 2.0,
            b_low: 2.0,
        };
        assert_eq!(
            mixed.novelty(array![0.0, 3.0].view()).to_bits(),
            0.75_f64.to_bits()
        );
    }

    /// One landmark never acquires a neighbour distance, so the spacing
    /// sample stays non-finite and novelty is infinite. Classical MDS
    /// refuses a matrix with fewer than two rows.
    #[test]
    fn cov12_sketch_one_landmark_and_a_single_row_are_undefined() {
        let one = SketchMap2d {
            embedded: array![[1.0, 2.0]],
            sigma_high: 1.0,
            sigma_low: 1.0,
            a_high: 2.0,
            b_high: 2.0,
            a_low: 2.0,
            b_low: 2.0,
        };
        assert_eq!(
            one.novelty(array![1.0, 2.0].view()).to_bits(),
            f64::INFINITY.to_bits()
        );
        let row = Array2::<f64>::zeros((1, 1));
        mds_refuses_fewer_than_two_points(row.view());
        let empty = Array2::<f64>::zeros((0, 0));
        mds_refuses_fewer_than_two_points(empty.view());
    }

    /// Two landmarks on the same point have spacing 0, which the retain drops.
    #[test]
    fn cov12_sketch_a_zero_spacing_is_dropped() {
        let piled = SketchMap2d {
            embedded: array![[1.0, 2.0], [1.0, 2.0]],
            sigma_high: 1.0,
            sigma_low: 1.0,
            a_high: 2.0,
            b_high: 2.0,
            a_low: 2.0,
            b_low: 2.0,
        };
        assert_eq!(
            piled.novelty(array![0.0, 0.0].view()).to_bits(),
            f64::INFINITY.to_bits()
        );
    }

    #[test]
    fn switch_is_one_half_at_the_scale_and_zero_off_the_domain() {
        let mid = sigmoid_switch(1.0, 1.0, 4.0, 2.0);
        assert!((mid - 0.5).abs() < 1e-12, "{mid}");
        for value in [
            sigmoid_switch(f64::NAN, 1.0, 1.0, 1.0),
            sigmoid_switch(1.0, 0.0, 1.0, 1.0),
            sigmoid_switch(1.0, f64::INFINITY, 1.0, 1.0),
            sigmoid_switch(-1.0, 1.0, 1.0, 1.0),
            sigmoid_switch(1.0, 1.0, 0.0, 1.0),
            sigmoid_switch(1.0, 1.0, 1.0, -2.0),
            sigmoid_switch_deriv(0.0, 1.0, 4.0, 2.0),
            sigmoid_switch_deriv(1.0, -1.0, 4.0, 2.0),
        ] {
            assert_eq!(value, 0.0);
        }
        assert!(EXPONENTS.is_valid());
        assert!(
            !SketchMapExponents {
                a_high: f64::NAN,
                ..EXPONENTS
            }
            .is_valid()
        );
    }

    #[test]
    fn distances_and_the_median_scale_have_closed_values() {
        let row = row_l2(array![0.0, 0.0].view(), array![3.0, 4.0].view());
        assert_eq!(row, 5.0);
        let one = pairwise_l2(array![[1.0, 2.0]].view());
        assert_eq!(one, array![[0.0]]);
        assert_eq!(median_pairwise(Array2::zeros((3, 3)).view()), 1.0);
        let mut tiny = Array2::zeros((3, 3));
        for i in 0..3 {
            for j in (i + 1)..3 {
                tiny[[i, j]] = 1e-12;
                tiny[[j, i]] = 1e-12;
            }
        }
        assert_eq!(median_pairwise(tiny.view()), 1e-9);
        let mut mixed = Array2::zeros((3, 3));
        mixed[[0, 1]] = f64::NAN;
        mixed[[1, 0]] = f64::NAN;
        mixed[[0, 2]] = 2.0;
        mixed[[2, 0]] = 2.0;
        mixed[[1, 2]] = f64::INFINITY;
        mixed[[2, 1]] = f64::INFINITY;
        assert_eq!(median_pairwise(mixed.view()), 2.0);
    }

    #[test]
    fn fit_refuses_a_short_or_non_square_input() {
        assert!(
            SketchMap2d::fit(array![[0.0, 0.0], [1.0, 0.0]].view(), 1, 0.05, EXPONENTS).is_none()
        );
        assert!(
            SketchMap2d::fit(Array2::<f64>::zeros((3, 0)).view(), 1, 0.05, EXPONENTS).is_none()
        );
        assert!(
            SketchMap2d::fit_from_distances(Array2::zeros((3, 2)).view(), 1, 0.05, 1.0, EXPONENTS)
                .is_none()
        );
        assert!(
            SketchMap2d::fit_from_distances(Array2::zeros((2, 2)).view(), 1, 0.05, 1.0, EXPONENTS)
                .is_none()
        );
        mds_refuses_fewer_than_two_points(Array2::zeros((1, 1)).view());
    }

    #[test]
    fn a_given_sigma_and_a_non_positive_step_are_honoured() {
        let points = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 2.0]];
        let distances = pairwise_l2(points.view());
        let held =
            SketchMap2d::fit_from_distances(distances.view(), 0, 1e-12, 1.25, EXPONENTS).unwrap();
        assert_eq!(held.sigma_high, 1.25);
        let from_median =
            SketchMap2d::fit_from_distances(distances.view(), 0, 0.05, f64::NAN, EXPONENTS)
                .unwrap();
        assert_eq!(from_median.sigma_high, median_pairwise(distances.view()));
        assert_eq!(held.sigma_low, 1.25);
        let negative =
            SketchMap2d::fit_from_distances(distances.view(), 1, -5.0, 1.0, EXPONENTS).unwrap();
        let floor =
            SketchMap2d::fit_from_distances(distances.view(), 1, 1e-8, 1.0, EXPONENTS).unwrap();
        assert_eq!(negative.embedded, floor.embedded);
        let once = held.project_from_distances(distances.row(0), 0);
        let also = held.project_from_distances(distances.row(0), 1);
        assert_eq!(once, also);
    }

    #[test]
    fn novelty_is_the_distance_over_the_median_spacing() {
        let mut map = SketchMap2d {
            embedded: array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            sigma_high: 1.0,
            sigma_low: 1.0,
            a_high: 2.0,
            b_high: 2.0,
            a_low: 2.0,
            b_low: 2.0,
        };
        let near = map.novelty(array![0.0, 0.0].view());
        assert_eq!(near, 0.0);
        let far = map.novelty(array![10.0, 0.0].view());
        assert_eq!(far, 9.0);
        map.embedded = Array2::zeros((0, 2));
        assert!(map.novelty(array![0.0, 0.0].view()).is_infinite());
        map.embedded = array![[0.0, 0.0]];
        assert!(map.novelty(array![3.0, 4.0].view()).is_infinite());
        map.embedded = array![[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]];
        assert!(map.novelty(array![5.0, 0.0].view()).is_infinite());
    }

    #[test]
    fn farthest_points_on_an_empty_or_tied_matrix() {
        assert!(
            farthest_point_landmarks_from_distances(Array2::zeros((0, 0)).view(), 3).is_empty()
        );
        assert!(
            farthest_point_landmarks_from_distances(Array2::zeros((4, 4)).view(), 0).is_empty()
        );
        assert_eq!(
            farthest_point_landmarks_from_distances(Array2::zeros((4, 4)).view(), 2),
            vec![0, 1]
        );
        let picks = farthest_point_landmarks_from_distances(Array2::eye(3).view(), 10);
        assert_eq!(picks.len(), 3);
        assert_eq!(picks[0], 0);
    }

    #[test]
    fn switch_and_its_derivative_reject_non_positive_parameters() {
        for (r, sigma, a, b) in [
            (f64::NAN, 1.0, 1.0, 1.0),
            (1.0, f64::INFINITY, 1.0, 1.0),
            (1.0, 0.0, 1.0, 1.0),
            (1.0, -1.0, 1.0, 1.0),
            (1.0, 1.0, 0.0, 1.0),
            (1.0, 1.0, 1.0, -2.0),
        ] {
            assert_eq!(sigmoid_switch(r, sigma, a, b), 0.0, "{r},{sigma},{a},{b}");
        }
        assert_eq!(sigmoid_switch(-0.5, 1.0, 2.0, 2.0), 0.0);
        assert_eq!(super::sigmoid_switch_deriv(0.0, 1.0, 2.0, 2.0), 0.0);
        assert_eq!(super::sigmoid_switch_deriv(-1.0, 1.0, 2.0, 2.0), 0.0);
        assert_eq!(super::sigmoid_switch_deriv(1.0, 0.0, 2.0, 2.0), 0.0);
        assert_eq!(super::sigmoid_switch_deriv(1.0, -3.0, 2.0, 2.0), 0.0);
        let positive = super::sigmoid_switch_deriv(1.0, 1.0, 2.0, 2.0);
        // c = 2^{2/2} - 1 = 1, term = 2, derivative = 2 * 2^{-2} = 1/2.
        assert_eq!(positive, 0.5);
        assert!(positive.is_finite(), "{positive}");
        assert!(positive > 0.0, "{positive}");
    }

    #[test]
    fn median_sigma_skips_non_positive_entries_and_defaults_when_none_remain() {
        let mixed = array![[0.0, f64::NAN, -1.0], [2.0, 0.0, 0.0], [4.0, 0.5, 0.0]];
        let d = pairwise_l2(mixed.view());
        // One off-diagonal of the distance matrix is replaced below; the
        // median helper must ignore a non-finite or non-positive entry.
        let mut bad = d.clone();
        bad[[0, 1]] = f64::NAN;
        bad[[1, 0]] = -1.0;
        let med = median_pairwise(bad.view());
        // Upper triangle keeps only the (1, 2) distance, sqrt(2^2 + 0.5^2).
        assert_eq!(med.to_bits(), (4.25_f64).sqrt().to_bits());
        assert!(med.is_finite(), "{med}");
        assert!(med > 0.0, "{med}");

        let zeros = Array2::<f64>::zeros((3, 3));
        assert_eq!(median_pairwise(zeros.view()), 1.0);
        assert_eq!(median_pairwise(Array2::<f64>::zeros((1, 1)).view()), 1.0);
    }

    #[test]
    fn fit_uses_a_positive_sigma_and_refuses_a_short_or_non_square_matrix() {
        let d = pairwise_l2(array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 2.0]].view());
        let sm = SketchMap2d::fit_from_distances(d.view(), 2, 0.05, 1.7, EXPONENTS).unwrap();
        assert_eq!(sm.sigma_high, 1.7);
        assert_eq!(sm.sigma_low, 1.7);

        let short = array![[0.0, 0.0], [1.0, 0.0]];
        assert!(SketchMap2d::fit(short.view(), 1, 0.05, EXPONENTS).is_none());
        assert!(SketchMap2d::fit_from_distances(short.view(), 1, 0.05, 1.0, EXPONENTS).is_none());
        let wide = Array2::<f64>::zeros((4, 3));
        assert!(SketchMap2d::fit_from_distances(wide.view(), 1, 0.05, 1.0, EXPONENTS).is_none());
        let no_columns = Array2::<f64>::zeros((4, 0));
        assert!(SketchMap2d::fit(no_columns.view(), 1, 0.05, EXPONENTS).is_none());
        mds_refuses_fewer_than_two_points(array![[0.0]].view());
    }

    #[test]
    fn novelty_is_infinite_for_an_empty_map_and_for_coincident_landmarks() {
        let empty = SketchMap2d {
            embedded: Array2::<f64>::zeros((0, 2)),
            sigma_high: 1.0,
            sigma_low: 1.0,
            a_high: 2.0,
            b_high: 2.0,
            a_low: 2.0,
            b_low: 2.0,
        };
        assert_eq!(empty.novelty(array![0.0, 0.0].view()), f64::INFINITY);

        let mut sm = SketchMap2d::fit(
            array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]].view(),
            1,
            0.05,
            EXPONENTS,
        )
        .unwrap();
        sm.embedded[[1, 0]] = sm.embedded[[0, 0]];
        sm.embedded[[1, 1]] = sm.embedded[[0, 1]];
        sm.embedded[[2, 0]] = sm.embedded[[0, 0]];
        sm.embedded[[2, 1]] = sm.embedded[[0, 1]];
        assert_eq!(sm.novelty(array![0.0, 0.0].view()), f64::INFINITY);

        // One landmark sits on another, so a nearest-neighbour distance is
        // zero and is dropped; the remaining spacing is 1 and novelty is
        // the distance to the nearer of the two sites.
        sm.embedded[[2, 0]] = sm.embedded[[0, 0]] + 1.0;
        sm.embedded[[2, 1]] = sm.embedded[[0, 1]];
        let mixed = sm.novelty(array![3.0, 4.0].view());
        let x0 = sm.embedded[[0, 0]];
        let y0 = sm.embedded[[0, 1]];
        let to_pair = (3.0 - x0).hypot(4.0 - y0);
        let to_offset = (2.0 - x0).hypot(4.0 - y0);
        let expected = to_pair.min(to_offset);
        assert!((mixed - expected).abs() <= 1e-12 * expected.max(1.0));
        assert!(mixed.is_finite(), "{mixed}");
        assert!(mixed > 0.0, "{mixed}");
    }

    #[test]
    fn farthest_point_sampling_rejects_an_empty_request() {
        let d = pairwise_l2(array![[0.0], [1.0], [3.0]].view());
        assert!(farthest_point_landmarks_from_distances(d.view(), 0).is_empty());
        assert!(
            farthest_point_landmarks_from_distances(Array2::<f64>::zeros((0, 0)).view(), 3)
                .is_empty()
        );
        let one = farthest_point_landmarks_from_distances(d.view(), 1);
        assert_eq!(one, vec![0]);
    }

    #[test]
    fn a_non_finite_sigma_selects_the_median_scale() {
        let d = pairwise_l2(array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]].view());
        let median = SketchMap2d::fit_from_distances(d.view(), 1, 0.05, 0.0, EXPONENTS).unwrap();
        // Distances are 1, 1, and sqrt(2). The upper median is the middle 1.
        assert_eq!(median.sigma_high, 1.0);
        assert!(median.sigma_high.is_finite(), "{}", median.sigma_high);
        assert!(median.sigma_high > 0.0, "{}", median.sigma_high);
        for sigma in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let fit = SketchMap2d::fit_from_distances(d.view(), 1, 0.05, sigma, EXPONENTS).unwrap();
            assert_eq!(fit.sigma_high, median.sigma_high, "{sigma}");
            assert_eq!(fit.embedded, median.embedded);
        }
    }

    #[test]
    fn a_single_landmark_has_no_finite_neighbour_spacing() {
        let one = SketchMap2d {
            embedded: array![[0.0, 0.0]],
            sigma_high: 1.0,
            sigma_low: 1.0,
            a_high: 2.0,
            b_high: 2.0,
            a_low: 2.0,
            b_low: 2.0,
        };
        assert_eq!(one.novelty(array![1.0, 0.0].view()), f64::INFINITY);

        let mut broken = one;
        broken.embedded = array![[f64::NAN, 0.0], [1.0, 0.0]];
        assert_eq!(broken.novelty(array![0.0, 0.0].view()), f64::INFINITY);
    }

    /// Five-point cloud fitted with 200 steps, `lr = 0.05` and the median
    /// `sigma`. Each landmark is then projected for 30 steps.
    ///
    /// Golden values were generated by this module in amsel, at amsel develop
    /// `9e674d231597870e1780abd4316cec28f0de6268`, before it moved here.
    fn five_point_cloud() -> Array2<f64> {
        array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [3.0, 3.0], [3.1, 2.9],]
    }

    fn fitted_five_point_map() -> (SketchMap2d, Array2<f64>) {
        let points = five_point_cloud();
        let distances = pairwise_l2(points.view());
        let map = SketchMap2d::fit(points.view(), 200, 0.05, EXPONENTS).expect("fit");
        (map, distances)
    }

    #[test]
    fn initial_map_preserves_the_three_switched_sides_of_an_equilateral_triangle() {
        let d = array![[0., 1., 1.], [1., 0., 1.], [1., 1., 0.]];
        let map = SketchMap2d::fit_from_distances(d.view(), 0, 0.05, 1., EXPONENTS).unwrap();
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            let side = embedded_pair_distance(&map.embedded, i, j);
            assert!((side - 0.5).abs() < 1e-12, "side {i} to {j} is {side}");
        }
    }

    fn embedded_pair_distance(embedded: &Array2<f64>, i: usize, j: usize) -> f64 {
        let dx = embedded[[i, 0]] - embedded[[j, 0]];
        let dy = embedded[[i, 1]] - embedded[[j, 1]];
        (dx * dx + dy * dy).sqrt()
    }

    /// Upper triangle `(i, j)` with `i < j`, row-major, of the embedded map.
    fn develop_embedded_pairwise() -> [f64; 10] {
        [
            5.129_183_357_225_466e-1,
            4.8582023561878207e-1,
            3.9150629755800868e0,
            3.917_443_237_621_537,
            2.7098100103764487e-2,
            3.4021446398575406e0,
            3.4045249018989905e0,
            3.429_242_739_961_305,
            3.431_623_002_002_755,
            2.380_262_041_449_885e-3,
        ]
    }

    #[test]
    fn fixture_embedded_pairwise_distances_match_develop() {
        let (map, _) = fitted_five_point_map();
        let mut k = 0;
        for i in 0..5 {
            for j in (i + 1)..5 {
                let got = embedded_pair_distance(&map.embedded, i, j);
                let want = develop_embedded_pairwise()[k];
                assert!(
                    (got - want).abs() <= 1e-10,
                    "pair {i},{j}: got {got:.16e} want {want:.16e}"
                );
                k += 1;
            }
        }
    }

    /// Landmark `i` is the projection of that landmark's high-D distance row.
    /// Landmark 0 is `5.2847141863637006`.
    fn develop_landmark_novelty() -> [f64; 5] {
        [
            5.284_714_186_363_701,
            1.6586087964884069e0,
            2.855_016_117_609_221,
            4.992_891_970_908_226,
            5.0939183704134114e0,
        ]
    }

    #[test]
    fn fixture_landmark_novelty_matches_develop() {
        let (map, distances) = fitted_five_point_map();
        for i in 0..5 {
            let projected = map.project_from_distances(distances.row(i), 30);
            let got = map.novelty(projected.view());
            let want = develop_landmark_novelty()[i];
            assert!(
                (got - want).abs() <= 1e-10,
                "landmark {i}: got {got:.16e} want {want:.16e}"
            );
        }
    }

    #[test]
    fn conjugate_gradient_is_not_the_default_embedding() {
        let points = five_point_cloud();
        let distances = pairwise_l2(points.view());
        let fixed = SketchMap2d::fit(points.view(), 200, 0.05, EXPONENTS).unwrap();
        let cg = SketchMap2d::fit_from_distances_with(
            distances.view(),
            200,
            0.05,
            0.0,
            EXPONENTS,
            SketchMapMinimizer::ConjugateGradient,
        )
        .expect("conjugate gradient");
        let mut max_gap = 0.0_f64;
        for i in 0..5 {
            for j in (i + 1)..5 {
                let gap = (embedded_pair_distance(&fixed.embedded, i, j)
                    - embedded_pair_distance(&cg.embedded, i, j))
                .abs();
                max_gap = max_gap.max(gap);
            }
        }
        assert!(
            max_gap > 1e-3,
            "opt-in conjugate gradient matched the default map, gap={max_gap}"
        );
        assert_eq!(SketchMapMinimizer::default(), SketchMapMinimizer::FixedStep);
    }

    #[test]
    fn default_fit_keeps_a_leading_exponent_below_one() {
        let points = five_point_cloud();
        let exponents = SketchMapExponents {
            a_high: 0.5,
            ..EXPONENTS
        };
        assert!(SketchMap2d::fit(points.view(), 2, 0.05, exponents).is_some());
        assert!(
            SketchMap2d::fit_from_distances_with(
                pairwise_l2(points.view()).view(),
                2,
                0.05,
                0.0,
                exponents,
                SketchMapMinimizer::ConjugateGradient,
            )
            .is_none()
        );
    }
}

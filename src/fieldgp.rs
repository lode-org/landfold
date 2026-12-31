//! MAP inverse-multiquadric GP of a readable field on the χ plane.
//!
//! MethodsX (Goswami, *MethodsX* 2026, 10.1016/j.mex.2026.103851): the
//! field is not occupancy invert. On a landfold map it is the basin
//! coordinate `ξ = d(x,a)/(d(x,a)+d(x,b))` of the high-D descriptors.
//! Hyperparameters are type-II maximum a posteriori under a Gaussian
//! prior on `log ℓ`, the same MAP-NLL path as ChemGP (`train.rs`).
//! Posterior variance is the reliability.

use ndarray::{Array1, ArrayView1, ArrayView2};

use rgsafemath_core::{
    SpdFactor, SpdFactorError, StorageOrder, Sum2, dot2, exp_certified, hypot_certified,
    ln_certified,
};

use crate::error::{LandfoldError, Result};
use crate::metric::stable_euclid;

/// Inverse multiquadric: `k = σ_f² / sqrt(1 + r²/ℓ²)`.
pub fn imq(r2: f64, sigma_f2: f64, ell2: f64) -> f64 {
    sigma_f2 / (1.0 + r2 / ell2).sqrt()
}

pub fn basin_coordinate(
    descriptors: ArrayView2<f64>,
    ref_a: ArrayView1<f64>,
    ref_b: ArrayView1<f64>,
) -> Result<Array1<f64>> {
    let n = descriptors.nrows();
    let d = descriptors.ncols();
    if n == 0 {
        return Err(LandfoldError::Empty);
    }
    if ref_a.len() != d || ref_b.len() != d {
        return Err(LandfoldError::Shape(
            "basin refs must match descriptor dimension",
        ));
    }
    if ref_a == ref_b {
        return Err(LandfoldError::Msg("basin refs must differ".into()));
    }
    if descriptors
        .iter()
        .chain(ref_a)
        .chain(ref_b)
        .any(|x| !x.is_finite())
    {
        return Err(LandfoldError::Msg("basin inputs must be finite".into()));
    }
    let mut xi = Array1::<f64>::zeros(n);
    for (value, row) in xi.iter_mut().zip(descriptors.rows()) {
        let mut da = stable_euclid(row.iter(), ref_a.iter());
        let mut db = stable_euclid(row.iter(), ref_b.iter());
        // The displacement itself may overflow for opposite finite endpoints.
        // Scale both distances by the same factor to preserve their ratio.
        if !da.is_finite() || !db.is_finite() {
            let scale = row
                .iter()
                .chain(ref_a)
                .chain(ref_b)
                .fold(0.0_f64, |m, x| m.max(x.abs()));
            let scaled = |r: ArrayView1<f64>| {
                let delta: Vec<_> = row
                    .iter()
                    .zip(r)
                    .map(|(&x, &y)| x / scale - y / scale)
                    .collect();
                rgsafemath_core::blue_norm2(&delta)
            };
            da = scaled(ref_a);
            db = scaled(ref_b);
        }
        let scale = da.max(db);
        *value = (da / scale) / (da / scale + db / scale);
    }
    Ok(xi)
}

#[derive(Clone, Debug)]
pub struct FieldGp {
    pub sigma_f2: f64,
    pub ell: f64,
    pub noise: f64,
    pub nll: f64,
}

#[derive(Clone, Debug)]
pub struct FieldPredict {
    pub mean: Array1<f64>,
    pub var: Array1<f64>,
}

/// Factor of the covariance `σ_f² / sqrt(1 + (r / ℓ)²) + σ_n² δ_ij` of the rows of `x`.
fn covariance_factor(x: ArrayView2<f64>, sigma_f2: f64, ell: f64, noise: f64) -> Result<SpdFactor> {
    let n = x.nrows();
    if !(ell > 0.0
        && ell.is_finite()
        && sigma_f2 > 0.0
        && sigma_f2.is_finite()
        && noise >= 0.0
        && noise.is_finite())
        || x.iter().any(|v| !v.is_finite())
    {
        return Err(LandfoldError::Msg(
            "invalid IMQ kernel parameters or inputs".into(),
        ));
    }
    let mut k = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let radius = stable_euclid(x.row(i).iter(), x.row(j).iter());
            let mut kij = sigma_f2 / hypot_certified(radius / ell, 1.0);
            if i == j {
                kij += noise;
            }
            if !kij.is_finite() {
                return Err(LandfoldError::Msg("IMQ kernel is not finite".into()));
            }
            k[i * n + j] = kij;
            k[j * n + i] = kij;
        }
    }
    SpdFactor::factor(k, n, StorageOrder::RowMajor).map_err(not_definite)
}

fn not_definite(error: SpdFactorError) -> LandfoldError {
    LandfoldError::Msg(format!("IMQ covariance is not positive definite: {error}"))
}

fn nll_of(
    x: ArrayView2<f64>,
    y: ArrayView1<f64>,
    sigma_f2: f64,
    ell: f64,
    noise: f64,
) -> Result<f64> {
    let n = x.nrows();
    let factor = covariance_factor(x, sigma_f2, ell, noise)?;
    let values = y.to_vec();
    let mut alpha = values.clone();
    factor
        .solve(&mut alpha, 1, StorageOrder::RowMajor)
        .map_err(not_definite)?;
    let quad = dot2(&values, &alpha);
    Ok(0.5 * quad
        + 0.5 * factor.log_det()
        + 0.5 * (n as f64) * ln_certified(2.0 * std::f64::consts::PI))
}

/// Type-II MAP: grid on `log ℓ` with a Gaussian prior, `σ_f² = Var(y)`,
/// `σ_n² = 10⁻³ Var(y)`. ChemGP keeps noise fixed and MAP-fits the
/// lengthscale the same way.
pub fn fit_imq_map(x: ArrayView2<f64>, y: ArrayView1<f64>) -> Result<FieldGp> {
    let n = x.nrows();
    if n == 0 || n != y.len() {
        return Err(LandfoldError::Shape("field GP x/y row counts differ"));
    }
    if x.ncols() == 0 {
        return Err(LandfoldError::Shape("field GP needs positive dimension"));
    }
    let mut sum = Sum2::new();
    for &value in y {
        sum.add(value);
    }
    let mean = sum.value() / n as f64;
    let mut spread = Sum2::new();
    for &v in y {
        let e = v - mean;
        spread.add_prod(e, e);
    }
    let var = spread.value() / n as f64;
    if !(var > 0.0 && var.is_finite()) {
        return Err(LandfoldError::Msg(
            "field is constant or its variance is not finite".into(),
        ));
    }
    let sigma_f2 = var;
    let noise = 1e-3 * var;
    let mut span: f64 = 0.0;
    for h in 0..x.ncols() {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for i in 0..n {
            lo = lo.min(x[(i, h)]);
            hi = hi.max(x[(i, h)]);
        }
        span = span.max(hi - lo);
    }
    if !(span > 0.0) {
        return Err(LandfoldError::Msg("field GP inputs are coincident".into()));
    }
    let mu = ln_certified(span) - 1.0;
    let tau = 1.0;
    let mut best = FieldGp {
        sigma_f2,
        ell: span,
        noise,
        nll: f64::INFINITY,
    };
    for k in 0..25 {
        let log_ell = mu - 2.0 + 4.0 * (k as f64) / 24.0;
        let ell = exp_certified(log_ell);
        let nll = nll_of(x, y, sigma_f2, ell, noise)?;
        let map = nll + 0.5 * ((log_ell - mu) / tau).powi(2);
        if map < best.nll {
            best = FieldGp {
                sigma_f2,
                ell,
                noise,
                nll: map,
            };
        }
    }
    if !best.nll.is_finite() {
        return Err(LandfoldError::Msg("IMQ MAP nll is not finite".into()));
    }
    Ok(best)
}

pub fn predict_imq(
    model: &FieldGp,
    x_train: ArrayView2<f64>,
    y: ArrayView1<f64>,
    x_star: ArrayView2<f64>,
) -> Result<FieldPredict> {
    if x_train.nrows() != y.len() || x_train.ncols() != x_star.ncols() {
        return Err(LandfoldError::Shape("field GP predict shape"));
    }
    let n = x_train.nrows();
    let m = x_star.nrows();
    let factor = covariance_factor(x_train, model.sigma_f2, model.ell, model.noise)?;
    let mut alpha = y.to_vec();
    factor
        .solve(&mut alpha, 1, StorageOrder::RowMajor)
        .map_err(not_definite)?;
    if x_star.iter().any(|x| !x.is_finite()) {
        return Err(LandfoldError::Msg("IMQ queries must be finite".into()));
    }
    let mut ks = vec![0.0; n];
    let mut mean = Array1::<f64>::zeros(m);
    let mut var = Array1::<f64>::zeros(m);
    for s in 0..m {
        for i in 0..n {
            let radius = stable_euclid(x_train.row(i).iter(), x_star.row(s).iter());
            ks[i] = model.sigma_f2 / hypot_certified(radius / model.ell, 1.0);
        }
        mean[s] = dot2(&ks, &alpha);
        let mut v = ks.clone();
        factor
            .solve(&mut v, 1, StorageOrder::RowMajor)
            .map_err(not_definite)?;
        // Include the diagonal in the same accumulation as the products.
        // Near a training site almost all of the prior variance cancels.
        let mut variance = Sum2::new();
        variance.add(model.sigma_f2);
        for (&ki, &vi) in ks.iter().zip(v.iter()) {
            variance.add_prod(-ki, vi);
        }
        let posterior = variance.value();
        if !mean[s].is_finite() || !posterior.is_finite() {
            return Err(LandfoldError::Msg("IMQ prediction is not finite".into()));
        }
        var[s] = posterior.max(0.0);
    }
    Ok(FieldPredict { mean, var })
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn basin_ends() {
        let desc = array![[0.0, 0.0], [1.0, 0.0], [0.5, 0.0]];
        let xi = basin_coordinate(
            desc.view(),
            array![0.0, 0.0].view(),
            array![1.0, 0.0].view(),
        )
        .unwrap();
        assert!((xi[0] - 0.0).abs() < 1e-12);
        assert!((xi[1] - 1.0).abs() < 1e-12);
        assert!((xi[2] - 0.5).abs() < 1e-12);
    }

    /// `[[a, b], [b, a]]` has the eigenvalues `a + b` on `(1, 1)` and `a - b`
    /// on `(1, -1)`, so its negative log likelihood has a closed form.
    #[test]
    fn the_likelihood_of_two_points_matches_its_closed_form() {
        let (sigma_f2, ell, noise) = (1.5, 0.7, 1.0e-3);
        let x = array![[0.0, 0.0], [0.6, 0.8]];
        let (y0, y1) = (0.2, -0.4);
        let a = sigma_f2 + noise;
        let b = sigma_f2 / (1.0_f64 + 1.0 / (ell * ell)).sqrt();
        let quad = 0.5 * ((y0 + y1) * (y0 + y1) / (a + b) + (y0 - y1) * (y0 - y1) / (a - b));
        let exact = 0.5 * quad + 0.5 * ((a + b) * (a - b)).ln() + (2.0 * std::f64::consts::PI).ln();
        let nll = nll_of(x.view(), array![y0, y1].view(), sigma_f2, ell, noise).expect("nll");
        assert!((nll - exact).abs() < 1.0e-13, "{nll} against {exact}");
    }

    /// Two equal points without noise have a singular covariance.
    #[test]
    fn a_singular_covariance_is_refused() {
        let x = array![[0.3, 0.1], [0.3, 0.1]];
        let error = nll_of(x.view(), array![1.0, 1.0].view(), 1.0, 1.0, 0.0).unwrap_err();
        assert!(
            error.to_string().contains("not positive definite"),
            "{error}"
        );
    }

    #[test]
    fn imq_interpolates_two_wells() {
        let x = array![[0.0, 0.0], [2.0, 0.0]];
        let y = array![0.0, 1.0];
        let gp = fit_imq_map(x.view(), y.view()).unwrap();
        let pred = predict_imq(&gp, x.view(), y.view(), x.view()).unwrap();
        assert!((pred.mean[0] - 0.0).abs() < 0.05);
        assert!((pred.mean[1] - 1.0).abs() < 0.05);
        assert!(pred.var[0] < 0.05);
    }
}

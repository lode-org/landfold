//! χ as an eindir `Objective` + `Gradient`.
//!
//! The kernel stays in [`crate::stress::Stress`]. This type is the typed
//! `S -> R` handle that eindir consumers (and the minimizers of rgmin)
//! already know how to take. Solvers must not grow a second oracle shape.

use eindir_core::{Bounds, DifferentiableObjective, Gradient, Objective};
use ndarray::{Array1, ArrayView1};

use crate::error::{LandfoldError, Result};
use crate::stress::{Stress, StressEval};

/// Wide box used when χ is treated as unconstrained.
pub const UNBOUNDED: f64 = 1e12;

/// Packed low-D χ: dimension `n * d`, analytic ∇χ from [`Stress::eval`].
pub struct ChiObjective<'a> {
    stress: &'a Stress,
    d: usize,
    dim: usize,
    bounds: Bounds<f64>,
}

impl<'a> ChiObjective<'a> {
    /// Unconstrained χ on packed coordinates of length `stress.n * d`.
    ///
    /// # Panics
    ///
    /// Panics where [`ChiObjective::try_new`] returns an error.
    pub fn new(stress: &'a Stress, d: usize) -> Self {
        Self::try_new(stress, d)
            .unwrap_or_else(|error| panic!("no objective with d = {d} coordinates: {error}"))
    }

    /// Unconstrained χ on packed coordinates of length `stress.n * d`.
    ///
    /// # Errors
    ///
    /// Returns an error when `d` is zero and when `stress.n * d` overflows.
    pub fn try_new(stress: &'a Stress, d: usize) -> Result<Self> {
        Self::with_box(stress, d, -UNBOUNDED, UNBOUNDED)
    }

    /// Axis-aligned box on every packed coordinate (HiGHS-style clip).
    pub fn with_box(stress: &'a Stress, d: usize, lo: f64, hi: f64) -> Result<Self> {
        if d == 0 {
            return Err(LandfoldError::LowDim {
                low: 0,
                high: stress.n,
            });
        }
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(LandfoldError::Msg(
                "objective bounds must be finite with lo <= hi".into(),
            ));
        }
        let dim = stress.n.checked_mul(d).ok_or_else(|| {
            LandfoldError::Msg("objective coordinate dimension product overflowed".into())
        })?;
        Ok(Self {
            stress,
            d,
            dim,
            bounds: Bounds::new(Array1::from_elem(dim, lo), Array1::from_elem(dim, hi), 0.0),
        })
    }

    /// Embedding dimension baked into this objective.
    pub fn embedding_dim(&self) -> usize {
        self.d
    }

    /// Fused χ and ∇χ. Prefer this over separate `eval` + `grad`.
    pub fn eval_full(&self, x: ArrayView1<f64>) -> StressEval {
        self.stress.eval_for_optimizer(x, self.d)
    }
}

impl Objective<f64> for ChiObjective<'_> {
    fn dim(&self) -> usize {
        self.dim
    }

    fn bounds(&self) -> &Bounds<f64> {
        &self.bounds
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        self.eval_full(x).value
    }
}

impl Gradient<f64> for ChiObjective<'_> {
    fn dim(&self) -> usize {
        self.dim
    }

    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        self.eval_full(x).grad
    }
}

impl DifferentiableObjective<f64> for ChiObjective<'_> {
    fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        let ev = self.eval_full(x);
        (ev.value, ev.grad)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pairwise::pairwise_euclid;
    use crate::transfer::Transfer;
    use approx::assert_relative_eq;
    use ndarray::{Array, array};

    fn toy() -> (Stress, Array1<f64>) {
        let pts = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let hd = pairwise_euclid(pts.view()).unwrap();
        let fhd = hd.clone();
        let s = Stress::new(hd, fhd, Transfer::identity(), 0.0, None, None).unwrap();
        let coords = Array::from_iter(pts.iter().copied());
        (s, coords)
    }

    #[test]
    fn try_new_refuses_the_dimensions_that_new_panics_on() {
        let (s, _) = toy();
        assert!(ChiObjective::try_new(&s, 0).is_err());
        assert!(ChiObjective::try_new(&s, usize::MAX).is_err());
        assert_eq!(Objective::dim(&ChiObjective::try_new(&s, 2).unwrap()), 6);
    }

    #[test]
    #[should_panic(expected = "d = 0")]
    fn new_names_the_dimension_that_it_refuses() {
        ChiObjective::new(&toy().0, 0);
    }

    #[test]
    fn fused_matches_stress_eval() {
        let (s, coords) = toy();
        let obj = ChiObjective::new(&s, 2);
        assert_eq!(Objective::dim(&obj), 6);
        let ev = s.eval(coords.view(), 2);
        let (v, g) = obj.value_and_gradient(coords.view());
        assert_relative_eq!(v, ev.value, epsilon = 1e-14);
        for k in 0..6 {
            assert_relative_eq!(g[k], ev.grad[k], epsilon = 1e-14);
        }
    }

    #[test]
    fn rejects_invalid_bounds_without_panicking() {
        let (s, _) = toy();
        assert!(ChiObjective::with_box(&s, 0, -1.0, 1.0).is_err());
        assert!(ChiObjective::with_box(&s, 2, 1.0, -1.0).is_err());
        assert!(ChiObjective::with_box(&s, 2, f64::NAN, 1.0).is_err());
        assert!(ChiObjective::with_box(&s, 2, -1.0, f64::INFINITY).is_err());
        assert!(ChiObjective::with_box(&s, usize::MAX, -1.0, 1.0).is_err());
    }

    #[test]
    fn lbfgs_uses_the_same_chi_objective() {
        let (s, coords) = toy();
        let obj = ChiObjective::new(&s, 2);
        let mut start = coords.clone();
        start[0] += 0.3;
        let report = rgmin::minimize_method(
            &obj,
            start,
            &rgmin::Control::default()
                .with_maxiter(80)
                .with_gtol(1e-10)
                .with_istep(0.1)
                .with_maxmove(f64::INFINITY),
            rgmin::Method::lbfgs(),
            rgmin::LineSearch::brent(40, 1e-12),
        )
        .unwrap();
        assert!(
            report.value < 1e-10,
            "L-BFGS chi {} (same ChiObjective, no rewrite)",
            report.value
        );
    }

    #[test]
    fn box_bounds_clip_domain() {
        let (s, _) = toy();
        let obj = ChiObjective::with_box(&s, 2, -0.3, 0.3).unwrap();
        let x = array![0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert!(obj.bounds().contains(x.view()));
        let out = array![1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert!(!obj.bounds().contains(out.view()));
        let clipped = obj.bounds().clip(out.view());
        assert_relative_eq!(clipped[0], 0.3, epsilon = 1e-15);
    }

    #[test]
    fn optimizer_objective_stays_finite_on_transfer_overflow() {
        let (mut stress, _) = toy();
        stress.tfun_ld = Transfer::xsigmoid(1.0, 8.0, 1.0).unwrap();
        let obj = ChiObjective::new(&stress, 2);
        let x = array![0.0, 0.0, 1.0e154, 0.0, 0.0, 0.0];
        let (value, grad) = obj.value_and_gradient(x.view());
        assert!(value.is_finite());
        assert!(grad.iter().all(|&component| component.is_finite()));
        assert!(value > 1.0e100);
    }
}

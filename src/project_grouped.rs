//! Exact ordered positive-score prefix screening and shared grid geometry for
//! batched 2D out-of-sample projection.
//!
//! For any fixed query, the 2D coarse and fine grid sites are evaluated in the
//! exact same landmark-then-grid order as [`crate::project::project_report`].
//! Because each partial prefix of the weighted nonnegative stress sum divided
//! by the positive finite total weight `tw` is monotonically non-decreasing in
//! IEEE-754 binary64 round-to-nearest-even arithmetic, any finite prefix whose
//! quotient already satisfies `prefix / tw >= best_f` (equivalently
//! `prefix >= division_cutoff_ge(best_f, tw)`) can never strictly beat
//! `best_f < PENALTY`. Every prospective winner is confirmed through
//! [`crate::stress::query_chi`], preserving gradient-penalty and non-finite
//! semantics bit-for-bit.

use std::collections::BTreeMap;

use ndarray::{Array1, ArrayView1, ArrayView2};

use crate::cg::{CgOpts, try_minimize_oracle};
use crate::error::{LandfoldError, Result};
use crate::iter::Embedding;
use crate::metric::Metric;
use crate::project::{ProjOpts, ProjReport, project_report, scan_grid_2d};
use crate::stress::{query_chi, query_chi_checked};

const PENALTY: f64 = f64::MAX / 4.0;

struct Candidate {
    point: Array1<f64>,
    geometry: Vec<(f64, f64)>,
}

impl Candidate {
    fn new(emb: &Embedding, point: Array1<f64>) -> Result<Self> {
        let mut geometry = Vec::with_capacity(emb.low.nrows());
        for i in 0..emb.low.nrows() {
            let mut ld2 = 0.0;
            for h in 0..point.len() {
                let delta = emb.low[(i, h)] - point[h];
                ld2 += delta * delta;
            }
            let ld = ld2.sqrt();
            let (lfd, _) = emb.tfun_ld.try_fdf(ld)?;
            if !ld.is_finite() || !lfd.is_finite() {
                return Err(LandfoldError::Msg("nonfinite cached grid".into()));
            }
            geometry.push((ld, lfd));
        }
        Ok(Self { point, geometry })
    }
}

fn unpack_nonneg_f64(bits: u64) -> (u64, i32) {
    let field = (bits >> 52) as i32;
    let mant = bits & 0x000f_ffff_ffff_ffff;
    if field == 0 {
        (mant, -1074)
    } else {
        (mant | (1u64 << 52), field - 1023 - 52)
    }
}

fn ceil_unit(m: u128, shift: i32, strict: bool) -> u128 {
    if shift <= 0 {
        return (m << (-shift as u32)) + u128::from(strict);
    }
    if shift >= 128 {
        return 1;
    }
    let q = m >> shift;
    q + u128::from((m - (q << shift)) != 0 || strict)
}

/// Smallest nonnegative IEEE-754 binary64 value `x` satisfying `x / d >= b`
/// under round-to-nearest-even arithmetic, for finite `b >= 0.0` and `d > 0.0`.
///
/// Returns `f64::INFINITY` when no finite binary64 value reaches `b`, and
/// `f64::NAN` for invalid inputs.
pub fn division_cutoff_ge(b: f64, d: f64) -> f64 {
    if !(b.is_finite() && b >= 0.0 && d.is_finite() && d > 0.0) {
        return f64::NAN;
    }
    if b == 0.0 {
        return 0.0;
    }
    let u = b.to_bits();
    let (mb, eb) = unpack_nonneg_f64(u);
    let (mp, ep) = unpack_nonneg_f64(u - 1);
    let (md, ed) = unpack_nonneg_f64(d.to_bits());
    let e = eb.min(ep);
    let m = ((u128::from(mb) << (eb - e)) + (u128::from(mp) << (ep - e))) * u128::from(md);
    let exponent = e - 1 + ed;
    let mut q = exponent + 127 - (m.leading_zeros() as i32);
    let strict = (u & 1) != 0;
    if q > 1023 {
        return f64::INFINITY;
    }
    if q < -1022 {
        return f64::from_bits(ceil_unit(m, -1074 - exponent, strict) as u64);
    }
    let mut c = ceil_unit(m, q - 52 - exponent, strict);
    if c == (1u128 << 53) {
        q += 1;
        c >>= 1;
    }
    if q > 1023 {
        return f64::INFINITY;
    }
    f64::from_bits((((q + 1023) as u64) << 52) | ((c as u64) & 0x000f_ffff_ffff_ffff))
}

struct QueryJob {
    hd: Array1<f64>,
    fhd: Array1<f64>,
    nearest: f64,
    ni: usize,
    best_id: usize,
    best: Array1<f64>,
    best_f: f64,
    cutoff: f64,
    use_cutoff: bool,
}

impl QueryJob {
    #[inline]
    fn no_improve(&self, vv: f64, tw: f64) -> bool {
        if self.use_cutoff && !self.cutoff.is_nan() {
            vv >= self.cutoff
        } else {
            vv / tw >= self.best_f
        }
    }

    fn eval(&self, emb: &Embedding, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        query_chi(
            x,
            emb.low.view(),
            self.hd.view(),
            self.fhd.view(),
            &emb.tfun_ld,
            emb.imix,
            emb.weights.view(),
        )
    }

    fn consider(&mut self, emb: &Embedding, cand: &Candidate, id: usize, tw: f64) {
        let mut vv = 0.0;
        let omix = 1.0 - emb.imix;
        if self.best_f < PENALTY && tw > 0.0 && tw.is_finite() {
            for (i, &(ld, lfd)) in cand.geometry.iter().enumerate() {
                let diff = self.fhd[i] - lfd;
                let dd = self.hd[i] - ld;
                vv += (diff * diff * omix + emb.imix * dd * dd) * emb.weights[i];
                if vv.is_finite() && self.no_improve(vv, tw) {
                    return;
                }
            }
            if vv.is_finite() && self.no_improve(vv, tw) {
                return;
            }
        }
        // Confirm every prospective winner through the full checked objective,
        // preserving gradient-penalty and non-finite semantics.
        let f = self.eval(emb, cand.point.view()).0;
        if f < self.best_f {
            self.best_f = f;
            self.cutoff = if self.use_cutoff {
                division_cutoff_ge(f, tw)
            } else {
                f64::NAN
            };
            self.best_id = id;
            self.best = cand.point.clone();
        }
    }

    fn finish(mut self, emb: &Embedding, opts: &ProjOpts) -> Result<ProjReport> {
        if opts.cg_steps > 0 {
            let cgopts = CgOpts {
                maxiter: opts.cg_steps,
                ls_maxiter: 4,
                ls_tol: 1e-9,
                ..CgOpts::default()
            };
            let report = try_minimize_oracle(|x| self.eval(emb, x), self.best.view(), &cgopts)?;
            self.best = report.coords;
        }
        let (chi, _) = query_chi_checked(
            self.best.view(),
            emb.low.view(),
            self.hd.view(),
            self.fhd.view(),
            &emb.tfun_ld,
            emb.imix,
            emb.weights.view(),
        )?;
        Ok(ProjReport {
            coords: self.best,
            chi,
            nearest: self.nearest,
            nearest_idx: self.ni,
        })
    }
}

fn build_bank(emb: &Embedding, points: Vec<Array1<f64>>) -> Result<Vec<Candidate>> {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        points
            .into_par_iter()
            .map(|p| Candidate::new(emb, p))
            .collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        points.into_iter().map(|p| Candidate::new(emb, p)).collect()
    }
}

fn project_many_direct(
    emb: &Embedding,
    queries: ArrayView2<f64>,
    metric: &dyn Metric,
    opts: &ProjOpts,
) -> Result<Vec<ProjReport>> {
    let nq = queries.nrows();
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        (0..nq)
            .into_par_iter()
            .map(|i| project_report(emb, queries.row(i), metric, opts))
            .collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut out = Vec::with_capacity(nq);
        for i in 0..nq {
            out.push(project_report(emb, queries.row(i), metric, opts)?);
        }
        Ok(out)
    }
}

/// Batched 2D projection using shared coarse/fine grid geometry banks and exact
/// ordered positive-score prefix screening.
///
/// Falls back to direct per-query [`project_report`] when the projection
/// options or embedding dimension are outside the 2D standard grid regime or
/// when any cached grid point triggers a non-finite transfer evaluation.
/// Outputs are bit-for-bit identical to [`project_report`] on every query.
pub(crate) fn project_many_report_grouped_impl(
    emb: &Embedding,
    queries: ArrayView2<f64>,
    metric: &dyn Metric,
    opts: &ProjOpts,
    use_cutoff: bool,
) -> Result<Vec<ProjReport>> {
    let nq = queries.nrows();
    if nq == 0 {
        return Ok(Vec::new());
    }
    if nq < 2
        || emb.low.ncols() != 2
        || opts.grid_coarse < 2
        || opts.path_lambda > 0.0
        || opts.gtemp > 0.0
        || opts.similarity
    {
        return project_many_direct(emb, queries, metric, opts);
    }
    emb.validate_state()?;
    opts.validate()?;
    let n = emb.high.nrows();
    let d_hi = emb.high.ncols();
    if n == 0 {
        return Err(LandfoldError::Empty);
    }
    if queries.ncols() != d_hi {
        return Err(LandfoldError::MetricSize {
            left: queries.ncols(),
            right: d_hi,
        });
    }

    let mut points: Vec<Array1<f64>> = emb.low.rows().into_iter().map(|r| r.to_owned()).collect();
    scan_grid_2d(
        -opts.gridw,
        opts.gridw,
        -opts.gridw,
        opts.gridw,
        opts.grid_coarse,
        |p| points.push(p),
    );
    let Ok(coarse_bank) = build_bank(emb, points) else {
        return project_many_direct(emb, queries, metric, opts);
    };

    let mut tw = 0.0;
    for &w in &emb.weights {
        tw += w;
    }
    if tw <= 0.0 {
        tw = 1.0;
    }

    let run_coarse = |qi: usize| -> Result<std::result::Result<QueryJob, ProjReport>> {
        let q = queries.row(qi);
        let qs: Vec<f64> = q.iter().copied().collect();
        let mut hd = Array1::<f64>::zeros(n);
        let mut fhd = Array1::<f64>::zeros(n);
        let mut lm = vec![0.0; d_hi];
        let mut nearest = f64::INFINITY;
        let mut ni = 0usize;
        for i in 0..n {
            for (h, value) in lm.iter_mut().enumerate().take(d_hi) {
                *value = emb.high[(i, h)];
            }
            let d = metric.dist(&qs, &lm)?;
            if !d.is_finite() || d < 0.0 {
                return Err(LandfoldError::Msg(
                    "projection distances must be finite and nonnegative".into(),
                ));
            }
            hd[i] = d;
            if d < nearest {
                nearest = d;
                ni = i;
            }
        }
        for i in 0..n {
            fhd[i] = emb.tfun_hd.try_fdf(hd[i])?.0;
        }
        if nearest <= 1e-14 {
            return Ok(Err(project_report(emb, q, metric, opts)?));
        }
        let best = emb.low.row(ni).to_owned();
        let best_f = query_chi(
            best.view(),
            emb.low.view(),
            hd.view(),
            fhd.view(),
            &emb.tfun_ld,
            emb.imix,
            emb.weights.view(),
        )
        .0;
        let cutoff = if use_cutoff {
            division_cutoff_ge(best_f, tw)
        } else {
            f64::NAN
        };
        let mut job = QueryJob {
            hd,
            fhd,
            nearest,
            ni,
            best_id: ni,
            best,
            best_f,
            cutoff,
            use_cutoff,
        };
        for (i, cand) in coarse_bank.iter().enumerate() {
            if i != ni {
                job.consider(emb, cand, i, tw);
            }
        }
        Ok(Ok(job))
    };

    let prep: Vec<std::result::Result<QueryJob, ProjReport>> = {
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            (0..nq)
                .into_par_iter()
                .map(run_coarse)
                .collect::<Result<Vec<_>>>()?
        }
        #[cfg(not(feature = "parallel"))]
        {
            (0..nq).map(run_coarse).collect::<Result<Vec<_>>>()?
        }
    };

    let mut output: Vec<Option<ProjReport>> = (0..nq).map(|_| None).collect();
    let mut groups: BTreeMap<usize, Vec<(usize, QueryJob)>> = BTreeMap::new();
    for (qi, item) in prep.into_iter().enumerate() {
        match item {
            Ok(job) => groups.entry(job.best_id).or_default().push((qi, job)),
            Err(report) => output[qi] = Some(report),
        }
    }

    let span = 2.0 * opts.gridw / (opts.grid_coarse as f64);
    let g2 = opts.grid_fine.max(2);
    for (id, jobs) in groups {
        let center = &coarse_bank[id].point;
        let mut fine_points = Vec::with_capacity(g2 * g2);
        scan_grid_2d(
            center[0] - span,
            center[0] + span,
            center[1] - span,
            center[1] + span,
            g2,
            |p| fine_points.push(p),
        );
        let Ok(fine_bank) = build_bank(emb, fine_points) else {
            return project_many_direct(emb, queries, metric, opts);
        };

        let run_fine = |(qi, mut job): (usize, QueryJob)| -> Result<(usize, ProjReport)> {
            for (j, cand) in fine_bank.iter().enumerate() {
                job.consider(emb, cand, j, tw);
            }
            let report = job.finish(emb, opts)?;
            Ok((qi, report))
        };

        let finished: Vec<(usize, ProjReport)> = {
            #[cfg(feature = "parallel")]
            {
                use rayon::prelude::*;
                jobs.into_par_iter()
                    .map(run_fine)
                    .collect::<Result<Vec<_>>>()?
            }
            #[cfg(not(feature = "parallel"))]
            {
                jobs.into_iter().map(run_fine).collect::<Result<Vec<_>>>()?
            }
        };
        for (qi, report) in finished {
            output[qi] = Some(report);
        }
    }

    output
        .into_iter()
        .map(|slot| {
            slot.ok_or_else(|| LandfoldError::Msg("grouped projection missed a query row".into()))
        })
        .collect()
}

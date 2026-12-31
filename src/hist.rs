//! Weighted histograms and free-energy surfaces.
//!
//! `F/kT = -ln(ρ/ρ_max)` is the usual Boltzmann inversion of a histogram
//! (Ferrenberg and Swendsen, *Phys. Rev. Lett.* **63**, 1195 (1989),
//! <https://doi.org/10.1103/PhysRevLett.63.1195>). The cluster-FES figure
//! class of Ceriotti, Tribello and Parrinello, *J. Chem. Theory Comput.*
//! **9**, 1521 (2013), <https://doi.org/10.1021/ct3010563> is a 2-D invert
//! plus integer coordination histograms of the labelled basins.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::artifact::{
    FES_CSV_KT_HEADER, FES_CSV_PROVENANCE_HEADER, FES_CSV_SCHEMA_HEADER, FES_SCHEMA,
};
use crate::error::{LandfoldError, Result};
use crate::provenance::Provenance;

/// Parsed metadata carried by versioned `# landfold-*` CSV comment headers.
#[derive(Clone, Debug, PartialEq)]
pub struct FesCsvMetadata {
    pub schema: Option<String>,
    pub kt: Option<f64>,
    pub provenance: Option<Provenance>,
}

/// Parse and validate versioned `# landfold-*` comment headers from an FES CSV string.
/// A second copy of a recognized schema, kT, or provenance header is rejected.
pub fn parse_fes_csv_header(text: &str) -> std::result::Result<FesCsvMetadata, String> {
    let mut schema = None;
    let mut kt = None;
    let mut provenance = None;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if !line.starts_with('#') {
            break;
        }
        if let Some(rest) = line.strip_prefix(FES_CSV_SCHEMA_HEADER.trim_end()) {
            if schema.is_some() {
                return Err("duplicate # landfold-schema header".into());
            }
            let value = rest.trim();
            if value != FES_SCHEMA {
                return Err(format!("expected CSV schema {FES_SCHEMA}, got {value:?}"));
            }
            schema = Some(value.to_owned());
        } else if let Some(rest) = line.strip_prefix(FES_CSV_KT_HEADER.trim_end()) {
            if kt.is_some() {
                return Err("duplicate # landfold-kt header".into());
            }
            let value: f64 = rest
                .trim()
                .parse()
                .map_err(|_| format!("invalid # landfold-kt header value {:?}", rest.trim()))?;
            if !value.is_finite() || value <= 0.0 {
                return Err(format!(
                    "# landfold-kt must be finite and positive, got {value}"
                ));
            }
            kt = Some(value);
        } else if let Some(rest) = line.strip_prefix(FES_CSV_PROVENANCE_HEADER.trim_end()) {
            if provenance.is_some() {
                return Err("duplicate # landfold-provenance header".into());
            }
            let json: serde_json::Value = serde_json::from_str(rest.trim())
                .map_err(|e| format!("malformed JSON in # landfold-provenance header: {e}"))?;
            provenance = Some(Provenance::from_json(&json)?);
        }
    }

    Ok(FesCsvMetadata {
        schema,
        kt,
        provenance,
    })
}

#[derive(Clone, Debug)]
pub struct Histogram1d {
    pub edges: Array1<f64>,
    pub counts: Array1<f64>,
    pub below: f64,
    pub above: f64,
    pub samples: f64,
}

impl Histogram1d {
    fn validate_state(&self) -> Result<()> {
        let n = self.counts.len();
        let edge_len = n.checked_add(1);
        if n == 0 || edge_len != Some(self.edges.len()) {
            return Err(LandfoldError::Shape("invalid 1d histogram dimensions"));
        }
        if self
            .edges
            .iter()
            .zip(self.edges.iter().skip(1))
            .any(|(&left, &right)| !left.is_finite() || right <= left)
            || !self.edges[n].is_finite()
            || !self.samples.is_finite()
            || self.samples < 0.0
            || !self.below.is_finite()
            || self.below < 0.0
            || !self.above.is_finite()
            || self.above < 0.0
            || self
                .counts
                .iter()
                .any(|&count| !count.is_finite() || count < 0.0)
        {
            return Err(LandfoldError::Msg(
                "1d histogram state must be finite and nonnegative".into(),
            ));
        }
        if !uniform_edges(&self.edges) {
            return Err(LandfoldError::Msg(
                "1d histogram edges must be uniformly spaced".into(),
            ));
        }
        let total = self
            .counts
            .iter()
            .copied()
            .chain([self.below, self.above])
            .try_fold(0.0, |total, value| {
                let next = total + value;
                next.is_finite().then_some(next).ok_or_else(|| {
                    LandfoldError::Msg("1d histogram sample total overflowed".into())
                })
            })?;
        if !totals_match(self.samples, total) {
            return Err(LandfoldError::Msg(
                "1d histogram samples do not match accumulated counts".into(),
            ));
        }
        Ok(())
    }

    fn validate_state_for_io(&self) -> std::io::Result<()> {
        self.validate_state().map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid 1d histogram state",
            )
        })
    }

    pub fn new(lo: f64, hi: f64, n: usize) -> Result<Self> {
        if n == 0 || !lo.is_finite() || !hi.is_finite() || hi <= lo {
            return Err(LandfoldError::Shape("histogram needs n>0 and hi>lo"));
        }
        let span = hi - lo;
        if !span.is_finite() {
            return Err(LandfoldError::Msg(
                "histogram endpoint span overflowed".into(),
            ));
        }
        let edge_len = n.checked_add(1).ok_or(LandfoldError::Msg(
            "histogram edge dimension overflowed".into(),
        ))?;
        let mut edges = Array1::zeros(edge_len);
        for i in 0..=n {
            edges[i] = lo + span * (i as f64) / n as f64;
        }
        let histogram = Self {
            edges,
            counts: Array1::zeros(n),
            below: 0.0,
            above: 0.0,
            samples: 0.0,
        };
        histogram.validate_state()?;
        Ok(histogram)
    }

    pub fn add(&mut self, x: f64, w: f64) -> Result<()> {
        self.validate_state()?;
        if !x.is_finite() || !w.is_finite() || w < 0.0 {
            return Err(LandfoldError::Msg(
                "histogram samples and weights must be finite; weights must be nonnegative".into(),
            ));
        }
        let samples = self.samples + w;
        if !samples.is_finite() {
            return Err(LandfoldError::Msg(
                "1d histogram sample accumulation overflowed".into(),
            ));
        }
        if x < self.edges[0] {
            let below = self.below + w;
            if !below.is_finite() {
                return Err(LandfoldError::Msg(
                    "1d histogram below-range accumulation overflowed".into(),
                ));
            }
            self.samples = samples;
            self.below = below;
            return Ok(());
        }
        let last = self.edges.len() - 1;
        if x >= self.edges[last] {
            let above = self.above + w;
            if !above.is_finite() {
                return Err(LandfoldError::Msg(
                    "1d histogram above-range accumulation overflowed".into(),
                ));
            }
            self.samples = samples;
            self.above = above;
            return Ok(());
        }
        let n = self.counts.len();
        let lo = self.edges[0];
        let hi = self.edges[last];
        let t = (x - lo) / (hi - lo) * n as f64;
        let i = (t as usize).min(n - 1);
        let count = self.counts[i] + w;
        if !count.is_finite() {
            return Err(LandfoldError::Msg(
                "1d histogram bin accumulation overflowed".into(),
            ));
        }
        self.samples = samples;
        self.counts[i] = count;
        Ok(())
    }

    pub fn add_many(&mut self, xs: ArrayView1<f64>, w: Option<ArrayView1<f64>>) -> Result<()> {
        if w.is_some_and(|weights| weights.len() != xs.len()) {
            return Err(LandfoldError::Shape("histogram weight length"));
        }
        let mut next = self.clone();
        for (i, &x) in xs.iter().enumerate() {
            let ww = w.map(|ww| ww[i]).unwrap_or(1.0);
            next.add(x, ww)?;
        }
        *self = next;
        Ok(())
    }

    /// Integer-bin CSV (`# cn count` then `i count` per row).
    pub fn write_csv(&self, w: &mut impl std::io::Write, header: &str) -> std::io::Result<()> {
        self.validate_state_for_io()?;
        writeln!(w, "{header}")?;
        for i in 0..self.counts.len() {
            writeln!(w, "{i} {}", self.counts[i])?;
        }
        Ok(())
    }

    pub fn write_cn_csv(&self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        self.write_csv(w, "# cn count")
    }
}

#[derive(Clone, Debug)]
pub struct Histogram2d {
    pub x_edges: Array1<f64>,
    pub y_edges: Array1<f64>,
    pub counts: Array2<f64>,
    pub samples: f64,
}

impl Histogram2d {
    pub fn new(xlo: f64, xhi: f64, nx: usize, ylo: f64, yhi: f64, ny: usize) -> Result<Self> {
        if nx == 0
            || ny == 0
            || !xlo.is_finite()
            || !xhi.is_finite()
            || !ylo.is_finite()
            || !yhi.is_finite()
            || xhi <= xlo
            || yhi <= ylo
        {
            return Err(LandfoldError::Shape("2d histogram bounds"));
        }
        let x_edge_len = nx.checked_add(1).ok_or(LandfoldError::Msg(
            "histogram x-edge dimension overflowed".into(),
        ))?;
        let y_edge_len = ny.checked_add(1).ok_or(LandfoldError::Msg(
            "histogram y-edge dimension overflowed".into(),
        ))?;
        nx.checked_mul(ny).ok_or(LandfoldError::Msg(
            "histogram cell dimension overflowed".into(),
        ))?;
        let x_span = xhi - xlo;
        let y_span = yhi - ylo;
        if !x_span.is_finite() || !y_span.is_finite() {
            return Err(LandfoldError::Msg(
                "histogram endpoint span overflowed".into(),
            ));
        }
        let mut x_edges = Array1::zeros(x_edge_len);
        let mut y_edges = Array1::zeros(y_edge_len);
        for i in 0..=nx {
            x_edges[i] = xlo + x_span * (i as f64) / nx as f64;
        }
        for i in 0..=ny {
            y_edges[i] = ylo + y_span * (i as f64) / ny as f64;
        }
        let histogram = Self {
            x_edges,
            y_edges,
            counts: Array2::zeros((ny, nx)),
            samples: 0.0,
        };
        histogram.validate_state()?;
        Ok(histogram)
    }

    pub fn add(&mut self, x: f64, y: f64, w: f64) -> Result<()> {
        self.validate_state()?;
        self.accumulate(x, y, w)
    }

    fn accumulate(&mut self, x: f64, y: f64, w: f64) -> Result<()> {
        if !x.is_finite() || !y.is_finite() || !w.is_finite() || w < 0.0 {
            return Err(LandfoldError::Msg(
                "histogram samples and weights must be finite; weights must be nonnegative".into(),
            ));
        }
        let nx = self.counts.ncols();
        let ny = self.counts.nrows();
        let xlo = self.x_edges[0];
        let xhi = self.x_edges[nx];
        let ylo = self.y_edges[0];
        let yhi = self.y_edges[ny];
        if x < xlo || x >= xhi || y < ylo || y >= yhi {
            return Ok(());
        }
        let ix = (((x - xlo) / (xhi - xlo) * nx as f64) as usize).min(nx - 1);
        let iy = (((y - ylo) / (yhi - ylo) * ny as f64) as usize).min(ny - 1);
        let count = self.counts[(iy, ix)] + w;
        let samples = self.samples + w;
        if !count.is_finite() || !samples.is_finite() {
            return Err(LandfoldError::Msg(
                "2d histogram accumulation overflowed".into(),
            ));
        }
        self.counts[(iy, ix)] = count;
        self.samples = samples;
        Ok(())
    }

    pub fn add_points(&mut self, xy: ArrayView2<f64>, w: Option<ArrayView1<f64>>) -> Result<()> {
        if xy.ncols() < 2 {
            return Err(LandfoldError::Shape("2d histogram needs n x 2 points"));
        }
        if w.is_some_and(|weights| weights.len() != xy.nrows()) {
            return Err(LandfoldError::Shape("histogram weight length"));
        }
        // Validate the grid once per batch. Only a successful batch replaces it.
        self.validate_state()?;
        let mut next = self.clone();
        for i in 0..xy.nrows() {
            let ww = w.map(|ww| ww[i]).unwrap_or(1.0);
            next.accumulate(xy[(i, 0)], xy[(i, 1)], ww)?;
        }
        next.validate_state()?;
        *self = next;
        Ok(())
    }

    fn validate_state(&self) -> Result<()> {
        let nx = self.counts.ncols();
        let ny = self.counts.nrows();
        let x_edge_len = nx.checked_add(1);
        let y_edge_len = ny.checked_add(1);
        if nx == 0
            || ny == 0
            || x_edge_len != Some(self.x_edges.len())
            || y_edge_len != Some(self.y_edges.len())
        {
            return Err(LandfoldError::Shape("2d histogram state dimensions"));
        }
        if !self.samples.is_finite() || self.samples < 0.0 {
            return Err(LandfoldError::Msg(
                "2d histogram samples must be finite and nonnegative".into(),
            ));
        }
        if self
            .x_edges
            .windows(2)
            .into_iter()
            .chain(self.y_edges.windows(2))
            .any(|edge| !edge[0].is_finite() || !edge[1].is_finite() || edge[1] <= edge[0])
        {
            return Err(LandfoldError::Msg(
                "2d histogram edges must be finite and increasing".into(),
            ));
        }
        if !uniform_edges(&self.x_edges) || !uniform_edges(&self.y_edges) {
            return Err(LandfoldError::Msg(
                "2d histogram edges must be uniformly spaced".into(),
            ));
        }
        if self
            .counts
            .iter()
            .any(|&count| !count.is_finite() || count < 0.0)
        {
            return Err(LandfoldError::Msg(
                "2d histogram counts must be finite and nonnegative".into(),
            ));
        }
        let total = self.counts.iter().copied().try_fold(0.0, |total, value| {
            let next = total + value;
            next.is_finite()
                .then_some(next)
                .ok_or_else(|| LandfoldError::Msg("2d histogram sample total overflowed".into()))
        })?;
        if !totals_match(self.samples, total) {
            return Err(LandfoldError::Msg(
                "2d histogram samples do not match accumulated counts".into(),
            ));
        }
        Ok(())
    }

    /// Separable Gaussian blur of the count field (binned KDE).
    pub fn blur(&self, sigma_bins: f64) -> Result<Array2<f64>> {
        self.validate_state()?;
        if !sigma_bins.is_finite() || sigma_bins < 0.0 {
            return Err(LandfoldError::Msg(
                "histogram blur sigma must be finite and nonnegative".into(),
            ));
        }
        blur_separable(&self.counts, sigma_bins)
    }

    /// C++ `dimdist -gnuplot`: `D d n` rows, blank line after each D bin.
    pub fn write_joint(&self, w: &mut impl std::io::Write, gnuplot: bool) -> std::io::Result<()> {
        self.validate_state().map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid 2d histogram state",
            )
        })?;
        let nx = self.counts.ncols();
        let ny = self.counts.nrows();
        writeln!(w, "# D d n")?;
        for ix in 0..nx {
            let cx = 0.5 * (self.x_edges[ix] + self.x_edges[ix + 1]);
            for iy in 0..ny {
                let cy = 0.5 * (self.y_edges[iy] + self.y_edges[iy + 1]);
                writeln!(w, "{cx}\t{cy}\t{}", self.counts[(iy, ix)])?;
            }
            if gnuplot {
                writeln!(w)?;
            }
        }
        Ok(())
    }
}

/// Joint \(P(D_{ij}, d_{ij})\) of high-D vs low-D pairwise distances
/// (C++ `dimdist`, the PNAS quality histogram).
pub fn joint_pairwise_hist(
    hd: ArrayView2<f64>,
    ld: ArrayView2<f64>,
    nbin_d: usize,
    nbin_r: usize,
    max_d: Option<f64>,
    max_r: Option<f64>,
    weights: Option<ArrayView1<f64>>,
) -> Result<(Histogram2d, f64)> {
    if hd.nrows() != ld.nrows() {
        return Err(LandfoldError::Shape("joint hist HD/LD count mismatch"));
    }
    let n = hd.nrows();
    if n < 2 {
        return Err(LandfoldError::Empty);
    }
    if nbin_d == 0 || nbin_r == 0 {
        return Err(LandfoldError::Shape("joint hist needs nbin > 0"));
    }
    if weights.is_some_and(|w| w.len() != n) {
        return Err(LandfoldError::Shape("joint hist weight length"));
    }
    if weights.is_some_and(|w| w.iter().any(|&v| !v.is_finite() || v < 0.0)) {
        return Err(LandfoldError::Msg(
            "joint hist weights must be finite and nonnegative".into(),
        ));
    }
    let mut mx_d: f64 = 0.0;
    let mut mx_r: f64 = 0.0;
    for i in 0..n {
        for j in 0..i {
            mx_d = mx_d.max(hd[(i, j)]);
            mx_r = mx_r.max(ld[(i, j)]);
        }
    }
    if !mx_d.is_finite() || !mx_r.is_finite() {
        return Err(LandfoldError::Msg(
            "joint hist pairwise distances must be finite".into(),
        ));
    }
    let hi_d = max_d.unwrap_or(mx_d);
    let hi_r = max_r.unwrap_or(mx_r);
    if !hi_d.is_finite() || !hi_r.is_finite() || hi_d <= 0.0 || hi_r <= 0.0 {
        return Err(LandfoldError::Msg(
            "joint hist maxd must be finite and > 0".into(),
        ));
    }
    let mut hist = Histogram2d::new(0.0, hi_d, nbin_d, 0.0, hi_r, nbin_r)?;
    let mut outliers = 0.0;
    let mut kept = 0.0;
    for i in 0..n {
        for j in 0..i {
            let w = match weights {
                Some(ww) => ww[i] * ww[j],
                None => 1.0,
            };
            if !w.is_finite() {
                return Err(LandfoldError::Msg(
                    "joint hist pair weight overflowed".into(),
                ));
            }
            let d = hd[(i, j)];
            let r = ld[(i, j)];
            if d < 0.0 || r < 0.0 || d >= hi_d || r >= hi_r {
                outliers += w;
            } else {
                hist.add(d, r, w)?;
                kept += w;
            }
            if !outliers.is_finite() || !kept.is_finite() {
                return Err(LandfoldError::Msg(
                    "joint hist weight accumulation overflowed".into(),
                ));
            }
        }
    }
    let total = kept + outliers;
    let frac = if total > 0.0 { outliers / total } else { 0.0 };
    Ok((hist, frac))
}

#[derive(Clone, Debug)]
pub struct FreeEnergy {
    pub x_centers: Array1<f64>,
    pub y_centers: Array1<f64>,
    /// F / kT = -ln(rho / rho_max). Empty bins are `None`.
    pub f: Array2<Option<f64>>,
    pub rho: Array2<f64>,
}

impl FreeEnergy {
    fn validate_state(&self) -> Result<()> {
        let ny = self.rho.nrows();
        let nx = self.rho.ncols();
        if nx == 0
            || ny == 0
            || self.f.raw_dim() != self.rho.raw_dim()
            || self.x_centers.len() != nx
            || self.y_centers.len() != ny
        {
            return Err(LandfoldError::Shape("invalid free-energy array dimensions"));
        }
        if self
            .x_centers
            .iter()
            .chain(self.y_centers.iter())
            .any(|&value| !value.is_finite())
            || self
                .rho
                .iter()
                .any(|&value| !value.is_finite() || value < 0.0)
            || self
                .f
                .iter()
                .flatten()
                .any(|&value| !value.is_finite() || value < 0.0)
        {
            return Err(LandfoldError::Msg(
                "free-energy state must contain finite nonnegative values".into(),
            ));
        }
        Ok(())
    }

    fn validate_state_for_io(&self) -> std::io::Result<()> {
        self.validate_state().map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid free-energy state")
        })
    }

    /// Build FES from a 2-D histogram. `kT` scales the output (`F/eps` when
    /// the user passes `kT = 1` and thinks in units of epsilon).
    pub fn from_histogram(h: &Histogram2d, kt: f64) -> Result<Self> {
        validate_fes_kt(kt)?;
        Self::from_counts(h, &h.counts, kt)
    }

    /// Same invert after a separable Gaussian blur of the counts.
    pub fn from_histogram_blurred(h: &Histogram2d, kt: f64, sigma_bins: f64) -> Result<Self> {
        validate_fes_kt(kt)?;
        let counts = h.blur(sigma_bins)?;
        Self::from_counts(h, &counts, kt)
    }

    fn from_counts(h: &Histogram2d, counts: &Array2<f64>, kt: f64) -> Result<Self> {
        h.validate_state()?;
        if counts.raw_dim() != h.counts.raw_dim()
            || counts
                .iter()
                .any(|&count| !count.is_finite() || count < 0.0)
        {
            return Err(LandfoldError::Msg(
                "FES counts must be finite and nonnegative".into(),
            ));
        }
        let nx = counts.ncols();
        let ny = counts.nrows();
        let mut x_centers = Array1::zeros(nx);
        let mut y_centers = Array1::zeros(ny);
        for i in 0..nx {
            x_centers[i] = h.x_edges[i].midpoint(h.x_edges[i + 1]);
        }
        for i in 0..ny {
            y_centers[i] = h.y_edges[i].midpoint(h.y_edges[i + 1]);
        }
        let mut rho = counts.clone();
        let area = ((h.x_edges[nx] - h.x_edges[0]) / nx as f64)
            * ((h.y_edges[ny] - h.y_edges[0]) / ny as f64);
        if !area.is_finite() || area <= 0.0 {
            return Err(LandfoldError::Msg(
                "FES bin area must be finite and positive".into(),
            ));
        }
        if h.samples > 0.0 {
            let normalization = h.samples * area;
            if !normalization.is_finite() || normalization <= 0.0 {
                return Err(LandfoldError::Msg(
                    "FES density normalization must be finite and positive".into(),
                ));
            }
            rho.mapv_inplace(|c| c / normalization);
        }
        if rho
            .iter()
            .any(|&density| !density.is_finite() || density < 0.0)
        {
            return Err(LandfoldError::Msg(
                "FES densities must be finite and nonnegative".into(),
            ));
        }
        let mut rmax = 0.0;
        for v in rho.iter() {
            if *v > rmax {
                rmax = *v;
            }
        }
        let mut f = Array2::from_elem((ny, nx), None);
        if rmax > 0.0 {
            for iy in 0..ny {
                for ix in 0..nx {
                    let r = rho[(iy, ix)];
                    if r > 0.0 {
                        // A representable pair of densities can have a ratio
                        // smaller than the least positive floating point value.
                        let ratio = r / rmax;
                        let reduced = if ratio.is_normal() {
                            -rgsafemath_core::ln_certified(ratio)
                        } else {
                            rgsafemath_core::ln_certified(rmax) - rgsafemath_core::ln_certified(r)
                        };
                        let value = kt * reduced;
                        if !value.is_finite() {
                            return Err(LandfoldError::Msg("free energy overflowed".into()));
                        }
                        f[(iy, ix)] = Some(value);
                    }
                }
            }
        }
        Ok(Self {
            x_centers,
            y_centers,
            f,
            rho,
        })
    }

    /// Clip finite F to `[0, fmax]` (JCTC 2013 panel is `fmax = 2`).
    pub fn clip(&mut self, fmax: f64) -> Result<()> {
        self.validate_state()?;
        if !fmax.is_finite() || fmax < 0.0 {
            return Err(LandfoldError::Msg(
                "FES clip maximum must be finite and nonnegative".into(),
            ));
        }
        for f in self.f.iter_mut().flatten() {
            *f = f.clamp(0.0, fmax);
        }
        Ok(())
    }

    /// Drop detached islands and fill interior holes so the map is one body.
    ///
    /// `F` grows as the density falls, so a hole without samples lies no lower
    /// than any other bin of the body. It gets the highest `F` of the body.
    pub fn connected_body(&mut self, floor: f64) -> Result<()> {
        self.validate_state()?;
        if !floor.is_finite() || floor < 0.0 {
            return Err(LandfoldError::Msg(
                "FES connected-body floor must be finite and nonnegative".into(),
            ));
        }
        let ny = self.f.nrows();
        let nx = self.f.ncols();
        let cell_count = ny
            .checked_mul(nx)
            .ok_or(LandfoldError::Msg("FES grid dimension overflowed".into()))?;
        let mut mask = vec![false; cell_count];
        let mut rmax = 0.0;
        for r in self.rho.iter() {
            if *r > rmax {
                rmax = *r;
            }
        }
        let thresh = floor * rmax;
        if !thresh.is_finite() {
            return Err(LandfoldError::Msg(
                "FES connected-body threshold overflowed".into(),
            ));
        }
        for iy in 0..ny {
            for ix in 0..nx {
                mask[iy * nx + ix] = self.rho[(iy, ix)] > thresh;
            }
        }
        fill_holes(&mut mask, ny, nx);
        keep_largest(&mut mask, ny, nx);
        let mut highest = 0.0;
        for iy in 0..ny {
            for ix in 0..nx {
                if !mask[iy * nx + ix] {
                    self.f[(iy, ix)] = None;
                } else if let Some(f) = self.f[(iy, ix)]
                    && f > highest
                {
                    highest = f;
                }
            }
        }
        for iy in 0..ny {
            for ix in 0..nx {
                if mask[iy * nx + ix] && self.f[(iy, ix)].is_none() {
                    self.f[(iy, ix)] = Some(highest);
                }
            }
        }
        Ok(())
    }

    pub fn write_csv(&self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        self.write_csv_body(w)
    }

    /// Write the FES CSV preceded by versioned `# landfold-schema`, optional
    /// `# landfold-kt`, and optional `# landfold-provenance` comment headers.
    /// `kt` and `provenance` are validated before any byte is written.
    /// The numeric grid columns (`# x y F rho` and rows) are unchanged.
    pub fn write_csv_with_provenance(
        &self,
        w: &mut impl std::io::Write,
        kt: Option<f64>,
        provenance: Option<&Provenance>,
    ) -> std::io::Result<()> {
        self.validate_state_for_io()?;
        if kt.is_some_and(|value| !value.is_finite() || value <= 0.0) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "kt must be finite and positive",
            ));
        }
        let encoded_provenance =
            if let Some(prov) = provenance {
                prov.validate()
                    .map_err(|msg| std::io::Error::new(std::io::ErrorKind::InvalidInput, msg))?;
                Some(serde_json::to_string(&prov.to_json()).map_err(|e| {
                    std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string())
                })?)
            } else {
                None
            };
        writeln!(w, "{FES_CSV_SCHEMA_HEADER}{FES_SCHEMA}")?;
        if let Some(kt_val) = kt {
            writeln!(w, "{FES_CSV_KT_HEADER}{kt_val}")?;
        }
        if let Some(encoded) = encoded_provenance {
            writeln!(w, "{FES_CSV_PROVENANCE_HEADER}{encoded}")?;
        }
        self.write_csv_body(w)
    }

    fn write_csv_body(&self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        self.validate_state_for_io()?;
        writeln!(w, "# x y F rho")?;
        let x = csv_centers(&self.x_centers);
        let y = csv_centers(&self.y_centers);
        for (iy, cy) in y.iter().enumerate() {
            for (ix, cx) in x.iter().enumerate() {
                match self.f[(iy, ix)] {
                    Some(fv) => writeln!(
                        w,
                        "{cx} {cy} {:.8} {:.8e}",
                        plus_zero(fv),
                        self.rho[(iy, ix)]
                    )?,
                    None => writeln!(w, "{cx} {cy} nan {:.8e}", self.rho[(iy, ix)])?,
                }
            }
            writeln!(w)?;
        }
        Ok(())
    }

    /// Heatmap SVG. `fmax` is the colour scale (JCTC 2013 panel uses 2).
    pub fn write_svg(
        &self,
        w: &mut impl std::io::Write,
        width: u32,
        height: u32,
    ) -> std::io::Result<()> {
        self.write_svg_scaled(w, width, height, 2.0)
    }

    pub fn write_svg_scaled(
        &self,
        w: &mut impl std::io::Write,
        width: u32,
        height: u32,
        fmax: f64,
    ) -> std::io::Result<()> {
        self.validate_state_for_io()?;
        if !fmax.is_finite() || fmax <= 0.0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "SVG FES scale must be finite and positive",
            ));
        }
        let ny = self.f.nrows();
        let nx = self.f.ncols();
        let bar_h = (height as f64 * 0.08).max(16.0);
        let plot_h = (height as f64 - bar_h).max(1.0);
        let cw = width as f64 / nx as f64;
        let ch = plot_h / ny as f64;
        writeln!(
            w,
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">"#
        )?;
        writeln!(w, r##"<rect width="100%" height="100%" fill="#ffffff"/>"##)?;
        for iy in 0..ny {
            for ix in 0..nx {
                if let Some(fv) = self.f[(iy, ix)] {
                    let t = (fv / fmax).clamp(0.0, 1.0);
                    let (r, g, b) = fes_color(t);
                    let x = ix as f64 * cw;
                    let y = (ny - 1 - iy) as f64 * ch;
                    writeln!(
                        w,
                        r#"<rect x="{x:.2}" y="{y:.2}" width="{cw:.2}" height="{ch:.2}" fill="rgb({r},{g},{b})" stroke="none"/>"#
                    )?;
                }
            }
        }
        let nstop = 64usize;
        let bar_y = plot_h + 4.0;
        let bar_w = width as f64 * 0.6;
        let bar_x = width as f64 * 0.2;
        let sw = bar_w / nstop as f64;
        for i in 0..nstop {
            let t = i as f64 / (nstop - 1) as f64;
            let (r, g, b) = fes_color(t);
            let x = bar_x + i as f64 * sw;
            writeln!(
                w,
                r#"<rect x="{x:.2}" y="{bar_y:.2}" width="{sw:.2}" height="{:.2}" fill="rgb({r},{g},{b})" stroke="none"/>"#,
                bar_h - 8.0
            )?;
        }
        writeln!(
            w,
            r##"<text x="{:.2}" y="{:.2}" font-size="11" fill="#222">0</text>"##,
            bar_x,
            height as f64 - 2.0
        )?;
        writeln!(
            w,
            r##"<text x="{:.2}" y="{:.2}" font-size="11" fill="#222" text-anchor="end">F/kT = {fmax}</text>"##,
            bar_x + bar_w,
            height as f64 - 2.0
        )?;
        writeln!(w, "</svg>")?;
        Ok(())
    }
}

/// Histogram the embedded (x, y), invert to F = -kT ln(ρ/ρ_max).
pub fn fes_from_points(
    xy: ArrayView2<f64>,
    nx: usize,
    ny: usize,
    kt: f64,
    pad: f64,
    weights: Option<ArrayView1<f64>>,
) -> Result<FreeEnergy> {
    if xy.ncols() < 2 || xy.nrows() == 0 {
        return Err(LandfoldError::Shape("fes needs n x 2 points"));
    }
    if !kt.is_finite() || kt <= 0.0 {
        return Err(LandfoldError::Msg("fes kT must be finite and > 0".into()));
    }
    if !pad.is_finite() || pad < 0.0 {
        return Err(LandfoldError::Msg("fes pad must be finite and >= 0".into()));
    }
    if xy.iter().any(|&value| !value.is_finite()) {
        return Err(LandfoldError::Msg("fes coordinates must be finite".into()));
    }
    if weights.is_some_and(|w| {
        w.len() != xy.nrows() || w.iter().any(|&value| !value.is_finite() || value < 0.0)
    }) {
        return Err(LandfoldError::Msg(
            "fes weights must be finite and nonnegative".into(),
        ));
    }
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for i in 0..xy.nrows() {
        xmin = xmin.min(xy[(i, 0)]);
        xmax = xmax.max(xy[(i, 0)]);
        ymin = ymin.min(xy[(i, 1)]);
        ymax = ymax.max(xy[(i, 1)]);
    }
    let xspan = xmax - xmin;
    let yspan = ymax - ymin;
    if !xspan.is_finite() || !yspan.is_finite() {
        return Err(LandfoldError::Msg("fes coordinate span overflowed".into()));
    }
    let (xlo, xhi) = if xspan == 0.0 {
        degenerate_axis_bounds(xmin, pad, nx)?
    } else {
        let px = pad * xspan.max(1e-6);
        if !px.is_finite() {
            return Err(LandfoldError::Msg(
                "fes coordinate padding overflowed".into(),
            ));
        }
        (xmin - px, xmax + px)
    };
    let (ylo, yhi) = if yspan == 0.0 {
        degenerate_axis_bounds(ymin, pad, ny)?
    } else {
        let py = pad * yspan.max(1e-6);
        if !py.is_finite() {
            return Err(LandfoldError::Msg(
                "fes coordinate padding overflowed".into(),
            ));
        }
        (ymin - py, ymax + py)
    };
    if !xlo.is_finite() || !xhi.is_finite() || !ylo.is_finite() || !yhi.is_finite() {
        return Err(LandfoldError::Msg(
            "fes padded coordinate bounds overflowed".into(),
        ));
    }
    let mut h = Histogram2d::new(xlo, xhi, nx, ylo, yhi, ny)?;
    h.add_points(xy, weights)?;
    FreeEnergy::from_histogram(&h, kt)
}

fn validate_fes_kt(kt: f64) -> Result<()> {
    if !kt.is_finite() || kt <= 0.0 {
        return Err(LandfoldError::Msg("fes kT must be finite and > 0".into()));
    }
    Ok(())
}

// Preserve the eight-place CSV representation unless it merges grid cells.
fn csv_centers(centers: &Array1<f64>) -> Vec<String> {
    let labels: Vec<_> = centers.iter().map(|x| format!("{x:.8}")).collect();
    if labels
        .windows(2)
        .any(|p| p[0] == p[1] || (p[0] == "-0.00000000" && p[1] == "0.00000000"))
    {
        return centers.iter().map(|x| format!("{x:e}")).collect();
    }
    labels
}

fn uniform_edges(edges: &Array1<f64>) -> bool {
    if edges.len() < 2 {
        return false;
    }
    let n = edges.len() - 1;
    let lo = edges[0];
    let span = edges[n] - lo;
    if !span.is_finite() || span <= 0.0 {
        return false;
    }
    // Subtracting neighboring edges near zero loses the scale of the
    // endpoints that produced them. Compare each location to its grid point.
    let tolerance = 4.0 * f64::EPSILON * lo.abs().max(span);
    (1..n).all(|i| {
        let expected = lo + span * (i as f64 / n as f64);
        (edges[i] - expected).abs() <= tolerance
    })
}

fn totals_match(expected: f64, actual: f64) -> bool {
    let scale = expected.abs().max(actual.abs()).max(1.0);
    (expected - actual).abs() <= 64.0 * f64::EPSILON * scale
}

fn degenerate_axis_bounds(value: f64, pad: f64, bins: usize) -> Result<(f64, f64)> {
    let scale = value.abs().max(1.0);
    let half = (pad * 1e-6).max(scale * 1e-6);
    if half.is_finite() && half > 0.0 {
        let lo = value - half;
        let hi = value + half;
        if lo.is_finite() && hi.is_finite() && lo < hi {
            return Ok((lo, hi));
        }
    }
    let mut lo = value;
    let mut hi = value;
    if value.is_sign_positive() {
        for _ in 0..bins {
            lo = next_down(lo);
        }
    } else {
        for _ in 0..bins {
            hi = next_up(hi);
        }
    }
    if lo < hi {
        Ok((lo, hi))
    } else {
        Err(LandfoldError::Msg(
            "fes degenerate coordinate bounds cannot be represented".into(),
        ))
    }
}

fn next_down(value: f64) -> f64 {
    if value == 0.0 {
        return -f64::from_bits(1);
    }
    let bits = value.to_bits();
    if value.is_sign_positive() {
        f64::from_bits(bits - 1)
    } else {
        f64::from_bits(bits + 1)
    }
}

fn next_up(value: f64) -> f64 {
    if value == 0.0 {
        return f64::from_bits(1);
    }
    let bits = value.to_bits();
    if value.is_sign_positive() {
        f64::from_bits(bits + 1)
    } else {
        f64::from_bits(bits - 1)
    }
}

fn plus_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

/// Orange (low F) to ice-blue (high F), matching the reference figure palette.
fn fes_color(t: f64) -> (u8, u8, u8) {
    // t=0 orange, t=0.4 purple, t=1 light blue.
    let stops = [
        (0.0, (230.0, 80.0, 20.0)),
        (0.2, (90.0, 20.0, 90.0)),
        (0.45, (40.0, 30.0, 140.0)),
        (0.7, (50.0, 110.0, 210.0)),
        (1.0, (220.0, 235.0, 250.0)),
    ];
    let t = t.clamp(0.0, 1.0);
    for w in stops.windows(2) {
        if t <= w[1].0 {
            let u = (t - w[0].0) / (w[1].0 - w[0].0);
            let r = w[0].1.0 + u * (w[1].1.0 - w[0].1.0);
            let g = w[0].1.1 + u * (w[1].1.1 - w[0].1.1);
            let b = w[0].1.2 + u * (w[1].1.2 - w[0].1.2);
            return (r as u8, g as u8, b as u8);
        }
    }
    (220, 235, 250)
}

fn gauss1d(sigma: f64, extent: usize) -> Result<Vec<f64>> {
    let raw_radius = (3.0 * sigma).ceil();
    if !raw_radius.is_finite() {
        return Err(LandfoldError::Msg(
            "histogram blur kernel dimension overflowed".into(),
        ));
    }
    let radius = (raw_radius as usize).min(extent.saturating_sub(1).max(1));
    let kernel_len = radius
        .checked_mul(2)
        .and_then(|length| length.checked_add(1))
        .ok_or(LandfoldError::Msg(
            "histogram blur kernel dimension overflowed".into(),
        ))?;
    let s2 = 2.0 * sigma * sigma.max(1e-12);
    let mut k = Vec::with_capacity(kernel_len);
    let mut sum = 0.0;
    for i in 0..=2 * radius {
        let x = i as f64 - radius as f64;
        let v = rgsafemath_core::exp_certified(-x * x / s2);
        k.push(v);
        sum += v;
    }
    if sum > 0.0 {
        for v in &mut k {
            *v /= sum;
        }
    }
    Ok(k)
}

fn blur_separable(z: &Array2<f64>, sigma: f64) -> Result<Array2<f64>> {
    if !sigma.is_finite() || sigma <= 0.0 {
        return Ok(z.clone());
    }
    let k = gauss1d(sigma, z.nrows().max(z.ncols()))?;
    let radius = k.len() / 2;
    let ny = z.nrows();
    let nx = z.ncols();
    let mut tmp = Array2::<f64>::zeros((ny, nx));
    for iy in 0..ny {
        for ix in 0..nx {
            let mut acc = 0.0;
            for (t, &kv) in k.iter().enumerate() {
                let j = ix as isize + t as isize - radius as isize;
                if j >= 0 && (j as usize) < nx {
                    acc += z[(iy, j as usize)] * kv;
                }
            }
            tmp[(iy, ix)] = acc;
        }
    }
    let mut out = Array2::<f64>::zeros((ny, nx));
    for iy in 0..ny {
        for ix in 0..nx {
            let mut acc = 0.0;
            for (t, &kv) in k.iter().enumerate() {
                let i = iy as isize + t as isize - radius as isize;
                if i >= 0 && (i as usize) < ny {
                    acc += tmp[(i as usize, ix)] * kv;
                }
            }
            out[(iy, ix)] = acc;
        }
    }
    Ok(out)
}

fn fill_holes(mask: &mut [bool], ny: usize, nx: usize) {
    let mut reach = vec![false; ny * nx];
    let mut stack = Vec::new();
    for i in 0..ny {
        if !mask[i * nx] {
            stack.push((i, 0));
        }
        if !mask[i * nx + nx - 1] {
            stack.push((i, nx - 1));
        }
    }
    for j in 0..nx {
        if !mask[j] {
            stack.push((0, j));
        }
        if !mask[(ny - 1) * nx + j] {
            stack.push((ny - 1, j));
        }
    }
    while let Some((i, j)) = stack.pop() {
        if i >= ny || j >= nx {
            continue;
        }
        let idx = i * nx + j;
        if reach[idx] || mask[idx] {
            continue;
        }
        reach[idx] = true;
        if i > 0 {
            stack.push((i - 1, j));
        }
        if i + 1 < ny {
            stack.push((i + 1, j));
        }
        if j > 0 {
            stack.push((i, j - 1));
        }
        if j + 1 < nx {
            stack.push((i, j + 1));
        }
    }
    for i in 0..ny * nx {
        if !mask[i] && !reach[i] {
            mask[i] = true;
        }
    }
}

fn keep_largest(mask: &mut [bool], ny: usize, nx: usize) {
    let mut seen = vec![false; ny * nx];
    let mut best: Vec<(usize, usize)> = Vec::new();
    for i0 in 0..ny {
        for j0 in 0..nx {
            if !mask[i0 * nx + j0] || seen[i0 * nx + j0] {
                continue;
            }
            let mut stack = vec![(i0, j0)];
            let mut cells = Vec::new();
            while let Some((i, j)) = stack.pop() {
                if i >= ny || j >= nx {
                    continue;
                }
                let idx = i * nx + j;
                if seen[idx] || !mask[idx] {
                    continue;
                }
                seen[idx] = true;
                cells.push((i, j));
                if i > 0 {
                    stack.push((i - 1, j));
                }
                if i + 1 < ny {
                    stack.push((i + 1, j));
                }
                if j > 0 {
                    stack.push((i, j - 1));
                }
                if j + 1 < nx {
                    stack.push((i, j + 1));
                }
            }
            if cells.len() > best.len() {
                best = cells;
            }
        }
    }
    mask.fill(false);
    for (i, j) in best {
        mask[i * nx + j] = true;
    }
}

/// Coordination number: neighbours with Euclidean distance `< cutoff`.
pub fn coordination_numbers(pos: ArrayView2<f64>, cutoff: f64) -> Result<Array1<f64>> {
    if !cutoff.is_finite() || cutoff < 0.0 {
        return Err(LandfoldError::Msg(
            "coordination cutoff must be finite and nonnegative".into(),
        ));
    }
    if pos.iter().any(|&value| !value.is_finite()) {
        return Err(LandfoldError::Msg(
            "coordination coordinates must be finite".into(),
        ));
    }
    let n = pos.nrows();
    let mut cn = Array1::<f64>::zeros(n);
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let mut acc = 0.0;
            for h in 0..pos.ncols() {
                let d = pos[(i, h)] - pos[(j, h)];
                let term = d * d;
                if !term.is_finite() || !(acc + term).is_finite() {
                    return Err(LandfoldError::Msg(
                        "coordination distance calculation overflowed".into(),
                    ));
                }
                acc += term;
            }
            if acc.sqrt() < cutoff {
                cn[i] += 1.0;
            }
        }
    }
    Ok(cn)
}

pub fn coordination_histogram(
    pos: ArrayView2<f64>,
    cutoff: f64,
    max_cn: usize,
) -> Result<Histogram1d> {
    let cn = coordination_numbers(pos, cutoff)?;
    let bins = max_cn.checked_add(1).ok_or(LandfoldError::Msg(
        "coordination histogram dimension overflowed".into(),
    ))?;
    let mut h = Histogram1d::new(-0.5, max_cn as f64 + 0.5, bins)?;
    h.add_many(cn.view(), None)?;
    Ok(h)
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn rejects_overflowing_histogram_dimensions() {
        assert!(Histogram1d::new(0.0, 1.0, usize::MAX).is_err());
        assert!(Histogram2d::new(0.0, 1.0, usize::MAX, 0.0, 1.0, 1).is_err());
        assert!(coordination_histogram(array![[0.0, 0.0]].view(), 1.0, usize::MAX).is_err());
    }

    #[test]
    fn rejects_overflowing_histogram_endpoint_spans() {
        assert!(Histogram1d::new(-f64::MAX, f64::MAX, 2).is_err());
        assert!(Histogram2d::new(-f64::MAX, f64::MAX, 2, 0.0, 1.0, 2).is_err());
        assert!(Histogram2d::new(0.0, 1.0, 2, -f64::MAX, f64::MAX, 2).is_err());
    }

    #[test]
    fn rejects_histogram_bounds_that_collapse_internal_edges() {
        let lo: f64 = 1e200;
        let hi = f64::from_bits(lo.to_bits() + 1);
        assert!(Histogram1d::new(lo, hi, 4).is_err());
        assert!(Histogram2d::new(lo, hi, 4, 0.0, 1.0, 2).is_err());
    }

    #[test]
    fn accepts_the_projected_lj38_grid_across_zero() {
        let points = array![
            [-10.620780782108, -6.666590184992],
            [7.489207485454, 7.481125117839],
            [0.0, 0.0],
        ];
        let fes = fes_from_points(points.view(), 80, 80, 0.168, 0.05, None).unwrap();
        assert_eq!(fes.f.iter().flatten().count(), 3);
        assert!(fes.f.iter().flatten().all(|&energy| energy == 0.0));
    }

    #[test]
    fn failed_batch_preserves_counts_and_total() {
        let mut h = Histogram2d::new(-1.0, 1.0, 2, -1.0, 1.0, 2).unwrap();
        h.add(0.5, 0.5, 2.0).unwrap();
        let points = array![[-0.5, -0.5], [0.5, f64::NAN]];
        assert!(h.add_points(points.view(), None).is_err());
        assert_eq!(h.counts, array![[0.0, 0.0], [0.0, 2.0]]);
        assert_eq!(h.samples, 2.0);
    }

    #[test]
    fn isolated_low_density_bin_keeps_a_finite_energy() {
        let mut h = Histogram2d::new(0.0, 2e-100, 2, 0.0, 1.0, 1).unwrap();
        h.add(0.5e-100, 0.5, 1e100).unwrap();
        h.add(1.5e-100, 0.5, 1e-250).unwrap();
        let fes = FreeEnergy::from_histogram(&h, 1.0).unwrap();
        let expected = 350.0 * 10.0_f64.ln();
        assert!((fes.f[(0, 1)].unwrap() - expected).abs() < 1e-12);
        assert!(FreeEnergy::from_histogram(&h, f64::MAX).is_err());
        let mut csv = Vec::new();
        fes.write_csv(&mut csv).unwrap();
        let body = String::from_utf8(csv).unwrap();
        let x: Vec<f64> = body
            .lines()
            .filter(|s| !s.is_empty() && !s.starts_with('#'))
            .map(|s| s.split_whitespace().next().unwrap().parse().unwrap())
            .collect();
        assert_eq!(x, fes.x_centers.to_vec());
    }

    #[test]
    fn rejects_nonuniform_histogram_edges() {
        let mut one = Histogram1d::new(0.0, 1.0, 4).unwrap();
        one.edges[1] = 0.1;
        assert!(one.add(0.2, 1.0).is_err());

        let mut two = Histogram2d::new(0.0, 1.0, 4, 0.0, 1.0, 4).unwrap();
        two.x_edges[1] = 0.1;
        assert!(two.blur(0.0).is_err());
    }

    #[test]
    fn rejects_overflowing_fes_coordinate_padding() {
        let points = array![[-f64::MAX, 0.0], [f64::MAX, 0.0]];
        assert!(fes_from_points(points.view(), 4, 4, 1.0, 0.05, None).is_err());
    }

    #[test]
    fn rejects_overflowing_fes_bin_area() {
        let h = Histogram2d::new(-1e200, 1e200, 2, -1e200, 1e200, 2).unwrap();
        assert!(FreeEnergy::from_histogram(&h, 1.0).is_err());
    }

    #[test]
    fn rejects_unrepresentable_fes_density_normalization() {
        let mut overflowing = Histogram2d::new(-1e150, 1e150, 2, -1e150, 1e150, 2).unwrap();
        overflowing.samples = f64::MAX;
        assert!(FreeEnergy::from_histogram(&overflowing, 1.0).is_err());

        let mut underflowing = Histogram2d::new(0.0, 1e-150, 2, 0.0, 1e-150, 2).unwrap();
        underflowing.samples = 1e-100;
        assert!(FreeEnergy::from_histogram(&underflowing, 1.0).is_err());
    }

    #[test]
    fn rejects_overflowing_fes_density_values() {
        let mut h = Histogram2d::new(0.0, 1e-154, 2, 0.0, 1e-154, 2).unwrap();
        h.samples = 1.0;
        h.counts[(0, 0)] = 1.0;
        assert!(FreeEnergy::from_histogram(&h, 1.0).is_err());
    }

    #[test]
    fn rejects_inconsistent_histogram_sample_totals() {
        let mut one = Histogram1d::new(0.0, 1.0, 2).unwrap();
        one.samples = 1.0;
        assert!(one.add(0.5, 0.0).is_err());

        let mut two = Histogram2d::new(0.0, 1.0, 2, 0.0, 1.0, 2).unwrap();
        two.samples = 1.0;
        assert!(FreeEnergy::from_histogram(&two, 1.0).is_err());
    }

    #[test]
    fn fes_handles_constant_axes_without_padding() {
        let points = array![[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]];
        let fes = fes_from_points(points.view(), 4, 4, 1.0, 0.0, None)
            .expect("constant axes have a valid minimal span");
        assert!(fes.x_centers.iter().all(|value| value.is_finite()));
        assert!(fes.y_centers.iter().all(|value| value.is_finite()));
        assert!(fes.rho.iter().any(|&value| value > 0.0));

        let extreme = array![[f64::MAX, 0.0], [f64::MAX, 0.0]];
        assert!(fes_from_points(extreme.view(), 4, 4, 1.0, 0.0, None).is_ok());
    }

    #[test]
    fn fes_min_at_dense_bin() {
        let mut h = Histogram2d::new(-1.0, 1.0, 4, -1.0, 1.0, 4).unwrap();
        for _ in 0..50 {
            h.add(0.1, 0.1, 1.0).unwrap();
        }
        h.add(-0.8, -0.8, 1.0).unwrap();
        let fes = FreeEnergy::from_histogram(&h, 1.0).unwrap();
        let mut min_f = f64::INFINITY;
        let mut at = (0, 0);
        for iy in 0..4 {
            for ix in 0..4 {
                match fes.f[(iy, ix)] {
                    Some(f) if f < min_f => {
                        min_f = f;
                        at = (ix, iy);
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(min_f, 0.0);
        assert_eq!(at, (2, 2));
    }

    #[test]
    fn rejects_nonfinite_fes_inputs() {
        assert!(Histogram1d::new(f64::NAN, 1.0, 4).is_err());
        assert!(Histogram2d::new(0.0, f64::NAN, 4, 0.0, 1.0, 4).is_err());
        let points = array![[0.0, f64::NAN], [1.0, 0.0]];
        assert!(fes_from_points(points.view(), 4, 4, 1.0, 0.05, None).is_err());
        let points = array![[0.0, 0.0], [1.0, 1.0]];
        assert!(fes_from_points(points.view(), 4, 4, 0.0, 0.05, None).is_err());
        assert!(fes_from_points(points.view(), 4, 4, 1.0, -0.1, None).is_err());
    }

    #[test]
    fn rejects_invalid_fes_constructor_parameters() {
        let h = Histogram2d::new(0.0, 1.0, 2, 0.0, 1.0, 2).unwrap();
        for kt in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(FreeEnergy::from_histogram(&h, kt).is_err());
        }
        assert!(FreeEnergy::from_histogram_blurred(&h, 1.0, -1.0).is_err());
        assert!(FreeEnergy::from_histogram_blurred(&h, 1.0, f64::NAN).is_err());
        assert!(h.blur(-1.0).is_err());
        assert!(h.blur(f64::MAX).is_err());
    }

    #[test]
    fn rejects_mutated_histogram_state() {
        let mut negative = Histogram2d::new(0.0, 1.0, 2, 0.0, 1.0, 2).unwrap();
        negative.counts[(0, 0)] = -1.0;
        assert!(negative.blur(1.0).is_err());
        assert!(FreeEnergy::from_histogram(&negative, 1.0).is_err());

        let mut nonfinite = Histogram2d::new(0.0, 1.0, 2, 0.0, 1.0, 2).unwrap();
        nonfinite.samples = f64::NAN;
        assert!(nonfinite.blur(1.0).is_err());

        let mut bad_edges = Histogram2d::new(0.0, 1.0, 2, 0.0, 1.0, 2).unwrap();
        bad_edges.x_edges[1] = bad_edges.x_edges[0];
        assert!(bad_edges.blur(1.0).is_err());
    }

    #[test]
    fn rejects_mutated_histogram1d_state_and_overflow() {
        let mut h = Histogram1d::new(0.0, 1.0, 2).unwrap();
        h.add(0.5, f64::MAX).unwrap();
        let before = h.clone();
        assert!(h.add(0.5, f64::MAX).is_err());
        assert_eq!(h.samples, before.samples);
        assert_eq!(h.counts, before.counts);

        let mut malformed = Histogram1d::new(0.0, 1.0, 2).unwrap();
        malformed.edges[1] = malformed.edges[0];
        assert!(malformed.add(0.5, 1.0).is_err());
        let mut csv = Vec::new();
        assert!(malformed.write_csv(&mut csv, "# cn count").is_err());
    }

    #[test]
    fn rejects_histogram2d_accumulation_overflow_transactionally() {
        let mut h = Histogram2d::new(0.0, 1.0, 2, 0.0, 1.0, 2).unwrap();
        h.add(0.5, 0.5, f64::MAX).unwrap();
        let before = h.clone();
        assert!(h.add(0.5, 0.5, f64::MAX).is_err());
        assert_eq!(h.samples, before.samples);
        assert_eq!(h.counts, before.counts);

        let mut batch = Histogram2d::new(0.0, 1.0, 2, 0.0, 1.0, 2).unwrap();
        assert!(
            batch
                .add_points(
                    array![[0.5, 0.5], [0.5, 0.5]].view(),
                    Some(array![f64::MAX, f64::MAX].view())
                )
                .is_err()
        );
        assert_eq!(batch.samples, 0.0);
        assert_eq!(batch.counts.sum(), 0.0);
    }

    #[test]
    fn rejects_mismatched_histogram_weights() {
        let mut h1 = Histogram1d::new(0.0, 1.0, 2).unwrap();
        assert!(
            h1.add_many(array![0.1, 0.2].view(), Some(array![1.0].view()))
                .is_err()
        );

        let mut h2 = Histogram2d::new(0.0, 1.0, 2, 0.0, 1.0, 2).unwrap();
        assert!(
            h2.add_points(
                array![[0.1, 0.1], [0.2, 0.2]].view(),
                Some(array![1.0].view())
            )
            .is_err()
        );
        assert!(h2.add_points(array![[0.1]].view(), None).is_err());
    }

    #[test]
    fn rejects_invalid_histogram_samples_and_weights() {
        let mut h1 = Histogram1d::new(0.0, 1.0, 2).unwrap();
        assert!(h1.add(f64::NAN, 1.0).is_err());
        assert!(h1.add(0.5, -1.0).is_err());
        assert!(
            h1.add_many(array![0.5].view(), Some(array![f64::NAN].view()))
                .is_err()
        );

        let mut h2 = Histogram2d::new(0.0, 1.0, 2, 0.0, 1.0, 2).unwrap();
        assert!(h2.add(0.5, f64::INFINITY, 1.0).is_err());
        assert!(
            h2.add_points(array![[0.5, 0.5]].view(), Some(array![-1.0].view()))
                .is_err()
        );
    }

    #[test]
    fn cn_of_dimer() {
        let pos = array![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [10.0, 0.0, 0.0]];
        let cn = coordination_numbers(pos.view(), 1.5).unwrap();
        assert_eq!(cn[0], 1.0);
        assert_eq!(cn[1], 1.0);
        assert_eq!(cn[2], 0.0);
        let h = coordination_histogram(pos.view(), 1.5, 12).unwrap();
        let mut buf = Vec::new();
        h.write_cn_csv(&mut buf).unwrap();
        let s = String::from_utf8(buf).unwrap();
        assert!(s.starts_with("# cn count\n"));
        assert!(s.contains("0 1\n"));
        assert!(s.contains("1 2\n"));
    }

    #[test]
    fn joint_hist_bins_identity_pairs_on_the_diagonal() {
        let pts = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let d = crate::pairwise_euclid(pts.view()).unwrap();
        let (h, frac) =
            joint_pairwise_hist(d.view(), d.view(), 4, 4, Some(2.0), Some(2.0), None).unwrap();
        assert!(frac < 1e-12);
        assert!(h.samples > 0.0);
        let mut off = 0.0;
        for ix in 0..4 {
            for iy in 0..4 {
                if ix != iy {
                    off += h.counts[(iy, ix)];
                }
            }
        }
        assert!(off < 1e-12);
        let mut buf = Vec::new();
        h.write_joint(&mut buf, true).unwrap();
        let s = String::from_utf8(buf).unwrap();
        assert!(s.starts_with("# D d n\n"));
    }

    #[test]
    fn rejects_invalid_coordination_inputs() {
        let pos = array![[0.0, 0.0], [f64::NAN, 1.0]];
        assert!(coordination_numbers(pos.view(), 1.0).is_err());
        assert!(coordination_numbers(array![[0.0], [1.0]].view(), -1.0).is_err());
        assert!(coordination_numbers(array![[0.0], [1.0]].view(), f64::NAN).is_err());
        assert!(coordination_numbers(array![[1.0e200], [0.0]].view(), 1.0).is_err());
    }

    #[test]
    fn blur_spreads_mass_into_empty_bins() {
        let mut h = Histogram2d::new(0.0, 2.0, 2, 0.0, 2.0, 2).unwrap();
        h.add(0.5, 0.5, 1.0).unwrap();
        let sharp = FreeEnergy::from_histogram(&h, 1.0).unwrap();
        let soft = FreeEnergy::from_histogram_blurred(&h, 1.0, 1.0).unwrap();
        assert_eq!(sharp.f[(0, 1)], None);
        assert!(soft.rho[(0, 1)] > 0.0);
        assert!(soft.f[(0, 1)].is_some());
    }

    #[test]
    fn connected_body_drops_a_detached_island() {
        let mut h = Histogram2d::new(0.0, 3.0, 3, 0.0, 3.0, 3).unwrap();
        h.add(0.5, 0.5, 10.0).unwrap();
        h.add(0.5, 1.5, 10.0).unwrap();
        h.add(2.5, 2.5, 1.0).unwrap();
        let mut fes = FreeEnergy::from_histogram(&h, 1.0).unwrap();
        assert!(fes.f[(2, 2)].is_some());
        fes.connected_body(0.05).unwrap();
        assert!(fes.f[(0, 0)].is_some());
        assert!(fes.f[(1, 0)].is_some());
        assert_eq!(fes.f[(2, 2)], None);
    }

    #[test]
    fn connected_body_puts_an_empty_hole_at_the_highest_free_energy() {
        // A closed ring of bins with 1 to 128 samples and nothing inside.
        let ring = [
            (0, 0),
            (0, 1),
            (0, 2),
            (1, 2),
            (2, 2),
            (2, 1),
            (2, 0),
            (1, 0),
        ];
        let mut h = Histogram2d::new(0.0, 3.0, 3, 0.0, 3.0, 3).unwrap();
        for (k, (iy, ix)) in ring.into_iter().enumerate() {
            let samples = 2.0_f64.powi(k as i32);
            h.add(ix as f64 + 0.5, iy as f64 + 0.5, samples).unwrap();
        }
        let mut fes = FreeEnergy::from_histogram(&h, 1.0).unwrap();
        let sampled = fes.f.clone();
        assert_eq!(sampled[(1, 1)], None);
        fes.connected_body(0.001).unwrap();
        for (iy, ix) in ring {
            assert_eq!(fes.f[(iy, ix)], sampled[(iy, ix)]);
        }
        assert_eq!(fes.f[(1, 1)], sampled[(0, 0)]);
        assert!((fes.f[(1, 1)].unwrap() - 128.0_f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn half_density_invert() {
        let mut h = Histogram2d::new(0.0, 2.0, 2, 0.0, 2.0, 2).unwrap();
        h.add(0.5, 0.5, 1.0).unwrap();
        h.add(0.5, 0.5, 1.0).unwrap();
        h.add(1.5, 1.5, 1.0).unwrap();
        let fes = FreeEnergy::from_histogram(&h, 1.0).unwrap();
        assert_eq!(fes.f[(0, 0)], Some(0.0));
        assert_eq!(fes.f[(0, 1)], None);
        assert_eq!(fes.f[(1, 0)], None);
        let f11 = fes.f[(1, 1)].unwrap();
        assert!((f11 - 0.5_f64.ln().abs()).abs() < 1e-12);
        assert!((fes.rho[(0, 0)] - 2.0 / 3.0).abs() < 1e-12);
        assert!((fes.rho[(1, 1)] - 1.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn rejects_invalid_fes_postprocessing_parameters() {
        let mut h = Histogram2d::new(0.0, 1.0, 2, 0.0, 1.0, 2).unwrap();
        h.add(0.25, 0.25, 1.0).unwrap();
        let mut fes = FreeEnergy::from_histogram(&h, 1.0).unwrap();
        assert!(fes.clip(-1.0).is_err());
        assert!(fes.clip(f64::NAN).is_err());
        assert!(fes.connected_body(-1.0).is_err());
        assert!(fes.connected_body(f64::NAN).is_err());
    }

    #[test]
    fn rejects_mutated_free_energy_state() {
        let h = Histogram2d::new(0.0, 1.0, 2, 0.0, 1.0, 2).unwrap();

        let mut malformed = FreeEnergy::from_histogram(&h, 1.0).unwrap();
        malformed.f = Array2::from_elem((1, 1), Some(0.0));
        assert!(malformed.clip(1.0).is_err());
        assert!(malformed.connected_body(0.5).is_err());

        let mut nonfinite = FreeEnergy::from_histogram(&h, 1.0).unwrap();
        nonfinite.rho[(0, 0)] = f64::NAN;
        let mut csv = Vec::new();
        assert!(nonfinite.write_csv(&mut csv).is_err());
        let mut svg = Vec::new();
        assert!(nonfinite.write_svg_scaled(&mut svg, 100, 100, 2.0).is_err());

        let valid = FreeEnergy::from_histogram(&h, 1.0).unwrap();
        assert!(valid.write_svg_scaled(&mut svg, 100, 100, 0.0).is_err());
    }
}

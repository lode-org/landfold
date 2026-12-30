//! A Lennard-Jones potential minimized through the eindir objective that
//! rgpot exports, by the same `rgmin::minimize_method` entry point the crate
//! uses in `cg::minimize_with`.

use std::ffi::CStr;
use std::io::Write;
use std::os::raw::c_void;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use eindir_core::ffi::EindirObjectiveWrapper;
use eindir_core::{Gradient, Objective};
use ndarray::Array1;
use rgpot_core::eindir::{
    rgpot_eindir_abi_stamp, rgpot_potential_eval_counts, rgpot_potential_free_eindir,
    rgpot_potential_new_eindir,
};
use rgpot_core::status::rgpot_status_t;
use rgpot_core::tensor::rgpot_tensor_owned_cpu_f64_2d;
use rgpot_core::types::rgpot_force_input_t;
use rgpot_core::version::{rgpot_source_revision, rgpot_version};

/// Published energies from Table I of Wales and Doye, J. Phys. Chem. A 101
/// (1997) 5111, doi:10.1021/jp970984n. The potential is
/// 4*epsilon*[(sigma/r)^12 - (sigma/r)^6] with epsilon = sigma = 1, and the
/// table header is Energy/epsilon.
const DIMER_ENERGY: &str = "-1.000000";
const ICOSAHEDRON_ENERGY: &str = "-44.326801";

#[test]
fn the_lockfile_names_one_eindir_core() {
    let lock = include_str!("../Cargo.lock");
    let packages: Vec<&str> = lock
        .split("[[package]]")
        .filter(|block| block.contains("\nname = \"eindir-core\"\n"))
        .collect();
    assert_eq!(
        packages.len(),
        1,
        "Cargo.lock names eindir-core more than once"
    );
    let version = packages[0]
        .lines()
        .find_map(|line| line.strip_prefix("version = \"")?.strip_suffix('"'))
        .expect("the lock states a version of eindir-core");
    assert_eq!(c_string(eindir_core::ffi::eindir_core_version()), version);
}

#[test]
fn lennard_jones_dimer_reaches_the_published_energy() {
    // The start sits away from the pair minimum 2^(1/6), so the minimizer
    // has to move.
    let start = vec![0.0, 0.0, 0.0, 1.5, 0.0, 0.0];
    let separation = 2.0_f64.powf(1.0 / 6.0);
    let exact = [0.0, 0.0, 0.0, separation, 0.0, 0.0];
    let (exact_energy, exact_force) = pair_energy_and_force(&exact);
    assert_eq!(published(exact_energy, DIMER_ENERGY), DIMER_ENERGY);
    let exact_force = exact_force
        .iter()
        .map(|component| component.abs())
        .fold(0.0, f64::max);
    let component_floor = dimer_gradient_floor();
    assert!(
        exact_force <= component_floor,
        "force at 2^(1/6) is {exact_force}, above the energy floor {component_floor}"
    );
    let outcome = minimize(&start, component_floor);
    assert_ne!(
        published(outcome.start_energy, DIMER_ENERGY),
        DIMER_ENERGY,
        "the start is already the published minimum"
    );
    check_outcome(
        &outcome,
        DIMER_ENERGY,
        "lennard-jones-dimer",
        component_floor,
    );
}

#[test]
fn lennard_jones_icosahedron_reaches_the_published_energy() {
    // Twelve vertices are the cyclic permutations of (0, ±1, ±φ), plus the
    // center. Edges of that embedding have length 2, and the scale puts those
    // edges at the pair minimum. The radial distances still differ, so the
    // minimizer has to relax the cluster.
    let start = icosahedron();
    assert_eq!(start.len(), 39);
    let component_floor = dimer_gradient_floor();
    let outcome = minimize(&start, component_floor);
    check_outcome(
        &outcome,
        ICOSAHEDRON_ENERGY,
        "lennard-jones-13",
        component_floor,
    );
}

struct Outcome {
    start_energy: f64,
    energy: f64,
    largest_gradient: f64,
    calls: u64,
    computed: u64,
    converged: bool,
    grad_norm: f64,
    force_gap: f64,
    status: String,
    steps: usize,
    evals: usize,
    json: String,
}

fn check_outcome(outcome: &Outcome, published_energy: &str, run_id: &str, gtol: f64) {
    assert!(
        outcome.converged,
        "{run_id} did not meet the gradient tolerance {gtol}: status {} steps {} energy {} largest {} grad_norm {} evals {}",
        outcome.status,
        outcome.steps,
        outcome.energy,
        outcome.largest_gradient,
        outcome.grad_norm,
        outcome.evals
    );
    assert_eq!(
        published(outcome.energy, published_energy),
        published_energy,
        "minimized energy {}",
        outcome.energy
    );
    assert!(
        outcome.largest_gradient <= gtol,
        "largest gradient component {} above the energy floor {gtol}",
        outcome.largest_gradient
    );
    assert_eq!(
        outcome.force_gap, 0.0,
        "the eindir gradient is not the negative of the force"
    );
    assert_eq!(
        outcome.calls, outcome.computed,
        "the callback count and the potential record disagree"
    );
    assert!(outcome.computed > 0, "the potential was not called");

    let value = serde_json::from_str::<serde_json::Value>(&outcome.json).expect("json");
    let again = landfold::Provenance::from_json(&value).expect("record");
    assert_eq!(again.to_json(), value);
    assert_eq!(again.run_id, run_id);
    assert_eq!(again.engine_id, "rgpot");
    assert_eq!(again.protocol_family, "rgpot.potentials");
    assert_eq!(
        again.eindir_revision.as_deref(),
        Some(landfold::EINDIR_REVISION)
    );
    let engine = again.engine.as_ref().expect("engine stamp");
    assert_eq!(engine.rgpot_name.as_deref(), Some("lennard-jones"));
    assert_eq!(
        engine.rgpot_version.as_deref(),
        Some(c_string(rgpot_version()).as_str())
    );
    let stamp = rgpot_eindir_abi_stamp();
    assert_eq!(u32::from(again.abi_major), stamp.abi_major);
    assert_eq!(u32::from(again.abi_minor), stamp.abi_minor);
    assert_eq!(again.abi_layout_revision, stamp.objective_layout);
    assert_eq!(u32::from(again.dlpack_major), stamp.dlpack_major);
    assert_eq!(u32::from(again.dlpack_minor), stamp.dlpack_minor);
    again
        .check_compatible()
        .expect("compatible with this build");
}

fn minimize(start: &[f64], gtol: f64) -> Outcome {
    let calls = AtomicU64::new(0);
    let n_atoms = start.len() / 3;
    let atomic_numbers = vec![1_i32; n_atoms];
    let pot = unsafe {
        rgpot_potential_new_eindir(
            lennard_jones,
            (&calls as *const AtomicU64).cast::<c_void>().cast_mut(),
            None,
            n_atoms,
            atomic_numbers.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
        )
    };
    assert!(!pot.is_null(), "rgpot_potential_new_eindir returned null");
    let _guard = PotentialGuard(pot);
    let objective = unsafe { EindirObjectiveWrapper::new(&(*pot).base) };
    let initial = Array1::from_vec(start.to_vec());
    let start_energy = Objective::eval(&objective, initial.view());
    // Same entry point, L-BFGS, and Brent settings as
    // tests/eindir_objective_contract.rs. `gtol` is the Euclidean norm of a
    // gradient whose every component is the force one ulp of the dimer energy
    // can still hide. The stop uses that norm, and a tighter request lies in
    // a flat f64 value, so the line search stops while a gradient remains.
    let gtol = gtol * (start.len() as f64).sqrt();
    let report = rgmin::minimize_method(
        &objective,
        initial,
        &rgmin::Control::default()
            .with_maxiter(100)
            .with_gtol(gtol)
            .with_istep(0.1)
            .with_maxmove(f64::INFINITY),
        rgmin::Method::lbfgs(),
        rgmin::LineSearch::brent(40, 1e-12),
    )
    .expect("rgmin minimizes the exported potential");
    let gradient = report
        .grad
        .clone()
        .unwrap_or_else(|| Gradient::grad(&objective, report.coords.view()));
    let largest_gradient = gradient
        .iter()
        .map(|component| component.abs())
        .fold(0.0, f64::max);
    let coords = report.coords.as_slice().expect("contiguous coordinates");
    let (_pair_energy, force) = pair_energy_and_force(coords);
    let mut force_gap = 0.0_f64;
    for (component, force_component) in gradient.iter().zip(&force) {
        force_gap = force_gap.max((component + force_component).abs());
    }
    let floor = energy_floor(coords, gradient.as_slice().expect("gradient"), report.value);
    assert!(
        largest_gradient <= floor,
        "largest gradient {largest_gradient} still moves the f64 energy (floor {floor})"
    );
    let mut counts = rgpot_core::eindir::rgpot_eval_counts_t::default();
    let status = unsafe { rgpot_potential_eval_counts(pot, &mut counts) };
    assert_eq!(status, rgpot_status_t::RGPOT_SUCCESS);
    let json = provenance(start).to_json().to_string();
    Outcome {
        start_energy,
        energy: report.value,
        largest_gradient,
        calls: calls.load(Ordering::Relaxed),
        computed: counts.computed,
        converged: report.converged,
        grad_norm: report.grad_norm,
        force_gap,
        status: format!("{:?}", report.status),
        steps: report.steps,
        evals: report.evals,
        json,
    }
}

fn provenance(start: &[f64]) -> landfold::Provenance {
    let stamp = rgpot_eindir_abi_stamp();
    let version = c_string(rgpot_version());
    assert!(version.starts_with("4.1."), "rgpot version {version}");
    let revision = c_string(rgpot_source_revision());
    let build_identity = if revision.is_empty() {
        version.clone()
    } else {
        format!("{version} {revision}")
    };
    let mut record = landfold::Provenance::new_with_eindir_revision(
        if start.len() == 6 {
            "lennard-jones-dimer"
        } else {
            "lennard-jones-13"
        },
        digest(start),
        "rgpot",
        "rgpot.potentials",
        1,
        0,
        stamp.objective_layout,
        u16::try_from(stamp.dlpack_major).expect("dlpack major fits"),
        u16::try_from(stamp.dlpack_minor).expect("dlpack minor fits"),
        landfold::EINDIR_REVISION,
    )
    .expect("provenance accepts the eindir stamp");
    record.abi_minor = u16::try_from(stamp.abi_minor).expect("abi minor fits");
    record.engine = Some(landfold::EngineCompatibility {
        schema: landfold::EON_COMPATIBILITY_SCHEMA.into(),
        engine_id: record.engine_id.clone(),
        protocol_family: record.protocol_family.clone(),
        protocol_major: record.protocol_major,
        protocol_minor: record.protocol_minor,
        abi_major: record.abi_major,
        abi_minor: record.abi_minor,
        layout_revision: record.abi_layout_revision,
        build_identity,
        readcon_spec_version: None,
        readcon_min_version: None,
        eon_schema_min_version: None,
        rgpycrumbs_min_version: None,
        chemparseplot_min_version: None,
        rgpot_name: Some("lennard-jones".into()),
        rgpot_version: Some(version),
    });
    record.validate().expect("filled record");
    record
}

struct PotentialGuard(*mut rgpot_core::eindir::rgpot_potential_t);

impl Drop for PotentialGuard {
    fn drop(&mut self) {
        unsafe { rgpot_potential_free_eindir(self.0) };
    }
}

/// Energy and forces of the Lennard-Jones pair sum.
///
/// The force is the negative gradient of the pair energy. rgpot stores the
/// eindir gradient as the negative of that force, which is the derivative
/// the minimizer descends.
unsafe extern "C" fn lennard_jones(
    user_data: *mut c_void,
    input: *const rgpot_force_input_t,
    output: *mut rgpot_core::types::rgpot_force_out_t,
) -> rgpot_status_t {
    if user_data.is_null() || input.is_null() || output.is_null() {
        return rgpot_status_t::RGPOT_INVALID_PARAMETER;
    }
    let calls = unsafe { &*user_data.cast::<AtomicU64>() };
    calls.fetch_add(1, Ordering::Relaxed);
    let input = unsafe { &*input };
    let Some(n_atoms) = (unsafe { input.n_atoms() }) else {
        return rgpot_status_t::RGPOT_INVALID_PARAMETER;
    };
    if input.positions.is_null() {
        return rgpot_status_t::RGPOT_INVALID_PARAMETER;
    }
    let positions = unsafe {
        std::slice::from_raw_parts((*input.positions).dl_tensor.data.cast::<f64>(), n_atoms * 3)
    };
    let (energy, forces) = pair_energy_and_force(positions);
    let tensor = unsafe { rgpot_tensor_owned_cpu_f64_2d(forces.as_ptr(), n_atoms as i64, 3) };
    if tensor.is_null() {
        return rgpot_status_t::RGPOT_INTERNAL_ERROR;
    }
    let output = unsafe { &mut *output };
    output.forces = tensor;
    output.energy = energy;
    output.variance = 0.0;
    rgpot_status_t::RGPOT_SUCCESS
}

/// Force at which a Newton step changes the dimer energy by one ulp.
///
/// The line search compares energies. Once the residual force is below this,
/// those energies are the same f64 value and a tighter gradient request does
/// not move the atoms.
fn dimer_gradient_floor() -> f64 {
    let separation = 2.0_f64.powf(1.0 / 6.0);
    let exact = [0.0, 0.0, 0.0, separation, 0.0, 0.0];
    let (energy, force) = pair_energy_and_force(&exact);
    let delta = separation * f64::EPSILON.sqrt();
    let mut shifted = exact;
    shifted[3] += delta;
    let (_shifted_energy, shifted_force) = pair_energy_and_force(&shifted);
    let curvature = ((shifted_force[3] - force[3]) / delta).abs();
    (2.0 * curvature * energy.abs() * f64::EPSILON).sqrt()
}

/// Largest force the pair curvature still hides inside one ulp of `energy`.
fn energy_floor(coords: &[f64], gradient: &[f64], energy: f64) -> f64 {
    let (axis, slope) = gradient
        .iter()
        .enumerate()
        .fold((0, 0.0_f64), |best, (i, g)| {
            if g.abs() > best.1 { (i, g.abs()) } else { best }
        });
    if slope == 0.0 {
        return 0.0;
    }
    let delta = coords[axis].abs().max(1.0) * f64::EPSILON.sqrt();
    let mut shifted = coords.to_vec();
    shifted[axis] += delta;
    let (_energy, force) = pair_energy_and_force(&shifted);
    let curvature = ((-force[axis] - gradient[axis]) / delta).abs();
    (2.0 * curvature * energy.abs() * f64::EPSILON).sqrt()
}

fn pair_energy_and_force(positions: &[f64]) -> (f64, Vec<f64>) {
    let n_atoms = positions.len() / 3;
    let mut energy = 0.0;
    let mut force = vec![0.0; positions.len()];
    for i in 0..n_atoms {
        for j in (i + 1)..n_atoms {
            let mut delta = [0.0; 3];
            let mut distance_sq = 0.0;
            for axis in 0..3 {
                delta[axis] = positions[3 * i + axis] - positions[3 * j + axis];
                distance_sq += delta[axis] * delta[axis];
            }
            let inverse_sq = 1.0 / distance_sq;
            let inverse_sixth = inverse_sq * inverse_sq * inverse_sq;
            let inverse_twelfth = inverse_sixth * inverse_sixth;
            energy += 4.0 * (inverse_twelfth - inverse_sixth);
            let scale = 24.0 * (2.0 * inverse_twelfth - inverse_sixth) * inverse_sq;
            for axis in 0..3 {
                let component = scale * delta[axis];
                force[3 * i + axis] += component;
                force[3 * j + axis] -= component;
            }
        }
    }
    (energy, force)
}

fn icosahedron() -> Vec<f64> {
    let phi = 0.5 * (1.0 + 5.0_f64.sqrt());
    let mut coords = vec![0.0, 0.0, 0.0];
    for seed in [[0.0, 1.0, phi], [1.0, phi, 0.0], [phi, 0.0, 1.0]] {
        let nonzero: Vec<usize> = (0..3).filter(|&axis| seed[axis] != 0.0).collect();
        for signs in 0..4 {
            let mut point = seed;
            if signs & 1 != 0 {
                point[nonzero[0]] = -point[nonzero[0]];
            }
            if signs & 2 != 0 {
                point[nonzero[1]] = -point[nonzero[1]];
            }
            coords.extend_from_slice(&point);
        }
    }
    let pair_minimum = 2.0_f64.powf(1.0 / 6.0);
    let scale = pair_minimum / 2.0;
    for value in &mut coords {
        *value *= scale;
    }
    coords
}

fn published(value: f64, text: &str) -> String {
    let places = text
        .split('.')
        .nth(1)
        .map(str::len)
        .expect("a decimal energy");
    format!("{value:.places$}")
}

fn digest(coords: &[f64]) -> String {
    let mut bytes = Vec::with_capacity(coords.len() * 8);
    for value in coords {
        bytes.extend(value.to_le_bytes());
    }
    let mut child = Command::new("sha256sum")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("sha256sum");
    child.stdin.as_mut().unwrap().write_all(&bytes).unwrap();
    drop(child.stdin.take());
    let output = child.wait_with_output().expect("sha256sum output");
    assert!(output.status.success(), "sha256sum failed");
    let text = String::from_utf8(output.stdout).expect("sha256sum text");
    let hex = text.split_whitespace().next().expect("sha256sum digest");
    assert_eq!(hex.len(), 64, "{text}");
    format!("sha256:{hex}")
}

fn c_string(ptr: *const std::ffi::c_char) -> String {
    assert!(!ptr.is_null());
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .expect("utf-8 version")
        .to_owned()
}

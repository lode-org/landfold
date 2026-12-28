use eindir_core::Objective;
use landfold::provenance::Provenance;
use landfold::{ChiObjective, Stress, Transfer, pairwise_euclid};
use ndarray::array;

#[test]
fn rgmin_consumes_landfold_objective_with_rgpot_provenance() {
    let points = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let distances = pairwise_euclid(points.view()).expect("finite source distances");
    let stress = Stress::new(
        distances.clone(),
        distances,
        Transfer::identity(),
        0.0,
        None,
        None,
    )
    .expect("valid stress state");
    let objective = ChiObjective::new(&stress, 2);
    let linked = eindir_core::ffi::eindir_core_abi_stamp();
    let provenance = Provenance::new_with_eindir_revision(
        "rgpot-run-42",
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "rgpot",
        "rgpot.potentials",
        1,
        0,
        linked.objective_layout,
        1,
        0,
        landfold::EINDIR_REVISION,
    )
    .expect("valid rgpot provenance");
    let initial = ndarray::Array1::from_iter(points.iter().copied());
    let report = rgmin::minimize_method(
        &objective,
        initial,
        &rgmin::Control::default()
            .with_maxiter(40)
            .with_gtol(1e-10)
            .with_istep(0.1)
            .with_maxmove(f64::INFINITY),
        rgmin::Method::lbfgs(),
        rgmin::LineSearch::brent(40, 1e-12),
    )
    .expect("rgmin should consume the eindir objective contract");

    assert_eq!(Objective::dim(&objective), 6);
    assert!(report.value.is_finite());
    assert!(report.value < 1e-10);
    assert_eq!(provenance.engine_id, "rgpot");
    assert_eq!(provenance.check_compatible(), Ok(()));
}

#[test]
fn the_build_knows_the_commit_of_the_locked_eindir() {
    let revision = landfold::EINDIR_REVISION;
    assert!(
        revision.len() == 40 && revision.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "{revision}: build.rs found no commit for the eindir-core in Cargo.lock"
    );
}

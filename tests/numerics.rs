//! Numerical invariants shared by the embedding and its plotted field.

use approx::assert_relative_eq;
use landfold::axis::axis_embed;
use landfold::fieldgp::{basin_coordinate, fit_imq_map, predict_imq};
use landfold::metric::{Dot, Metric, Periodic, Sphere, Stretch};
use landfold::pairwise::pairwise_euclid;
use ndarray::array;

#[test]
fn axis_and_basin_agree_on_strided_points_at_extreme_scales() {
    for scale in [1.0e-200, 1.0, 1.0e200] {
        let columns = array![[0.0, 3.0, 6.0], [0.0, 4.0, 8.0]] * scale;
        let points = columns.t();
        let (a, b) = (points.row(0), points.row(2));
        let (axis, model) = axis_embed(points, a, b, 1).unwrap();
        let xi = basin_coordinate(points, a, b).unwrap();
        let distances = pairwise_euclid(points).unwrap();
        assert_relative_eq!(model.gap / scale, 10.0, epsilon = 2e-14);
        assert_relative_eq!(distances[(0, 1)] / scale, 5.0, epsilon = 1e-14);
        for (i, want) in [0.0, 0.5, 1.0].into_iter().enumerate() {
            assert_relative_eq!(axis[(i, 0)], want, epsilon = 2e-15);
            assert_eq!(xi[i], want);
        }
    }
}

#[test]
fn basin_ratio_is_defined_when_even_the_gap_overflows() {
    let p = array![[-f64::MAX], [0.0], [f64::MAX]];
    let xi = basin_coordinate(p.view(), p.row(0), p.row(2)).unwrap();
    assert_eq!(xi, array![0.0, 0.5, 1.0]);
    assert!(basin_coordinate(array![[f64::NAN]].view(), p.row(0), p.row(2)).is_err());
}

#[test]
fn metrics_keep_the_small_part_of_a_contrast() {
    let dot = Dot.dist(&[1e18, 0.25, -1e18], &[1.0; 3]).unwrap();
    assert_eq!(dot, -0.25_f64.ln());
    let sphere = Sphere::new(vec![std::f64::consts::TAU]).unwrap();
    let tiny = 1.0e-12;
    assert_relative_eq!(
        sphere.dist(&[0.0], &[tiny]).unwrap() / tiny,
        1.0,
        epsilon = 1e-14
    );
    let periodic = Periodic::isotropic(1, 1e201).unwrap();
    assert_eq!(periodic.dist(&[0.0], &[1e200]).unwrap(), 1e200);
    let stretched = Stretch::new(vec![1e-200], 3.0).unwrap();
    assert_relative_eq!(
        stretched.dist(&[0.0], &[1e200]).unwrap() / 1e200,
        2.0,
        epsilon = 1e-14
    );
}

#[test]
fn gp_predictions_and_uncertainty_survive_a_change_of_length_unit() {
    let x = array![[0.0], [0.25], [0.75], [1.0]];
    let y = array![0.0, 0.5, 1.0, 0.125];
    let query = array![[-1.0], [0.25], [0.4], [1.0], [2.0]];
    let predict = |scale: f64| {
        let train = &x * scale;
        let star = &query * scale;
        let model = fit_imq_map(train.view(), y.view()).unwrap();
        predict_imq(&model, train.view(), y.view(), star.view()).unwrap()
    };
    let reference = predict(1.0);
    assert!(reference.var[0] > reference.var[1]);
    for scale in [1e-200, 1e200] {
        let fit = predict(scale);
        for i in 0..query.nrows() {
            assert_relative_eq!(fit.mean[i], reference.mean[i], epsilon = 5e-13);
            assert_relative_eq!(fit.var[i], reference.var[i], epsilon = 5e-13);
        }
    }
    let model = fit_imq_map(x.view(), y.view()).unwrap();
    let bad = array![[f64::NAN]];
    assert!(predict_imq(&model, x.view(), y.view(), bad.view()).is_err());
}

#[test]
fn stretch_inference_does_not_depend_on_descriptor_units() {
    let report = |scale: f64| {
        let points = array![[0., 0.], [1., 0.], [3., 0.], [4., 0.]] * scale;
        let transfer = landfold::Transfer::xsigmoid(2.5 * scale, 2., 4.).unwrap();
        landfold::suggest_alpha(points.view(), points.row(0), points.row(3), &transfer).unwrap()
    };
    let base = report(1.);
    for scale in [1e-200, 1., 1e200] {
        let r = report(scale);
        assert_eq!((r.n_within, r.n_between, r.n_used), (2, 4, 1));
        assert_relative_eq!(r.median_within / scale, 1., epsilon = 1e-14);
        assert_relative_eq!(r.median_between / scale, 3., epsilon = 1e-14);
        assert_relative_eq!(r.alpha_plugin, 0.5625, epsilon = 1e-14);
        assert_eq!(
            (r.alpha_lo, r.alpha, r.alpha_hi),
            (base.alpha_lo, base.alpha, base.alpha_hi)
        );
    }
}

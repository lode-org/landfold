//! Out-of-sample projection, farthest-point landmarks, and FES invert.

use std::path::PathBuf;
use std::process::Command;

use approx::assert_relative_eq;
use landfold::{
    Euclid, FreeEnergy, Histogram2d, IterOpts, ProjOpts, Transfer, coordination_histogram,
    embed_points, farthest_point, project_many, project_one,
};
use ndarray::array;

fn golden(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/goldens")
        .join(name)
}

fn landfold_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_landfold"))
}

fn scratch(label: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "landfold-{label}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn farthest_point_returns_k_distinct() {
    let pts = array![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0]
    ];
    let lm = farthest_point(pts.view(), &Euclid, 3, None, 0).unwrap();
    assert_eq!(lm.index.len(), 3);
    let mut s = lm.index.clone();
    s.sort_unstable();
    s.dedup();
    assert_eq!(s.len(), 3);
}

#[test]
fn project_recovers_held_out_corner() {
    // Square in the plane. Embed three corners; project the fourth.
    let all = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    let train = all.slice(ndarray::s![0..3, ..]);
    let mut opts = IterOpts {
        lowdim: 2,
        tfun_hd: Transfer::identity(),
        tfun_ld: Transfer::identity(),
        ..IterOpts::default()
    };
    opts.cg.maxiter = 40;
    let emb = embed_points(train, &Euclid, &opts).unwrap();
    let po = ProjOpts {
        gridw: 2.5,
        grid_coarse: 21,
        grid_fine: 41,
        cg_steps: 12,
        ..ProjOpts::default()
    };
    let q = project_one(&emb, all.row(3), &Euclid, &po).unwrap();
    let d = |i: usize| {
        let p = emb.low.row(i);
        ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2)).sqrt()
    };
    assert_relative_eq!(d(1), 1.0, epsilon = 0.2);
    assert_relative_eq!(d(2), 1.0, epsilon = 0.2);
    assert_relative_eq!(d(0), 2.0_f64.sqrt(), epsilon = 0.25);
}

#[test]
fn fes_minimum_sits_on_the_dense_bin() {
    let pts = array![
        [0.0, 0.0],
        [0.05, 0.0],
        [0.0, 0.05],
        [0.05, 0.05],
        [3.0, 3.0]
    ];
    let mut h = Histogram2d::new(-1.0, 4.0, 20, -1.0, 4.0, 20).unwrap();
    for i in 0..pts.nrows() {
        h.add(pts[(i, 0)], pts[(i, 1)], 1.0).unwrap();
    }
    let fes = FreeEnergy::from_histogram(&h, 1.0).unwrap();
    let mut best = f64::INFINITY;
    let mut ix = 0usize;
    let mut iy = 0usize;
    for y in 0..fes.f.nrows() {
        for x in 0..fes.f.ncols() {
            if fes.f[(y, x)].is_some_and(|v| v < best) {
                let v = fes.f[(y, x)].unwrap();
                best = v;
                ix = x;
                iy = y;
            }
        }
    }
    assert!(fes.x_centers[ix] < 1.0);
    assert!(fes.y_centers[iy] < 1.0);
    assert_relative_eq!(best, 0.0, epsilon = 1e-12);
}

#[test]
fn coordination_histogram_covers_zero_to_max() {
    let frame = array![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 0.87, 0.0],
        [0.5, 0.29, 0.82]
    ];
    let h = coordination_histogram(frame.view(), 1.5, 12).unwrap();
    assert_eq!(h.counts.len(), 13);
    assert!(h.counts.iter().sum::<f64>() > 0.0);
}

#[test]
fn proj_opts_from_cli_parses_grid() {
    let p = ProjOpts::from_cli("2.5,11,41").unwrap();
    assert_relative_eq!(p.gridw, 2.5);
    assert_eq!(p.grid_coarse, 11);
    assert_eq!(p.grid_fine, 41);
    assert_eq!(p.cg_steps, 0);
    assert!(ProjOpts::from_cli("1,2").is_err());
    assert!(ProjOpts::from_cli("nope").is_err());
}

#[test]
fn farthest_point_matches_square_golden() {
    let pts = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]];
    let lm = farthest_point(pts.view(), &Euclid, 3, None, 0).unwrap();
    let text = std::fs::read_to_string(golden("landmarks_square.txt")).unwrap();
    let want: Vec<usize> = text
        .lines()
        .find(|l| !l.starts_with('#') && !l.trim().is_empty())
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(lm.index, want);
}

#[test]
fn farthest_point_rejects_empty_or_too_many() {
    let pts = array![[0.0, 0.0], [1.0, 0.0]];
    assert!(farthest_point(pts.view(), &Euclid, 0, None, 0).is_err());
    assert!(farthest_point(pts.view(), &Euclid, 3, None, 0).is_err());
}

#[test]
fn farthest_point_weight_pulls_a_near_point() {
    let pts = array![[0.0, 0.0], [0.1, 0.0], [10.0, 0.0]];
    let w = array![1.0, 1000.0, 1.0];
    let lm = farthest_point(pts.view(), &Euclid, 2, Some(w.view()), 0).unwrap();
    assert_eq!(lm.index[0], 0);
    assert_eq!(lm.index[1], 1);
}

#[test]
fn project_many_matches_project_one() {
    let pts = array![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let mut opts = IterOpts {
        lowdim: 2,
        tfun_hd: Transfer::identity(),
        tfun_ld: Transfer::identity(),
        ..IterOpts::default()
    };
    opts.cg.maxiter = 20;
    let emb = embed_points(pts.view(), &Euclid, &opts).unwrap();
    let po = ProjOpts {
        gridw: 2.0,
        grid_coarse: 11,
        grid_fine: 21,
        cg_steps: 4,
        ..ProjOpts::default()
    };
    let many = project_many(&emb, pts.view(), &Euclid, &po).unwrap();
    for i in 0..pts.nrows() {
        let one = project_one(&emb, pts.row(i), &Euclid, &po).unwrap();
        assert_relative_eq!(many[(i, 0)], one[0], epsilon = 1e-12);
        assert_relative_eq!(many[(i, 1)], one[1], epsilon = 1e-12);
    }
}

#[test]
fn project_without_grid_uses_nearest_landmark() {
    let pts = array![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let mut opts = IterOpts {
        lowdim: 2,
        tfun_hd: Transfer::identity(),
        tfun_ld: Transfer::identity(),
        ..IterOpts::default()
    };
    opts.cg.maxiter = 10;
    let emb = embed_points(pts.view(), &Euclid, &opts).unwrap();
    let po = ProjOpts {
        gridw: 1.0,
        grid_coarse: 1,
        grid_fine: 1,
        cg_steps: 0,
        ..ProjOpts::default()
    };
    let q = project_one(&emb, pts.row(0), &Euclid, &po).unwrap();
    assert_relative_eq!(q[0], emb.low[(0, 0)], epsilon = 1e-15);
    assert_relative_eq!(q[1], emb.low[(0, 1)], epsilon = 1e-15);
}

#[test]
fn fes_csv_matches_half_density_golden() {
    let mut h = Histogram2d::new(0.0, 2.0, 2, 0.0, 2.0, 2).unwrap();
    h.add(0.5, 0.5, 1.0).unwrap();
    h.add(0.5, 0.5, 1.0).unwrap();
    h.add(1.5, 1.5, 1.0).unwrap();
    let fes = FreeEnergy::from_histogram(&h, 1.0).unwrap();
    let mut got = Vec::new();
    fes.write_csv(&mut got).unwrap();
    let want = std::fs::read_to_string(golden("fes_half_density.csv")).unwrap();
    assert_eq!(String::from_utf8(got).unwrap(), want);
    assert_relative_eq!(fes.f[(1, 1)].unwrap(), 2.0_f64.ln(), epsilon = 1e-12);
}

#[test]
fn fes_csv_with_provenance_round_trips_and_keeps_numeric_body() {
    let mut h = Histogram2d::new(0.0, 2.0, 2, 0.0, 2.0, 2).unwrap();
    h.add(0.5, 0.5, 1.0).unwrap();
    h.add(0.5, 0.5, 1.0).unwrap();
    h.add(1.5, 1.5, 1.0).unwrap();
    let fes = FreeEnergy::from_histogram(&h, 0.168).unwrap();
    let prov = landfold::Provenance::new_with_eindir_revision(
        "run-42",
        format!("sha256:{}", "a".repeat(64)),
        "rgpot",
        "eindir.objective",
        1,
        0,
        3,
        1,
        0,
        "b".repeat(40),
    )
    .unwrap();

    let mut plain = Vec::new();
    fes.write_csv(&mut plain).unwrap();
    let plain_str = String::from_utf8(plain).unwrap();

    let mut with_prov = Vec::new();
    fes.write_csv_with_provenance(&mut with_prov, Some(0.168), Some(&prov))
        .unwrap();
    let with_prov_str = String::from_utf8(with_prov).unwrap();

    // Numeric grid and `# x y F rho` suffix are byte-for-byte identical.
    assert!(with_prov_str.ends_with(&plain_str));

    let meta = landfold::parse_fes_csv_header(&with_prov_str).unwrap();
    assert_eq!(meta.schema.as_deref(), Some(landfold::FES_SCHEMA));
    assert_relative_eq!(meta.kt.unwrap(), 0.168, epsilon = 1e-15);
    assert_eq!(meta.provenance.as_ref(), Some(&prov));
}

/// The placed rectangles of an SVG in drawing order, as left edge, top edge,
/// width, height and colour. The background has no position.
fn svg_cells(svg: &str) -> Vec<([f64; 4], [i32; 3])> {
    let attribute = |tag: &str, name: &str| -> String {
        let start = tag.find(&format!(" {name}=\"")).expect("attribute") + name.len() + 3;
        tag[start..].split('"').next().unwrap().to_string()
    };
    svg.lines()
        .filter(|tag| tag.starts_with("<rect x="))
        .map(|tag| {
            let box_ = ["x", "y", "width", "height"].map(|a| attribute(tag, a).parse().unwrap());
            let fill = attribute(tag, "fill");
            let mut rgb = fill
                .trim_start_matches("rgb(")
                .trim_end_matches(')')
                .split(',')
                .map(|c| c.parse().unwrap());
            (box_, [(); 3].map(|()| rgb.next().unwrap()))
        })
        .collect()
}

/// Colour that an SVG shows at a pixel, `None` for the background.
fn svg_colour(svg: &str, x: f64, y: f64) -> Option<[i32; 3]> {
    svg_cells(svg)
        .into_iter()
        .rfind(|([left, top, w, h], _)| {
            (*left..left + w).contains(&x) && (*top..top + h).contains(&y)
        })
        .map(|(_, rgb)| rgb)
}

const LOWEST: [i32; 3] = [230, 80, 20];
const HIGHEST: [i32; 3] = [220, 235, 250];

#[test]
fn fes_svg_puts_the_colour_of_every_bin_at_its_place() {
    // F is 0, ln 2 and ln 4, and the colours end at ln 4.
    let mut h = Histogram2d::new(0.0, 4.0, 4, 0.0, 2.0, 2).unwrap();
    h.add(0.5, 0.5, 4.0).unwrap();
    h.add(1.5, 1.5, 2.0).unwrap();
    h.add(3.5, 1.5, 1.0).unwrap();
    let fes = FreeEnergy::from_histogram(&h, 1.0).unwrap();
    let mut svg = Vec::new();
    fes.write_svg_scaled(&mut svg, 80, 60, 4.0_f64.ln())
        .unwrap();
    let svg = String::from_utf8(svg).unwrap();
    assert!(svg.starts_with("<svg ") && svg.ends_with("</svg>\n"));

    // The map takes the 44 rows above the colour bar, and y grows upwards.
    let at = |x: f64, y: f64| svg_colour(&svg, 80.0 * x / 4.0, 44.0 * (1.0 - y / 2.0));
    for (dx, dy) in [
        (0.5, 0.5),
        (0.02, 0.02),
        (0.98, 0.02),
        (0.02, 0.98),
        (0.98, 0.98),
    ] {
        assert_eq!(at(dx, dy), Some(LOWEST), "{dx} {dy}");
        assert_eq!(at(3.0 + dx, 1.0 + dy), Some(HIGHEST), "{dx} {dy}");
        let middle = at(1.0 + dx, 1.0 + dy).expect("a sampled bin");
        // Halfway between the ends lies a fifth of the way from the third
        // colour of the scale, (40, 30, 140), to the fourth, (50, 110, 210).
        for (got, want) in middle.into_iter().zip([42, 46, 154]) {
            assert!((got - want).abs() <= 1, "{middle:?}");
        }
        for (ix, iy) in [(1, 0), (2, 0), (3, 0), (0, 1), (2, 1)] {
            assert_eq!(
                at(f64::from(ix) + dx, f64::from(iy) + dy),
                None,
                "{ix} {iy}"
            );
        }
    }

    // The bar runs from the lowest to the highest colour of the map.
    let bar: Vec<_> = svg_cells(&svg)
        .into_iter()
        .filter(|(cell, _)| cell[1] >= 44.0)
        .collect();
    assert_eq!(bar.len(), 64);
    assert_eq!(svg_cells(&svg).len(), 3 + bar.len());
    assert_eq!((bar[0].1, bar[63].1), (LOWEST, HIGHEST));
    assert!(bar.windows(2).all(|pair| pair[0].0[0] < pair[1].0[0]));
}

#[test]
fn coordination_histogram_matches_dimer_golden() {
    let frame = array![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [10.0, 0.0, 0.0]];
    let h = coordination_histogram(frame.view(), 1.5, 12).unwrap();
    let want = std::fs::read_to_string(golden("cn_dimer.csv")).unwrap();
    let mut got = Vec::new();
    h.write_cn_csv(&mut got).unwrap();
    assert_eq!(String::from_utf8(got).unwrap(), want);
    assert_eq!(h.counts[0], 1.0);
    assert_eq!(h.counts[1], 2.0);
}

#[test]
fn cli_landmarks_writes_indices_and_k_rows() {
    let dir = scratch("lm");
    let input = dir.join("pts.dat");
    std::fs::write(&input, "0 0\n1 0\n0 1\n1 1\n0.5 0.5\n").unwrap();
    let out = Command::new(landfold_bin())
        .args([
            "landmarks",
            "-D",
            "2",
            "-n",
            "3",
            "--seed",
            "0",
            "--indices",
        ])
        .stdin(std::fs::File::open(&input).unwrap())
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(
        stdout
            .lines()
            .next()
            .unwrap()
            .starts_with("# indices 0 3 1"),
        "{stdout}"
    );
    let rows: Vec<_> = stdout
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .collect();
    assert_eq!(rows.len(), 3);
}

#[test]
fn cli_fes_csv_svg_and_cn() {
    let dir = scratch("fes");
    let ld = dir.join("ld.dat");
    let frames = dir.join("xyz.dat");
    let csv = dir.join("fes.csv");
    let svg = dir.join("fes.svg");
    let cn = dir.join("cn.csv");
    std::fs::write(&ld, "0.5 0.5\n0.5 0.5\n1.5 1.5\n").unwrap();
    std::fs::write(&frames, "0 0 0\n1 0 0\n10 0 0\n").unwrap();
    let out = Command::new(landfold_bin())
        .args([
            "fes",
            "--input",
            ld.to_str().unwrap(),
            "--nx",
            "2",
            "--ny",
            "2",
            "--xmin",
            "0",
            "--xmax",
            "2",
            "--ymin",
            "0",
            "--ymax",
            "2",
            "--csv",
            csv.to_str().unwrap(),
            "--svg",
            svg.to_str().unwrap(),
            "--frames",
            frames.to_str().unwrap(),
            "--cn-csv",
            cn.to_str().unwrap(),
            "--cn-cutoff",
            "1.5",
            "--cn-max",
            "12",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        std::fs::read_to_string(&csv).unwrap(),
        std::fs::read_to_string(golden("fes_half_density.csv")).unwrap()
    );
    // An image of 800 by 640 with 8 % of the height for the colour bar.
    let svg_txt = std::fs::read_to_string(&svg).unwrap();
    let at = |x: f64, y: f64| svg_colour(&svg_txt, 400.0 * x, 588.8 * (1.0 - y / 2.0));
    assert_eq!(at(0.5, 0.5), Some(LOWEST));
    assert_eq!((at(1.5, 0.5), at(0.5, 1.5)), (None, None));
    // F = ln 2 on a scale that ends at 2.
    let share = (2.0_f64.ln() / 2.0 - 0.2) / 0.25;
    let want = [
        90.0 - 50.0 * share,
        20.0 + 10.0 * share,
        90.0 + 50.0 * share,
    ];
    let got = at(1.5, 1.5).expect("a sampled bin");
    for (got, want) in got.into_iter().zip(want) {
        assert!((f64::from(got) - want).abs() <= 1.0, "{got} {want}");
    }
    assert_eq!(
        std::fs::read_to_string(&cn).unwrap(),
        std::fs::read_to_string(golden("cn_dimer.csv")).unwrap()
    );
}

#[test]
fn cli_project_lands_on_a_known_landmark() {
    let dir = scratch("proj");
    let hi = dir.join("hi.dat");
    let lo = dir.join("lo.dat");
    let q = dir.join("q.dat");
    std::fs::write(&hi, "0 0\n1 0\n0 1\n").unwrap();
    std::fs::write(&lo, "0 0\n1 0\n0 1\n").unwrap();
    std::fs::write(&q, "0 0\n").unwrap();
    let out = Command::new(landfold_bin())
        .args([
            "project",
            "-D",
            "2",
            "-d",
            "2",
            "--high-file",
            hi.to_str().unwrap(),
            "--low-file",
            lo.to_str().unwrap(),
            "--grid",
            "2.0,11,21",
            "--refine",
            "4",
        ])
        .stdin(std::fs::File::open(&q).unwrap())
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let nums: Vec<f64> = String::from_utf8(out.stdout)
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(nums.len(), 2);
    let d = (nums[0] * nums[0] + nums[1] * nums[1]).sqrt();
    assert!(d < 0.15, "projected origin landed at {nums:?}");
}

#[test]
fn cli_landmarks_voronoi_weights_sum_to_one() {
    let dir = scratch("lm-voro");
    let input = dir.join("pts.dat");
    std::fs::write(&input, "0 0\n0.1 0\n0.2 0\n10 0\n").unwrap();
    let out = Command::new(landfold_bin())
        .args([
            "landmarks",
            "-D",
            "2",
            "-n",
            "2",
            "--seed",
            "0",
            "--voronoi",
            "--indices",
        ])
        .stdin(std::fs::File::open(&input).unwrap())
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("# indices 0 3"), "{stdout}");
    let mut wsum = 0.0;
    for line in stdout.lines().filter(|l| !l.starts_with('#')) {
        let last = line
            .split_whitespace()
            .last()
            .unwrap()
            .parse::<f64>()
            .unwrap();
        wsum += last;
    }
    assert!((wsum - 1.0).abs() < 1e-12, "voronoi weights {wsum}");
}

#[test]
fn cli_project_print_error_appends_chi_and_nearest() {
    let dir = scratch("proj-err");
    let hi = dir.join("hi.dat");
    let lo = dir.join("lo.dat");
    let q = dir.join("q.dat");
    std::fs::write(&hi, "0 0\n1 0\n0 1\n").unwrap();
    std::fs::write(&lo, "0 0\n1 0\n0 1\n").unwrap();
    std::fs::write(&q, "0 0\n").unwrap();
    let out = Command::new(landfold_bin())
        .args([
            "project",
            "-D",
            "2",
            "-d",
            "2",
            "--high-file",
            hi.to_str().unwrap(),
            "--low-file",
            lo.to_str().unwrap(),
            "--grid",
            "2.0,11,21",
            "--refine",
            "4",
            "--print-error",
        ])
        .stdin(std::fs::File::open(&q).unwrap())
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let nums: Vec<f64> = String::from_utf8(out.stdout)
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(nums.len(), 4, "x y chi nearest");
    assert!(nums[2].is_finite());
    assert!(
        nums[3].abs() < 1e-12,
        "query is a landmark, nearest HD {}",
        nums[3]
    );
}

#[test]
fn fes_blur_and_floor_via_cli() {
    let dir = scratch("fes-blur");
    let ld = dir.join("ld.dat");
    let csv = dir.join("fes.csv");
    std::fs::write(&ld, "0.4 0.4\n0.5 0.4\n0.4 0.5\n").unwrap();
    let out = Command::new(landfold_bin())
        .args([
            "fes",
            "--input",
            ld.to_str().unwrap(),
            "--nx",
            "6",
            "--ny",
            "6",
            "--xmin",
            "0",
            "--xmax",
            "6",
            "--ymin",
            "0",
            "--ymax",
            "6",
            "--blur",
            "0.8",
            "--floor",
            "0.2",
            "--fmax",
            "2",
            "--csv",
            csv.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = std::fs::read_to_string(&csv).unwrap();
    assert!(text.starts_with("# x y F rho"));
    let finite = text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .filter(|l| l.split_whitespace().nth(2) != Some("nan"))
        .count();
    let empty = text
        .lines()
        .filter(|l| l.split_whitespace().nth(2) == Some("nan"))
        .count();
    assert!(finite >= 1, "blur left a body: {text}");
    assert!(empty >= 1, "floor dropped a low-density cell: {text}");
}

#[test]
fn cli_version_and_help_name_the_pyo3_pin() {
    let ver = Command::new(landfold_bin())
        .arg("--version")
        .output()
        .unwrap();
    assert!(
        ver.status.success(),
        "stderr {}",
        String::from_utf8_lossy(&ver.stderr)
    );
    let v = String::from_utf8(ver.stdout).unwrap();
    assert!(v.contains("landfold"), "{v}");
    assert!(v.contains(env!("CARGO_PKG_VERSION")), "{v}");

    let help = Command::new(landfold_bin()).arg("--help").output().unwrap();
    assert!(
        help.status.success(),
        "stderr {}",
        String::from_utf8_lossy(&help.stderr)
    );
    let h = String::from_utf8(help.stdout).unwrap();
    assert!(h.contains("pyo3/numpy 0.29"), "{h}");
    assert!(h.contains("dlpk pyo3 off"), "{h}");
    assert!(h.contains("embed"), "{h}");
    assert!(!h.contains("COSMO"), "{h}");

    let embed = Command::new(landfold_bin())
        .args(["embed", "--help"])
        .output()
        .unwrap();
    assert!(embed.status.success());
    let e = String::from_utf8(embed.stdout).unwrap();
    assert!(e.contains("--stoch"), "{e}");
    assert!(e.contains("--trust"), "{e}");
    assert!(e.contains("--box"), "{e}");
    assert!(
        !e.to_ascii_lowercase().contains("pyo3"),
        "embed CLI does not link python: {e}"
    );
}

#[test]
fn cli_cn_csv_without_frames_fails() {
    let dir = scratch("cn-err");
    let ld = dir.join("ld.dat");
    std::fs::write(&ld, "0 0\n1 1\n").unwrap();
    let out = Command::new(landfold_bin())
        .args([
            "fes",
            "--input",
            ld.to_str().unwrap(),
            "--cn-csv",
            dir.join("cn.csv").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
}

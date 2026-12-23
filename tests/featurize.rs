//! Descriptor matrices of atomic frames: closed forms, invariance, periodic
//! cells, and the maps that take the matrix.
#![cfg(feature = "rgdesc")]

use landfold::featurize::rgdesc_core::{
    AceConfig, Aggregation, CellSpec, CutoffSmoothing, InverseDistanceConfig,
    InverseDistanceDescriptor, SoapConfig, SoapDescriptor, SteinhardtConfig, SteinhardtDescriptor,
};
use landfold::featurize::{
    DESCRIPTORS, decaf_from_soap_frames, descriptor_plan, featurize_ace_trajectory,
    featurize_soap_trajectory, featurize_trajectory,
};
use landfold::{
    DecafOptions, DimensionChoice, Euclid, IterOpts, PacmapOpts, PhateOpts, embed_points,
    pacmap_embed, phate_embed,
};
use ndarray::{Array2, ArrayView2};
use serde_json::json;

type Frame = Vec<[f64; 3]>;

fn close(got: f64, want: f64, tolerance: f64) {
    assert!(
        (got - want).abs() <= tolerance,
        "{got} differs from {want} by more than {tolerance}"
    );
}

#[test]
fn inverse_distances_use_the_nearest_image_along_periodic_axes() {
    let frame = [vec![[0.5, 0.0, 0.0], [9.5, 0.0, 0.0], [0.5, 4.0, 0.0]]];
    let plan = InverseDistanceDescriptor::new(InverseDistanceConfig::default());
    let cube = |periodic| CellSpec::Orthorhombic {
        lengths: [10.0; 3],
        periodic,
    };
    let across = [1.0, 4.0, 17.0_f64.sqrt()];
    let direct = [9.0, 4.0, 97.0_f64.sqrt()];
    for (cell, distances) in [
        (CellSpec::Free, direct),
        (cube([true; 3]), across),
        (cube([true, false, false]), across),
        (cube([false, true, true]), direct),
    ] {
        let table = featurize_trajectory(&plan, &frame, None, cell).unwrap();
        assert_eq!(table.dim(), (1, 3));
        for (got, distance) in table.iter().zip(distances) {
            close(*got, 1.0 / distance, 1e-14);
        }
    }
}

/// Lattice points `i a + j b + k c + d` and the cell that they fill.
fn crystal(vectors: [[f64; 3]; 3], basis: &[[f64; 3]], copies: usize) -> (Frame, CellSpec) {
    let combine = |weights: [f64; 3]| {
        [0, 1, 2].map(|axis| (0..3).map(|v| weights[v] * vectors[v][axis]).sum::<f64>())
    };
    let mut atoms = Vec::new();
    for i in 0..copies {
        for j in 0..copies {
            for k in 0..copies {
                for d in basis {
                    atoms.push(combine([i as f64 + d[0], j as f64 + d[1], k as f64 + d[2]]));
                }
            }
        }
    }
    let cell = CellSpec::Triclinic {
        vectors: vectors.map(|vector| vector.map(|x| copies as f64 * x)),
        periodic: [true; 3],
    };
    (atoms, cell)
}

#[test]
fn steinhardt_order_of_periodic_crystals_has_the_closed_form() {
    // With N neighbours at the unit vectors u, q_l^2 is the mean of the
    // Legendre polynomial P_l(u.v) over all N^2 pairs (u, v).
    let fcc = [(7.0_f64 / 192.0).sqrt(), (169.0_f64 / 512.0).sqrt()];
    let bcc = [(7.0_f64 / 27.0).sqrt(), (32.0_f64 / 81.0).sqrt()];
    let cube = |a: f64| [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]];
    let half = 0.5_f64.sqrt();
    let cubic_fcc = [[0.0; 3], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]];
    let primitive_fcc = [[0.0, half, half], [half, 0.0, half], [half, half, 0.0]];
    for ((atoms, cell), cutoff, expected) in [
        (crystal(cube(2.0 * half), &cubic_fcc, 3), 1.2, fcc),
        (crystal(primitive_fcc, &[[0.0; 3]], 5), 1.2, fcc),
        (
            crystal(cube(2.0 / 3.0_f64.sqrt()), &[[0.0; 3], [0.5; 3]], 3),
            1.08,
            bcc,
        ),
    ] {
        let plan = SteinhardtDescriptor::new(SteinhardtConfig {
            cutoff,
            smoothing: CutoffSmoothing::None,
            aggregation: Aggregation::SystemMean,
            ..SteinhardtConfig::default()
        })
        .unwrap();
        let table = featurize_trajectory(&plan, &[atoms], None, cell).unwrap();
        assert_eq!(table.dim(), (1, 2));
        for (got, want) in table.iter().zip(expected) {
            close(*got, want, 1e-12);
        }
    }
}

/// Rotate a frame by a fixed generic rotation and shift it.
fn moved(frame: &[[f64; 3]], turns: usize, shift: [f64; 3]) -> Frame {
    // A rotation by the quaternion (1, -2, 3, 5) / sqrt(39).
    let [w, x, y, z] = [1.0, -2.0, 3.0, 5.0].map(|c: f64| c / 39.0_f64.sqrt());
    let rotation = [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ];
    frame
        .iter()
        .map(|&atom| {
            let mut atom = atom;
            for _ in 0..turns {
                atom = rotation.map(|row| (0..3).map(|k| row[k] * atom[k]).sum());
            }
            [0, 1, 2].map(|k| atom[k] + shift[k])
        })
        .collect()
}

#[test]
fn soap_and_ace_ignore_orientation_origin_and_order() {
    let species = [8, 1, 1, 6];
    let atoms = vec![
        [0.0, 0.0, 0.0],
        [0.96, 0.0, 0.0],
        [-0.24, 0.93, 0.0],
        [0.4, -0.7, 1.9],
    ];
    let mut turned = moved(&atoms, 1, [4.0, -7.0, 2.5]);
    turned.swap(1, 2);
    let mut stretched = atoms.clone();
    stretched[1][0] = 1.06;
    let frames = [atoms, turned, stretched];
    let vocabulary = vec![1, 6, 8];
    let soap = SoapConfig {
        species_vocab: vocabulary.clone(),
        ..SoapConfig::default()
    };
    let ace = AceConfig {
        species_vocab: vocabulary,
        ..AceConfig::default()
    };
    for table in [
        featurize_soap_trajectory(&frames, Some(&species), CellSpec::Free, soap).unwrap(),
        featurize_ace_trajectory(&frames, Some(&species), CellSpec::Free, ace).unwrap(),
    ] {
        let scale = table.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let change = |frame: usize| {
            (&table.row(frame) - &table.row(0))
                .iter()
                .fold(0.0_f64, |m, v| m.max(v.abs()))
                / scale
        };
        assert!(change(1) < 1e-12, "{}", change(1));
        assert!(change(2) > 1e-3, "{}", change(2));
    }
}

/// A molecule of three atoms that opens from 90 to 150 degrees. The frames come
/// in a scattered order, each with another orientation, origin and order of the
/// two outer atoms. Returns the frames and the place of each along the path.
fn opening_molecule(n: usize) -> (Vec<Frame>, Vec<usize>) {
    let places: Vec<usize> = (0..n).map(|frame| (frame * 23 + 11) % n).collect();
    let frames = places
        .iter()
        .enumerate()
        .map(|(frame, &place)| {
            let angle = (90.0 + 60.0 * place as f64 / (n - 1) as f64).to_radians();
            let mut atoms = vec![[0.0; 3], [1.0, 0.0, 0.0], [angle.cos(), angle.sin(), 0.0]];
            if frame % 2 == 1 {
                atoms.swap(1, 2);
            }
            moved(&atoms, frame, [frame as f64, 0.5, -3.0])
        })
        .collect();
    (frames, places)
}

/// Walk over the points of a map from the frame at place 0, always to the
/// nearest point that is left, and return the places in the order of the walk.
/// A curve may bend on the map, so the order on one axis says less.
fn walk(map: ArrayView2<f64>, places: &[usize]) -> Vec<usize> {
    let mut left: Vec<usize> = (0..places.len()).collect();
    left.sort_by_key(|&frame| std::cmp::Reverse(places[frame]));
    let mut order = Vec::new();
    while let Some(frame) = left.pop() {
        order.push(places[frame]);
        let distance = |other: usize| (&map.row(other) - &map.row(frame)).mapv(|d| d * d).sum();
        // The nearest point goes to the end of the list, from where it is taken.
        left.sort_by(|&a, &b| distance(b).total_cmp(&distance(a)));
    }
    order
}

#[test]
fn every_map_puts_the_frames_of_a_path_in_order() {
    let n = 61;
    let (frames, places) = opening_molecule(n);
    let species = [8, 1, 1];
    let config = SoapConfig {
        species_vocab: vec![1, 8],
        ..SoapConfig::default()
    };
    let soap =
        featurize_soap_trajectory(&frames, Some(&species), CellSpec::Free, config.clone()).unwrap();
    let options = DecafOptions {
        dimensions: DimensionChoice::Fixed(2),
        ..DecafOptions::default()
    };
    let decaf =
        decaf_from_soap_frames(&frames, Some(&species), CellSpec::Free, config, &options).unwrap();
    // PaCMAP attracts the nearest frames of each frame with equal weight, so
    // their order among themselves is free.
    let neighbours = PacmapOpts::default().n_neighbors;
    let maps: [(&str, Array2<f64>, usize); 4] = [
        ("DECAF", decaf.embedded().clone(), 1),
        (
            "sketch-map",
            embed_points(soap.view(), &Euclid, &IterOpts::default())
                .unwrap()
                .low,
            1,
        ),
        (
            "PHATE",
            phate_embed(soap.view(), &Euclid, &PhateOpts::default())
                .unwrap()
                .0,
            1,
        ),
        (
            "PaCMAP",
            pacmap_embed(soap.view(), &Euclid, &PacmapOpts::default()).unwrap(),
            neighbours,
        ),
    ];
    for (name, map, reach) in maps {
        let order = walk(map.view(), &places);
        let longest = order.windows(2).map(|step| step[0].abs_diff(step[1])).max();
        assert!(longest <= Some(reach), "{name}: {order:?}");
    }
}

#[test]
fn a_named_plan_is_the_plan_of_the_same_settings() {
    for name in DESCRIPTORS {
        descriptor_plan(name, &json!({})).unwrap();
    }
    let digest = |settings| {
        descriptor_plan("soap", &settings)
            .unwrap()
            .schema()
            .digest()
    };
    let direct = |config| SoapDescriptor::new(config).unwrap();
    use landfold::featurize::rgdesc_core::Descriptor;
    assert_eq!(
        digest(json!({})),
        direct(SoapConfig::default()).schema().digest()
    );
    let config = SoapConfig {
        cutoff: 5.5,
        smoothing: CutoffSmoothing::PolynomialC2 { width: 1.0 },
        species_vocab: vec![1, 8],
        aggregation: Aggregation::SpeciesMean,
        ..SoapConfig::default()
    };
    assert_eq!(
        digest(json!({
            "cutoff": 5.5,
            "smoothing": {"PolynomialC2": {"width": 1.0}},
            "species_vocab": [1, 8],
            "aggregation": "SpeciesMean",
        })),
        direct(config).schema().digest()
    );
}

#[test]
fn unknown_or_impossible_settings_are_refused() {
    for (name, settings, reason) in [
        ("sope", json!({}), "unknown descriptor sope"),
        (
            "soap",
            json!({"cut_off": 5.0}),
            "unknown descriptor setting cut_off",
        ),
        ("soap", json!({"cutoff": "wide"}), "settings of soap"),
        ("soap", json!({"cutoff": -1.0}), "SOAP cutoff"),
        ("soap", json!([5.0]), "must be a JSON object"),
    ] {
        let error = match descriptor_plan(name, &settings) {
            Ok(_) => panic!("{name} accepts {settings}"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains(reason), "{error}");
    }
}

#[test]
fn frames_that_give_no_matrix_are_refused() {
    let plan = InverseDistanceDescriptor::new(InverseDistanceConfig::default());
    let pair = vec![[0.0; 3], [1.0, 0.0, 0.0]];
    let triple = vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let broken = vec![[0.0; 3], [f64::NAN, 0.0, 0.0]];
    for (frames, species, reason) in [
        (vec![], None, "at least one frame"),
        (
            vec![pair.clone(), triple],
            None,
            "frame 1 has 3 descriptor values and frame 0 has 1",
        ),
        (
            vec![pair.clone(), broken],
            None,
            "frame 1: positions must be finite",
        ),
        (vec![pair], Some(&[1, 1, 1][..]), "frame 0: rgdesc"),
    ] {
        let error = featurize_trajectory(&plan, &frames, species, CellSpec::Free)
            .unwrap_err()
            .to_string();
        assert!(error.contains(reason), "{error}");
    }
}

#[cfg(feature = "readcon")]
mod con {
    use super::*;
    use landfold::featurize::featurize_con_frames;
    use readcon_core::types::{ConFrame, ConFrameBuilder};
    use readcon_core::writer::ConFrameWriter;
    use std::process::Command;

    const ATOMS: [(&str, [f64; 3]); 3] = [
        ("O", [0.2, 0.1, 0.3]),
        ("H", [1.1, 0.4, 5.6]),
        ("H", [5.7, 0.2, 0.5]),
    ];

    fn frame(lengths: [f64; 3], angles: [f64; 3]) -> ConFrame {
        let mut builder = ConFrameBuilder::new(lengths, angles);
        for (id, (symbol, [x, y, z])) in ATOMS.into_iter().enumerate() {
            builder.add_atom(symbol, x, y, z, [id == 0; 3], id as u64, 1.0);
        }
        builder.build().unwrap()
    }

    fn soap() -> SoapDescriptor {
        SoapDescriptor::new(SoapConfig {
            species_vocab: vec![1, 8],
            ..SoapConfig::default()
        })
        .unwrap()
    }

    #[test]
    fn each_frame_brings_its_species_cell_and_periodic_axes() {
        let cube = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]];
        let cell = |vectors, periodic| CellSpec::Triclinic { vectors, periodic };
        let mut slab = frame([6.0; 3], [90.0; 3]);
        slab.header.set_pbc([true, true, false]);
        let mut cluster = frame([6.0; 3], [90.0; 3]);
        cluster.header.set_pbc([false; 3]);
        // The stored vectors win over lengths and angles.
        let sheared = [[6.0, 0.0, 0.0], [1.0, 6.5, 0.0], [0.5, -0.4, 7.0]];
        let mut stored = frame([6.0; 3], [90.0; 3]);
        stored.header.set_lattice_vectors(sheared).unwrap();
        let hexagonal = [
            [6.0, 0.0, 0.0],
            [-3.0, 27.0_f64.sqrt(), 0.0],
            [0.0, 0.0, 7.0],
        ];
        let cases = [
            (frame([6.0; 3], [90.0; 3]), cell(cube, [true; 3])),
            (slab, cell(cube, [true, true, false])),
            (cluster, CellSpec::Free),
            (frame([0.0; 3], [90.0; 3]), CellSpec::Free),
            (stored, cell(sheared, [true; 3])),
            (
                frame([6.0, 6.0, 7.0], [90.0, 90.0, 120.0]),
                cell(hexagonal, [true; 3]),
            ),
        ];
        let (frames, cells): (Vec<_>, Vec<_>) = cases.into_iter().unzip();
        let table = featurize_con_frames(&soap(), &frames).unwrap();
        let atoms = [ATOMS.map(|(_, position)| position).to_vec()];
        for (row, cell) in table.outer_iter().zip(cells) {
            let want = featurize_trajectory(&soap(), &atoms, Some(&[8, 1, 1]), cell).unwrap();
            for (got, want) in row.iter().zip(want.iter()) {
                close(*got, *want, 1e-13);
            }
        }
        // The six cells do not give the same neighbours by accident.
        for a in [0, 1, 2, 4, 5] {
            for b in [0, 1, 2, 4, 5] {
                let change = (&table.row(a) - &table.row(b))
                    .iter()
                    .map(|v| v.abs())
                    .sum::<f64>();
                assert_eq!(a != b, change > 1e-6, "{a} {b} {change}");
            }
        }
    }

    #[test]
    fn pair_columns_follow_the_atom_ids() {
        let plan = InverseDistanceDescriptor::new(InverseDistanceConfig::default());
        let row = |ids: [u64; 3]| {
            let mut builder = ConFrameBuilder::new([0.0; 3], [90.0; 3]);
            for (id, (symbol, [x, y, z])) in ids.into_iter().zip([
                ("H", [0.0, 0.0, 0.0]),
                ("O", [1.0, 0.0, 0.0]),
                ("H", [0.0, 3.0, 0.0]),
            ]) {
                builder.add_atom(symbol, x, y, z, [false; 3], id, 1.0);
            }
            let frame = builder.build().unwrap();
            // The frame has the two hydrogen atoms in front.
            assert_eq!(frame.atom_ids.to_vec(), [ids[0], ids[2], ids[1]]);
            featurize_con_frames(&plan, &[frame])
                .unwrap()
                .into_raw_vec_and_offset()
                .0
        };
        let third = 1.0 / 3.0;
        let across = 1.0 / 10.0_f64.sqrt();
        for (ids, expected) in [
            ([0, 1, 2], [1.0, third, across]),
            ([9, 4, 1], [across, third, 1.0]),
            // With a repeated ID the order in the frame counts.
            ([7, 7, 1], [third, 1.0, across]),
        ] {
            for (got, want) in row(ids).into_iter().zip(expected) {
                close(got, want, 1e-15);
            }
        }
    }

    #[test]
    fn a_frame_without_a_cell_or_with_an_unknown_element_names_itself() {
        let good = frame([6.0; 3], [90.0; 3]);
        let mut flat = good.clone();
        flat.header.angles = [40.0, 40.0, 100.0];
        let error = featurize_con_frames(&soap(), &[good.clone(), flat]).unwrap_err();
        assert!(
            error.to_string().starts_with("frame 1: no cell has"),
            "{error}"
        );

        let mut ghost = good.clone();
        ghost.atom_data[2].symbol = "Xx".into();
        let frames = [good, ghost];
        let error = featurize_con_frames(&soap(), &frames).unwrap_err();
        assert!(error.to_string().contains("species Z=0"), "{error}");
        // Without a vocabulary the elements do not matter.
        let plan = SoapDescriptor::new(SoapConfig::default()).unwrap();
        let table = featurize_con_frames(&plan, &frames).unwrap();
        assert_eq!(table.row(0), table.row(1));
    }

    #[test]
    fn the_describe_command_writes_the_table_that_embed_reads() {
        let dir = std::env::temp_dir().join(format!("landfold-describe-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("path.con");
        let n = 31;
        let (atoms, places) = opening_molecule(n);
        let frames: Vec<ConFrame> = atoms
            .iter()
            .map(|atoms| {
                let mut builder = ConFrameBuilder::new([50.0; 3], [90.0; 3]);
                for (id, &[x, y, z]) in atoms.iter().enumerate() {
                    let symbol = if id == 0 { "O" } else { "H" };
                    builder.add_atom(symbol, x, y, z, [false; 3], id as u64, 1.0);
                }
                builder.build().unwrap()
            })
            .collect();
        let mut writer = ConFrameWriter::from_path(&path).unwrap();
        for frame in &frames {
            writer.write_frame(frame).unwrap();
        }
        drop(writer);

        let landfold = |arguments: &[&str]| {
            let mut command = Command::new(env!("CARGO_BIN_EXE_landfold"));
            command.args(arguments);
            command
        };
        let input = path.to_str().unwrap();
        let described = landfold(&[
            "describe",
            "--input",
            input,
            "--descriptor",
            "inverse-distance",
        ])
        .output()
        .unwrap();
        assert!(
            described.status.success(),
            "{}",
            String::from_utf8_lossy(&described.stderr)
        );
        let text = String::from_utf8(described.stdout).unwrap();
        assert!(
            text.starts_with("# inverse-distance, 3 columns, {"),
            "{text}"
        );
        let table = landfold::read_points(text.as_bytes(), 3, false)
            .unwrap()
            .points;
        let plan = InverseDistanceDescriptor::new(InverseDistanceConfig::default());
        let read = landfold::read_frames(&path).unwrap();
        assert_eq!(table, featurize_con_frames(&plan, &read).unwrap());

        let settings = r#"{"species_vocab": [1, 8]}"#;
        let table = dir.join("soap.hd");
        let status = landfold(&["describe", "--input", input, "--settings", settings])
            .stdout(std::fs::File::create(&table).unwrap())
            .status()
            .unwrap();
        assert!(status.success());
        let columns = soap().atom_dim().to_string();
        let map = landfold(&["embed", "-D", &columns, "-d", "2"])
            .stdin(std::fs::File::open(&table).unwrap())
            .output()
            .unwrap();
        assert!(
            map.status.success(),
            "{}",
            String::from_utf8_lossy(&map.stderr)
        );
        let map = landfold::read_points(map.stdout.as_slice(), 2, false).unwrap();
        let order = walk(map.points.view(), &places);
        assert_eq!(order, (0..n).collect::<Vec<_>>());

        let refused = landfold(&["describe", "--input", input, "--settings", "{\"cut\": 1}"])
            .output()
            .unwrap();
        assert!(!refused.status.success());
        assert!(
            String::from_utf8_lossy(&refused.stderr).contains("unknown descriptor setting cut")
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

//! A band from eOn, its Landfold map and the entry of the map in eOn's
//! `JobResult`. `tests/goldens/eon_neb/README.md` tells how the files were made.
#![cfg(feature = "readcon")]

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use landfold::{FES_SCHEMA, Provenance, parse_fes_csv_header, read_con_batch};
use serde_json::{Value, json};

fn eon_file(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/goldens/eon_neb")
        .join(name)
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("landfold-{label}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn landfold<S: AsRef<OsStr>>(args: impl IntoIterator<Item = S>) -> Output {
    Command::new(env!("CARGO_BIN_EXE_landfold"))
        .args(args)
        .output()
        .unwrap()
}

fn provenance(input: &Path, results: &Path) -> Output {
    landfold([
        "provenance".as_ref(),
        "--run-id".as_ref(),
        "pt-band".as_ref(),
        "--input".as_ref(),
        input.as_os_str(),
        "--results".as_ref(),
        results.as_os_str(),
    ])
}

fn stamp() -> Value {
    json!({
        "schema": "eon.compatibility.v1",
        "engineId": "eon",
        "buildIdentity": "64774a7b",
        "protocolFamily": "eon.objective",
        "protocolMajor": 1,
        "protocolMinor": 0,
        "abiMajor": 1,
        "abiMinor": 77,
        "layoutRevision": 7,
        "readconSpecVersion": 3,
        "readconMinVersion": "0.14.9",
        "eonSchemaMinVersion": "0.2.3",
        "rgpycrumbsMinVersion": "1.10.4",
        "chemparseplotMinVersion": "1.9.17",
        "rgpotName": "morse_pt",
        "rgpotVersion": "3.7.0",
    })
}

/// `sha256sum tests/goldens/eon_neb/neb.con`
const DIGEST: &str = "sha256:882f03393912792273ba76945ccb1f156abdfcbaef406d245e56ea71203461b1";

#[test]
fn the_source_of_an_eon_band_survives_the_map_and_the_job_result() {
    let dir = scratch("eon-band");
    let out = provenance(&eon_file("neb.con"), &eon_file("results.dat"));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    let record: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(
        record,
        json!({
            "schema": "landfold.provenance.v1",
            "run_id": "pt-band",
            "input_digest": DIGEST,
            "engine_id": "eon",
            "protocol_family": "eon.objective",
            "protocol_major": 1,
            "protocol_minor": 0,
            "abi_layout_revision": 7,
            "abi_major": 1,
            "abi_minor": 77,
            "dlpack_major": 1,
            "dlpack_minor": 0,
            "engine_compatibility": stamp(),
            "length_unit": "angstrom",
            "frame_ids": [0, 1, 2, 3, 4, 5, 6],
        })
    );
    let record_file = dir.join("record.json");
    std::fs::write(&record_file, &out.stdout).unwrap();

    // One point per image: its place along the band and its energy.
    let batch = read_con_batch(&eon_file("neb.con")).unwrap();
    let points: String = batch
        .metadata
        .iter()
        .map(|image| {
            let (place, energy) = (&image["reaction_coordinate"], &image["relative_energy"]);
            format!("{place} {energy}\n")
        })
        .collect();
    assert_eq!(points.lines().count(), 7);
    let points_file = dir.join("points.dat");
    std::fs::write(&points_file, points).unwrap();
    let out = landfold([
        "fes".as_ref(),
        "--input".as_ref(),
        points_file.as_os_str(),
        "--provenance-json".as_ref(),
        record_file.as_os_str(),
    ]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    let map = parse_fes_csv_header(std::str::from_utf8(&out.stdout).unwrap()).unwrap();
    let source = map.provenance.unwrap();
    assert_eq!(source.to_json(), record);

    let entry = source.to_eon_artifact(&map.schema.unwrap()).unwrap();
    assert_eq!(
        entry,
        json!({
            "schema": FES_SCHEMA,
            "sourceRunId": "pt-band",
            "inputDigest": DIGEST,
            "engineCompatibility": stamp(),
        })
    );
    let sent = serde_json::from_str(&entry.to_string()).unwrap();
    let (schema, received) = Provenance::from_eon_artifact(&sent).unwrap();
    assert_eq!(schema, FES_SCHEMA);
    let expected = Provenance {
        length_unit: None,
        frame_ids: Vec::new(),
        ..source
    };
    assert_eq!(received, expected);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_run_that_this_build_cannot_use_is_refused_before_its_structures_are_read() {
    let dir = scratch("eon-refused");
    let structures = dir.join("neb.con");
    std::fs::write(&structures, "no structure\n").unwrap();
    let results = std::fs::read_to_string(eon_file("results.dat")).unwrap();
    let newer = results.replace(
        "1 compatibility_engine_protocol_major",
        "2 compatibility_engine_protocol_major",
    );
    let without_rgmin = std::fs::read_to_string(eon_file("results_without_rgmin.dat")).unwrap();
    for (text, reason) in [
        (newer, "protocol 2, this build needs 1"),
        (without_rgmin, "no compatibility_engine_protocol_family"),
        (results, "parsing frame header"),
    ] {
        let results_file = dir.join("results.dat");
        std::fs::write(&results_file, text).unwrap();
        let out = provenance(&structures, &results_file);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success());
        assert!(stderr.contains(reason), "{stderr}");
        assert!(out.stdout.is_empty());
    }
    std::fs::remove_dir_all(dir).unwrap();
}

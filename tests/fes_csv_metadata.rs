//! Versioned FES CSV metadata: schema, actual kT, and duplicate rejection.

use std::path::{Path, PathBuf};
use std::process::Command;

use approx::assert_relative_eq;
use landfold::{
    FES_CSV_KT_HEADER, FES_CSV_PROVENANCE_HEADER, FES_CSV_SCHEMA_HEADER, FES_SCHEMA, FreeEnergy,
    Histogram2d, Provenance, parse_fes_csv_header,
};

const HALF_DENSITY: &str = "0.5 0.5\n0.5 0.5\n1.5 1.5\n";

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

fn half_fes(kt: f64) -> FreeEnergy {
    let mut h = Histogram2d::new(0.0, 2.0, 2, 0.0, 2.0, 2).unwrap();
    h.add(0.5, 0.5, 1.0).unwrap();
    h.add(0.5, 0.5, 1.0).unwrap();
    h.add(1.5, 1.5, 1.0).unwrap();
    FreeEnergy::from_histogram(&h, kt).unwrap()
}

fn sample_provenance() -> Provenance {
    Provenance::new(
        "run-42",
        format!("sha256:{}", "a".repeat(64)),
        "eon",
        "eon.objective",
        1,
        0,
        3,
        1,
        0,
    )
    .unwrap()
}

fn provenance_json(prov: &Provenance) -> String {
    format!(
        "{{\"schema\":\"{}\",\"run_id\":\"{}\",\"input_digest\":\"{}\",\
         \"engine_id\":\"{}\",\"protocol_family\":\"{}\",\
         \"protocol_major\":{},\"protocol_minor\":{},\"abi_layout_revision\":{},\
         \"abi_major\":{},\"abi_minor\":{},\"dlpack_major\":{},\"dlpack_minor\":{}}}",
        prov.schema,
        prov.run_id,
        prov.input_digest,
        prov.engine_id,
        prov.protocol_family,
        prov.protocol_major,
        prov.protocol_minor,
        prov.abi_layout_revision,
        prov.abi_major,
        prov.abi_minor,
        prov.dlpack_major,
        prov.dlpack_minor,
    )
}

fn provenance_header(prov: &Provenance) -> String {
    format!("{FES_CSV_PROVENANCE_HEADER}{}", provenance_json(prov))
}

fn fes_output(dir: &Path, kt: Option<&str>, extra: &[&str]) -> std::process::Output {
    let ld = dir.join("ld.dat");
    if !ld.exists() {
        std::fs::write(&ld, HALF_DENSITY).unwrap();
    }
    let mut args = vec![
        "fes".to_string(),
        "--input".into(),
        ld.to_str().unwrap().to_string(),
        "--nx".into(),
        "2".into(),
        "--ny".into(),
        "2".into(),
        "--xmin".into(),
        "0".into(),
        "--xmax".into(),
        "2".into(),
        "--ymin".into(),
        "0".into(),
        "--ymax".into(),
        "2".into(),
    ];
    if let Some(kt) = kt {
        args.push("--kt".into());
        args.push(kt.to_string());
    }
    args.extend(extra.iter().map(|arg| (*arg).to_string()));
    Command::new(landfold_bin()).args(&args).output().unwrap()
}

#[test]
fn unflagged_cli_matches_half_density_golden() {
    let dir = scratch("fes-plain");
    let csv = dir.join("fes.csv");
    let golden_bytes = std::fs::read(golden("fes_half_density.csv")).unwrap();
    let file_out = fes_output(&dir, Some("1"), &["--csv", csv.to_str().unwrap()]);
    assert!(
        file_out.status.success(),
        "stderr {}",
        String::from_utf8_lossy(&file_out.stderr)
    );
    assert!(file_out.stdout.is_empty());
    assert_eq!(std::fs::read(&csv).unwrap(), golden_bytes);

    let stdout_out = fes_output(&dir, None, &[]);
    assert!(
        stdout_out.status.success(),
        "stderr {}",
        String::from_utf8_lossy(&stdout_out.stderr)
    );
    assert_eq!(stdout_out.stdout, golden_bytes);
    let text = String::from_utf8(stdout_out.stdout).unwrap();
    assert!(text.starts_with("# x y F rho\n"));
    assert!(!text.contains("landfold-schema"));
    assert!(!text.contains("landfold-kt"));
    assert!(!text.contains("landfold-provenance"));
    let meta = parse_fes_csv_header(&text).unwrap();
    assert!(meta.schema.is_none());
    assert!(meta.kt.is_none());
    assert!(meta.provenance.is_none());
}

#[test]
fn csv_metadata_writes_schema_and_actual_kt_for_stdout_and_csv() {
    let kt = 2.5;
    let fes = half_fes(kt);
    let mut plain = Vec::new();
    fes.write_csv(&mut plain).unwrap();
    let mut expected = Vec::new();
    fes.write_csv_with_provenance(&mut expected, Some(kt), None)
        .unwrap();
    let text = String::from_utf8(expected.clone()).unwrap();
    let plain_text = String::from_utf8(plain).unwrap();
    assert!(text.ends_with(&plain_text));
    assert!(text.starts_with(&format!(
        "{FES_CSV_SCHEMA_HEADER}{FES_SCHEMA}\n{FES_CSV_KT_HEADER}{kt}\n"
    )));
    assert!(!text.contains("landfold-provenance"));
    let meta = parse_fes_csv_header(&text).unwrap();
    assert_eq!(meta.schema.as_deref(), Some(FES_SCHEMA));
    assert_relative_eq!(meta.kt.unwrap(), kt, epsilon = 1e-15);
    assert!(meta.provenance.is_none());
    let kt_one = std::fs::read_to_string(golden("fes_half_density.csv")).unwrap();
    assert_ne!(plain_text, kt_one);

    let dir = scratch("fes-meta");
    let csv = dir.join("fes.csv");
    let file_out = fes_output(
        &dir,
        Some("2.5"),
        &["--csv-metadata", "--csv", csv.to_str().unwrap()],
    );
    assert!(
        file_out.status.success(),
        "stderr {}",
        String::from_utf8_lossy(&file_out.stderr)
    );
    assert!(file_out.stdout.is_empty());
    assert_eq!(std::fs::read(&csv).unwrap(), expected);

    let stdout_out = fes_output(&dir, Some("2.5"), &["--csv-metadata"]);
    assert!(
        stdout_out.status.success(),
        "stderr {}",
        String::from_utf8_lossy(&stdout_out.stderr)
    );
    assert_eq!(stdout_out.stdout, expected);
}

#[test]
fn provenance_json_keeps_record_with_or_without_csv_metadata() {
    let fes = half_fes(1.0);
    let prov = sample_provenance();
    let mut plain = Vec::new();
    fes.write_csv(&mut plain).unwrap();
    let mut expected = Vec::new();
    fes.write_csv_with_provenance(&mut expected, Some(1.0), Some(&prov))
        .unwrap();
    let expected_text = String::from_utf8(expected.clone()).unwrap();
    assert!(expected_text.ends_with(std::str::from_utf8(&plain).unwrap()));
    let meta = parse_fes_csv_header(&expected_text).unwrap();
    assert_eq!(meta.schema.as_deref(), Some(FES_SCHEMA));
    assert_relative_eq!(meta.kt.unwrap(), 1.0, epsilon = 1e-15);
    assert_eq!(meta.provenance.as_ref(), Some(&prov));

    let dir = scratch("fes-prov");
    let prov_path = dir.join("prov.json");
    std::fs::write(&prov_path, provenance_json(&prov)).unwrap();
    let csv = dir.join("fes.csv");
    let prov_arg = prov_path.to_str().unwrap();
    let csv_arg = csv.to_str().unwrap();

    let only_prov = fes_output(
        &dir,
        Some("1"),
        &["--provenance-json", prov_arg, "--csv", csv_arg],
    );
    assert!(
        only_prov.status.success(),
        "stderr {}",
        String::from_utf8_lossy(&only_prov.stderr)
    );
    assert_eq!(std::fs::read(&csv).unwrap(), expected);

    let both = fes_output(
        &dir,
        Some("1"),
        &[
            "--csv-metadata",
            "--provenance-json",
            prov_arg,
            "--csv",
            csv_arg,
        ],
    );
    assert!(
        both.status.success(),
        "stderr {}",
        String::from_utf8_lossy(&both.stderr)
    );
    assert_eq!(std::fs::read(&csv).unwrap(), expected);

    let stdout_out = fes_output(&dir, Some("1"), &["--provenance-json", prov_arg]);
    assert!(
        stdout_out.status.success(),
        "stderr {}",
        String::from_utf8_lossy(&stdout_out.stderr)
    );
    assert_eq!(stdout_out.stdout, expected);
}

#[test]
fn parser_rejects_duplicate_recognized_metadata() {
    let schema = format!("{FES_CSV_SCHEMA_HEADER}{FES_SCHEMA}");
    let err = parse_fes_csv_header(&format!("{schema}\n{schema}\n")).unwrap_err();
    assert!(err.contains("duplicate"), "{err}");
    assert!(err.contains("landfold-schema"), "{err}");

    let err =
        parse_fes_csv_header(&format!("{schema}\n{FES_CSV_SCHEMA_HEADER}nope\n")).unwrap_err();
    assert!(err.contains("duplicate"), "{err}");

    let err = parse_fes_csv_header("# landfold-kt: 1.5\n# landfold-kt: 1.5\n").unwrap_err();
    assert!(err.contains("duplicate"), "{err}");
    assert!(err.contains("landfold-kt"), "{err}");

    let err = parse_fes_csv_header("# landfold-kt: 1.5\n# landfold-kt: 2.5\n").unwrap_err();
    assert!(err.contains("duplicate"), "{err}");

    let prov = sample_provenance();
    let header = provenance_header(&prov);
    let err = parse_fes_csv_header(&format!("{header}\n{header}\n")).unwrap_err();
    assert!(err.contains("duplicate"), "{err}");
    assert!(err.contains("landfold-provenance"), "{err}");

    let err = parse_fes_csv_header(&format!("{header}\n{FES_CSV_PROVENANCE_HEADER}not-json\n"))
        .unwrap_err();
    assert!(err.contains("duplicate"), "{err}");

    let ok = format!("# note\n# note\n{FES_CSV_KT_HEADER}2.5\n{schema}\n{header}\n");
    let meta = parse_fes_csv_header(&ok).unwrap();
    assert_eq!(meta.schema.as_deref(), Some(FES_SCHEMA));
    assert_relative_eq!(meta.kt.unwrap(), 2.5, epsilon = 1e-15);
    assert_eq!(meta.provenance.as_ref(), Some(&prov));
}

#[test]
fn invalid_metadata_writes_no_bytes() {
    let fes = half_fes(1.0);
    for kt in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut buf = Vec::new();
        let err = fes
            .write_csv_with_provenance(&mut buf, Some(kt), None)
            .unwrap_err();
        assert!(
            buf.is_empty(),
            "kt {kt} wrote {}",
            String::from_utf8_lossy(&buf)
        );
        assert!(
            err.to_string().contains("kt must be finite and positive"),
            "{err}"
        );
    }

    let mut prov = sample_provenance();
    prov.run_id.clear();
    let mut buf = Vec::new();
    let err = fes
        .write_csv_with_provenance(&mut buf, Some(1.0), Some(&prov))
        .unwrap_err();
    assert!(buf.is_empty(), "{}", String::from_utf8_lossy(&buf));
    assert!(err.to_string().contains("run ID"), "{err}");

    let mut buf = Vec::new();
    assert!(
        fes.write_csv_with_provenance(&mut buf, Some(f64::NAN), None)
            .is_err()
    );
    assert!(buf.is_empty());
    fes.write_csv_with_provenance(&mut buf, Some(1.5), None)
        .unwrap();
    let text = String::from_utf8(buf).unwrap();
    assert!(text.starts_with(&format!("{FES_CSV_SCHEMA_HEADER}{FES_SCHEMA}\n")));
    assert_relative_eq!(
        parse_fes_csv_header(&text).unwrap().kt.unwrap(),
        1.5,
        epsilon = 1e-15
    );

    let mut bad_state = half_fes(1.0);
    bad_state.rho[(0, 0)] = f64::NAN;
    let mut buf = Vec::new();
    assert!(
        bad_state
            .write_csv_with_provenance(&mut buf, Some(1.0), None)
            .is_err()
    );
    assert!(buf.is_empty());
}

#[test]
fn cli_rejects_invalid_metadata_before_creating_csv() {
    let dir = scratch("fes-reject");
    let csv = dir.join("fes.csv");
    let csv_arg = csv.to_str().unwrap();
    for kt in ["0", "-1", "nan", "inf"] {
        let out = fes_output(&dir, Some(kt), &["--csv-metadata", "--csv", csv_arg]);
        assert!(!out.status.success(), "{kt} succeeded");
        assert!(!csv.exists(), "{kt} created the csv");
    }
    let plain = fes_output(&dir, Some("0"), &["--csv", csv_arg]);
    assert!(!plain.status.success());
    assert!(!csv.exists());

    let bad = dir.join("bad.json");
    std::fs::write(&bad, "{}\n").unwrap();
    let out = fes_output(
        &dir,
        Some("1"),
        &["--provenance-json", bad.to_str().unwrap(), "--csv", csv_arg],
    );
    assert!(
        !out.status.success(),
        "stderr {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!csv.exists());
}

#[test]
fn cli_refuses_an_incompatible_producer_before_it_reads_the_points() {
    let dir = scratch("fes-incompatible");
    let csv = dir.join("fes.csv");
    let record = dir.join("record.json");
    let mut newer_protocol = sample_provenance();
    newer_protocol.protocol_major = 2;
    let mut other_layout = sample_provenance();
    other_layout.protocol_family = "eindir.objective".into();
    other_layout.abi_layout_revision = 99;
    for (producer, reason) in [
        (newer_protocol, "eon.objective artifact: protocol 2"),
        (
            other_layout,
            "eindir.objective artifact: eindir objective layout 99",
        ),
    ] {
        std::fs::write(&record, provenance_json(&producer)).unwrap();
        let out = Command::new(landfold_bin())
            .arg("fes")
            .arg("--input")
            .arg(dir.join("no-such-points.dat"))
            .arg("--provenance-json")
            .arg(&record)
            .arg("--csv")
            .arg(&csv)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success());
        assert!(stderr.contains(reason), "{stderr}");
        assert!(!csv.exists());
    }
}

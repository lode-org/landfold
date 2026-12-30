//! The build script finds the commit of the eindir-core that landfold links.

#[allow(dead_code)]
#[path = "../build.rs"]
mod build;

use std::fs;
use std::path::Path;

const PACKAGED: &str = "1111111111111111111111111111111111111111";
const CHECKOUT: &str = "2222222222222222222222222222222222222222";
const LANDFOLD: &str = "0.0.0";
const REGISTRY: &str = "registry+https://github.com/rust-lang/crates.io-index";

fn package(name: &str, version: &str, source: Option<&str>) -> String {
    let source = source.map_or_else(String::new, |text| format!("source = \"{text}\"\n"));
    format!("[[package]]\nname = \"{name}\"\nversion = \"{version}\"\n{source}\n")
}

fn landfold(dependency: &str) -> String {
    landfold_from(LANDFOLD, None, dependency)
}

fn landfold_from(version: &str, source: Option<&str>, dependency: &str) -> String {
    let own = package("landfold", version, source);
    format!(
        "{}dependencies = [\n \"approx\",\n \"{dependency}\",\n]\n\n",
        own.trim_end_matches('\n').to_owned() + "\n"
    )
}

fn store(root: &Path, folder: &str, version: &str, commit: &str) {
    let folder = root.join(folder);
    fs::create_dir_all(&folder).expect("package folder");
    fs::write(
        folder.join("Cargo.toml"),
        format!("[package]\nname = \"eindir-core\"\nversion = \"{version}\"\n"),
    )
    .expect("manifest");
    fs::write(
        folder.join(".cargo_vcs_info.json"),
        format!(
            "{{\n  \"git\": {{\n    \"sha1\": \"{commit}\"\n  }},\n  \"path_in_vcs\": \"\"\n}}"
        ),
    )
    .expect("commit record");
}

fn root(name: &str) -> std::path::PathBuf {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_dir_all(&root);
    root
}

#[test]
fn a_registry_package_names_its_own_commit() {
    let root = root("registry");
    store(&root, "eindir-core-7.8.9", "7.8.9", PACKAGED);
    let lock = package("eindir-core", "7.8.9", Some(REGISTRY)) + &landfold("eindir-core");
    let roots = [root];
    assert_eq!(
        build::eindir_revision(&lock, LANDFOLD, &roots).as_deref(),
        Some(PACKAGED)
    );
}

#[test]
fn a_vendored_package_counts_only_with_the_locked_version() {
    let root = root("vendor");
    store(&root, "eindir-core", "7.8.9", PACKAGED);
    let roots = [root];
    let found = |version| {
        let lock = package("eindir-core", version, Some(REGISTRY)) + &landfold("eindir-core");
        build::eindir_revision(&lock, LANDFOLD, &roots)
    };
    assert_eq!(found("7.8.9").as_deref(), Some(PACKAGED));
    assert_eq!(found("7.8.10"), None);
}

#[test]
fn the_version_of_a_dependency_is_not_that_of_the_package() {
    let root = root("dependency-version");
    store(&root, "eindir-core", "7.8.9", PACKAGED);
    let manifest = root.join("eindir-core/Cargo.toml");
    let text = fs::read_to_string(&manifest).expect("manifest");
    fs::write(
        &manifest,
        text + "\n[dependencies.dlpk]\nversion = \"0.6.0\"\n",
    )
    .expect("manifest with a dependency");
    let lock = package("eindir-core", "0.6.0", Some(REGISTRY)) + &landfold("eindir-core");
    assert_eq!(build::eindir_revision(&lock, LANDFOLD, &[root]), None);
}

#[test]
fn a_package_without_a_clean_commit_has_no_known_commit() {
    let root = root("unclean");
    store(&root, "eindir-core-7.8.9", "7.8.9", PACKAGED);
    let lock = package("eindir-core", "7.8.9", Some(REGISTRY)) + &landfold("eindir-core");
    let record = root.join("eindir-core-7.8.9/.cargo_vcs_info.json");
    let roots = [root];
    fs::write(
        &record,
        format!("{{\n  \"git\": {{\n    \"sha1\": \"{PACKAGED}\",\n    \"dirty\": true\n  }}\n}}"),
    )
    .expect("record of a changed checkout");
    assert_eq!(build::eindir_revision(&lock, LANDFOLD, &roots), None);
    fs::remove_file(&record).expect("package without a record");
    assert_eq!(build::eindir_revision(&lock, LANDFOLD, &roots), None);
}

#[test]
fn a_cargo_configuration_names_its_directory_sources() {
    let config = "[source.crates-io]\nreplace-with = \"vendored-sources\"\n\n\
                  [source.vendored-sources]\ndirectory = \"vendor\" # cargo vendor\n\n\
                  [source.other]\n  directory='/opt/crates'\n\n\
                  [source]\nthird.directory = \"third\"\n# directory = \"no\"\n";
    let found: Vec<&str> = build::directory_sources(config).collect();
    assert_eq!(found, ["vendor", "/opt/crates", "third"]);
}

#[test]
fn a_git_source_names_the_commit_in_the_lock() {
    let source = format!("git+https://example.org/eindir?branch=main#{CHECKOUT}");
    let lock = package("eindir-core", "7.8.9", Some(&source)) + &landfold("eindir-core");
    assert_eq!(
        build::eindir_revision(&lock, LANDFOLD, &[]).as_deref(),
        Some(CHECKOUT)
    );
}

#[test]
fn a_second_eindir_of_another_crate_is_not_taken() {
    let root = root("two");
    store(&root, "eindir-core-0.6.0", "0.6.0", CHECKOUT);
    store(&root, "eindir-core-7.8.9", "7.8.9", PACKAGED);
    let lock = package("eindir-core", "0.6.0", Some(REGISTRY))
        + &package("eindir-core", "7.8.9", Some(REGISTRY))
        + &landfold("eindir-core 7.8.9");
    let roots = [root];
    assert_eq!(
        build::eindir_revision(&lock, LANDFOLD, &roots).as_deref(),
        Some(PACKAGED)
    );
}

#[test]
fn a_path_dependency_has_no_known_commit() {
    let lock = package("eindir-core", "7.8.9", None) + &landfold("eindir-core");
    assert_eq!(build::eindir_revision(&lock, LANDFOLD, &[]), None);
}

#[test]
fn the_lock_of_a_crate_that_depends_on_landfold_comes_first() {
    let root = root("consumer");
    let consumer = root.join("consumer");
    let manifest = root.join("landfold");
    let out = consumer.join("target/debug/build/landfold/out");
    for folder in [&out, &manifest] {
        fs::create_dir_all(folder).expect("folder");
    }
    let own = manifest.join("Cargo.lock");
    let lock = consumer.join("Cargo.lock");
    let found = || build::lock_of_build(&manifest, &out, LANDFOLD);

    fs::write(&lock, package("other", "0.0.0", None)).expect("lock without landfold");
    assert_eq!(found(), own);
    fs::write(&lock, landfold("eindir-core")).expect("lock with landfold");
    assert_eq!(found(), lock);
    assert_eq!(build::lock_of_build(&manifest, &out, "0.0.1"), own);

    // The lock takes landfold from a registry, and this folder is a checkout.
    let registry = landfold_from(LANDFOLD, Some(REGISTRY), "eindir-core");
    fs::write(&lock, registry).expect("lock with a released landfold");
    assert_eq!(found(), own);
    for mark in [".cargo-ok", ".cargo-checksum.json"] {
        fs::write(manifest.join(mark), "").expect("mark of Cargo");
        assert_eq!(found(), lock);
        fs::remove_file(manifest.join(mark)).expect("mark of Cargo");
    }
    fs::write(&lock, landfold("eindir-core")).expect("lock with landfold");

    let checkout = "[package]\nname = \"landfold\"\n";
    fs::write(consumer.join("Cargo.toml"), checkout).expect("another checkout");
    assert_eq!(found(), own);
    assert_eq!(
        build::lock_of_build(&manifest, &manifest.join("target/out"), LANDFOLD),
        own
    );
}

#[test]
fn each_version_of_landfold_in_a_lock_has_its_own_eindir() {
    let root = root("versions");
    store(&root, "eindir-core-0.6.0", "0.6.0", CHECKOUT);
    store(&root, "eindir-core-7.8.9", "7.8.9", PACKAGED);
    let roots = [root.clone()];
    let lock = package("eindir-core", "0.6.0", Some(REGISTRY))
        + &package("eindir-core", "7.8.9", Some(REGISTRY))
        + &landfold_from("0.0.1", Some(REGISTRY), "eindir-core 0.6.0")
        + &landfold("eindir-core 7.8.9");
    let found = |version| build::eindir_revision(&lock, version, &roots);
    assert_eq!(found(LANDFOLD).as_deref(), Some(PACKAGED));
    assert_eq!(found("0.0.1").as_deref(), Some(CHECKOUT));

    let (manifest, out) = (root.join("landfold"), root.join("target/out"));
    fs::write(root.join("Cargo.lock"), &lock).expect("lock");
    assert_eq!(
        build::lock_of_build(&manifest, &out, LANDFOLD),
        root.join("Cargo.lock")
    );
    let twice = lock + &landfold_from(LANDFOLD, Some(REGISTRY), "eindir-core 0.6.0");
    fs::write(root.join("Cargo.lock"), twice).expect("lock with one version twice");
    assert_eq!(
        build::lock_of_build(&manifest, &out, LANDFOLD),
        manifest.join("Cargo.lock")
    );
}

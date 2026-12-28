//! Tells the library which commit of eindir-core it is built with.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

fn valid_revision(value: &str) -> bool {
    value.len() == 40 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// The version and the source of the eindir-core that landfold itself depends
/// on. A lock can hold a second eindir-core for another crate. Then the entry
/// of landfold names the version, and the source if two have the same version.
fn locked_eindir(lock: &str) -> Option<(&str, Option<&str>)> {
    fn field<'a>(package: &'a str, name: &str) -> Option<&'a str> {
        package.lines().find_map(|line| {
            line.strip_prefix(name)?
                .strip_prefix(" = \"")?
                .strip_suffix('"')
        })
    }
    let packages = || lock.split("[[package]]").skip(1);
    let mut wanted = packages()
        .find(|package| field(package, "name") == Some("landfold"))?
        .lines()
        .find_map(|line| {
            let mut words = line
                .trim()
                .strip_prefix('"')?
                .strip_suffix("\",")?
                .split(' ');
            (words.next() == Some("eindir-core")).then_some(words)
        })?;
    let version = wanted.next();
    let source = wanted
        .next()
        .map(|text| text.trim_matches(|sign| sign == '(' || sign == ')'));
    packages()
        .filter(|package| field(package, "name") == Some("eindir-core"))
        .map(|package| (field(package, "version"), field(package, "source")))
        .find(|(found, origin)| {
            version.is_none_or(|text| *found == Some(text))
                && source.is_none_or(|text| origin.is_some_and(|full| full.starts_with(text)))
        })
        .and_then(|(found, origin)| Some((found?, origin)))
}

/// The commit in `.cargo_vcs_info.json`, which `cargo package` puts into every
/// package that it makes from a git checkout.
fn packaged_revision(info: &Path) -> Option<String> {
    let text = fs::read_to_string(info).ok()?;
    let value = text.split_once("\"sha1\"")?.1.split('"').nth(1)?;
    valid_revision(value).then(|| value.to_owned())
}

/// The folders in which Cargo keeps the sources of registry packages: those of
/// `CARGO_HOME`, and the folder of `cargo vendor` that a Cargo configuration
/// at or above `manifest` names.
fn source_roots(manifest: &Path) -> Vec<PathBuf> {
    let home = std::env::var_os("CARGO_HOME")
        .map(PathBuf::from)
        .or_else(|| Some(std::env::home_dir()?.join(".cargo")));
    let mut roots: Vec<PathBuf> = home
        .iter()
        .filter_map(|home| fs::read_dir(home.join("registry/src")).ok())
        .flatten()
        .filter_map(|entry| Some(entry.ok()?.path()))
        .collect();
    let folders = manifest.ancestors().map(|folder| folder.join(".cargo"));
    for folder in folders.chain(home) {
        for name in ["config.toml", "config"] {
            let Ok(text) = fs::read_to_string(folder.join(name)) else {
                continue;
            };
            let base = folder.parent().unwrap_or(&folder);
            roots.extend(text.lines().filter_map(|line| {
                let value = line.trim().strip_prefix("directory")?.trim_start();
                let value = value.strip_prefix('=')?.trim().trim_matches(['"', '\'']);
                Some(base.join(value))
            }));
        }
    }
    roots
}

pub(crate) fn eindir_revision(lock: &str, roots: &[PathBuf]) -> Option<String> {
    let (version, source) = locked_eindir(lock)?;
    let source = source?;
    if source.starts_with("git+") {
        let commit = source.rsplit_once('#')?.1;
        return valid_revision(commit).then(|| commit.to_owned());
    }
    let versioned = format!("eindir-core-{version}");
    let found: BTreeSet<String> = roots
        .iter()
        .flat_map(|root| {
            let plain = root.join("eindir-core");
            let same = fs::read_to_string(plain.join("Cargo.toml"))
                .is_ok_and(|text| text.contains(&format!("\nversion = \"{version}\"\n")));
            [Some(root.join(&versioned)), same.then_some(plain)]
        })
        .flatten()
        .filter_map(|package| packaged_revision(&package.join(".cargo_vcs_info.json")))
        .collect();
    // Two registries can serve different packages of one version.
    if found.len() == 1 {
        found.into_iter().next()
    } else {
        None
    }
}

fn main() {
    println!("cargo:rerun-if-env-changed=LANDFOLD_EINDIR_REVISION");
    println!("cargo:rerun-if-env-changed=CARGO_HOME");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=Cargo.lock");
    let revision = match std::env::var("LANDFOLD_EINDIR_REVISION") {
        Ok(value) if valid_revision(&value) => value,
        Ok(_) => panic!("LANDFOLD_EINDIR_REVISION must be a 40-digit hexadecimal commit"),
        Err(_) => {
            let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
            fs::read_to_string(manifest.join("Cargo.lock"))
                .ok()
                .and_then(|lock| eindir_revision(&lock, &source_roots(manifest)))
                .unwrap_or_else(|| {
                    println!(
                        "cargo:warning=The commit of eindir-core is not known, so records of \
                         rgpot cannot name it. Set LANDFOLD_EINDIR_REVISION to that commit."
                    );
                    "unknown".into()
                })
        }
    };
    println!("cargo:rustc-env=LANDFOLD_EINDIR_REVISION={revision}");
}

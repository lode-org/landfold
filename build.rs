//! Tells the library which commit of eindir-core it is built with.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

fn valid_revision(value: &str) -> bool {
    value.len() == 40 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// The value of a line `name = "value"` in an entry of a lock.
fn field<'a>(package: &'a str, name: &str) -> Option<&'a str> {
    package.lines().find_map(|line| {
        line.strip_prefix(name)?
            .strip_prefix(" = \"")?
            .strip_suffix('"')
    })
}

/// The entry of this version of landfold. A lock can also hold another version.
/// If it holds this one from two sources, nothing says which of them is built.
fn landfold_entry<'a>(lock: &'a str, version: &str) -> Option<&'a str> {
    let mut entries = lock.split("[[package]]").skip(1).filter(|package| {
        field(package, "name") == Some("landfold") && field(package, "version") == Some(version)
    });
    entries.next().filter(|_| entries.next().is_none())
}

/// The version and the source of the eindir-core that landfold itself depends
/// on. A lock can hold a second eindir-core for another crate. Then the entry
/// of landfold names the version, and the source if two have the same version.
fn locked_eindir<'a>(lock: &'a str, landfold: &str) -> Option<(&'a str, Option<&'a str>)> {
    let packages = || lock.split("[[package]]").skip(1);
    let mut wanted = landfold_entry(lock, landfold)?.lines().find_map(|line| {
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
/// package that it makes from a git checkout. A package made from a checkout
/// with changes says so, and then no commit holds its source.
fn packaged_revision(info: &Path) -> Option<String> {
    let text = fs::read_to_string(info).ok()?;
    if text.contains("\"dirty\": true") {
        return None;
    }
    let value = text.split_once("\"sha1\"")?.1.split('"').nth(1)?;
    valid_revision(value).then(|| value.to_owned())
}

/// The folders that a Cargo configuration names as directory sources.
pub(crate) fn directory_sources(config: &str) -> impl Iterator<Item = &str> {
    config.lines().filter_map(|line| {
        let (key, value) = line.split_once('=')?;
        if key.trim().rsplit('.').next() != Some("directory") {
            return None;
        }
        let value = value.trim_start();
        let quote = value.chars().next().filter(|sign| "\"'".contains(*sign))?;
        value[1..].split_once(quote).map(|(folder, _)| folder)
    })
}

/// The folders in which Cargo keeps the sources of registry packages: those of
/// `CARGO_HOME`, and the folder of `cargo vendor` that a Cargo configuration
/// at or above `folder` names.
fn source_roots(folder: &Path) -> Vec<PathBuf> {
    let home = std::env::var_os("CARGO_HOME")
        .map(PathBuf::from)
        .or_else(|| Some(std::env::home_dir()?.join(".cargo")));
    let mut roots: Vec<PathBuf> = home
        .iter()
        .filter_map(|home| fs::read_dir(home.join("registry/src")).ok())
        .flatten()
        .filter_map(|entry| Some(entry.ok()?.path()))
        .collect();
    let folders = folder.ancestors().map(|above| above.join(".cargo"));
    for folder in folders.chain(home) {
        for name in ["config.toml", "config"] {
            let Ok(text) = fs::read_to_string(folder.join(name)) else {
                continue;
            };
            let base = folder.parent().unwrap_or(&folder);
            roots.extend(directory_sources(&text).map(|folder| base.join(folder)));
        }
    }
    roots
}

/// The commit of the eindir-core that `lock` names for this version of landfold.
pub(crate) fn eindir_revision(lock: &str, landfold: &str, roots: &[PathBuf]) -> Option<String> {
    let (version, source) = locked_eindir(lock, landfold)?;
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
            // The first version line is that of the package. Those of its
            // dependencies follow.
            let same = fs::read_to_string(plain.join("Cargo.toml")).is_ok_and(|text| {
                text.lines()
                    .find_map(|line| line.strip_prefix("version = "))
                    .is_some_and(|found| found.trim_matches('"') == version)
            });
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

/// The lock of the build that `out` belongs to. When another crate depends on
/// landfold, that crate's lock decides which eindir-core is linked. Cargo does
/// not name it, but its target folder is below it by default. Without such a
/// lock this is the one of landfold.
pub(crate) fn lock_of_build(manifest: &Path, out: &Path, version: &str) -> PathBuf {
    let own = manifest.join("Cargo.lock");
    // Cargo marks the packages that it unpacks or vendors. A lock that takes
    // landfold from a registry or from Git does not mean any other folder.
    let from_cargo = [".cargo-ok", ".cargo-checksum.json"]
        .iter()
        .any(|mark| manifest.join(mark).exists());
    let names_landfold = |text: &str| {
        landfold_entry(text, version)
            .is_some_and(|entry| from_cargo || field(entry, "source").is_none())
    };
    // The target folder can also be in another checkout of landfold, whose lock
    // says nothing about this one.
    let other_checkout = |folder: &Path| {
        fs::read_to_string(folder.join("Cargo.toml")).is_ok_and(|text| {
            text.lines()
                .find_map(|line| {
                    line.trim()
                        .strip_prefix("name")?
                        .trim_start()
                        .strip_prefix('=')
                })
                .is_some_and(|name| name.trim().trim_matches(['"', '\'']) == "landfold")
        })
    };
    out.ancestors()
        .take_while(|folder| *folder != manifest)
        .filter(|folder| {
            fs::read_to_string(folder.join("Cargo.lock")).is_ok_and(|text| names_landfold(&text))
        })
        .find(|folder| !other_checkout(folder))
        .map_or(own, |folder| folder.join("Cargo.lock"))
}

fn main() {
    // Checkouts that share a target folder also share this compiled script and
    // its last output. So the folder is not that of `env!`, and the full path of
    // the lock makes Cargo run the script again for another checkout.
    let manifest = PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR").expect("Cargo names the package folder"),
    );
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("Cargo names the output folder"));
    let version = env!("CARGO_PKG_VERSION");
    let lock = lock_of_build(&manifest, &out, version);
    let folder = lock.parent().unwrap_or(&manifest);
    println!("cargo:rerun-if-env-changed=LANDFOLD_EINDIR_REVISION");
    println!("cargo:rerun-if-env-changed=CARGO_HOME");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={}", lock.display());
    let revision = match std::env::var("LANDFOLD_EINDIR_REVISION") {
        Ok(value) if valid_revision(&value) => value,
        Ok(_) => panic!("LANDFOLD_EINDIR_REVISION must be a 40-digit hexadecimal commit"),
        Err(_) => fs::read_to_string(&lock)
            .ok()
            .and_then(|lock| eindir_revision(&lock, version, &source_roots(folder)))
            .unwrap_or_else(|| {
                println!(
                    "cargo:warning=The commit of eindir-core is not known, so records of \
                     rgpot cannot name it. Set LANDFOLD_EINDIR_REVISION to that commit."
                );
                "unknown".into()
            }),
    };
    println!("cargo:rustc-env=LANDFOLD_EINDIR_REVISION={revision}");
}

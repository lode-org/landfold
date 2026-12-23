//! Tells the library which commit of eindir-core it is built with.

use std::path::Path;

/// The releases of eindir-core that `Cargo.lock` can name, with the commit
/// that each was packaged from. Cargo writes that commit to
/// `.cargo_vcs_info.json` in the package.
const EINDIR_RELEASES: [(&str, &str); 1] = [("0.6.0", "b0131396b562b65353c1d525bb5fb06b6c5545b3")];

fn valid_revision(value: &str) -> bool {
    value.len() == 40 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn locked_eindir_revision(lockfile: &Path) -> Option<String> {
    let lock = std::fs::read_to_string(lockfile).ok()?;
    let package = lock
        .split("[[package]]")
        .find(|package| package.contains("\nname = \"eindir-core\"\n"))?;
    EINDIR_RELEASES
        .iter()
        .find(|(version, _)| package.contains(&format!("\nversion = \"{version}\"\n")))
        .map(|(_, revision)| (*revision).to_owned())
}

fn main() {
    println!("cargo:rerun-if-env-changed=LANDFOLD_EINDIR_REVISION");
    println!("cargo:rerun-if-changed=Cargo.lock");
    let revision = match std::env::var("LANDFOLD_EINDIR_REVISION") {
        Ok(value) if valid_revision(&value) => value,
        Ok(_) => panic!("LANDFOLD_EINDIR_REVISION must be a 40-digit hexadecimal commit"),
        Err(_) => {
            let lockfile = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.lock");
            locked_eindir_revision(&lockfile).unwrap_or_else(|| "unknown".into())
        }
    };
    println!("cargo:rustc-env=LANDFOLD_EINDIR_REVISION={revision}");
}

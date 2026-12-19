#!/usr/bin/env bash
# Package a Linux x86-64 CLI and a CPython 3.12 wheel from one Cargo lock.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(uname -sm) == 'Linux x86_64' ]] || { echo 'Expected Linux x86_64' >&2; exit 1; }
run=(uv run --no-project --python 3.12)
version=$("${run[@]}" python -c 'import tomllib; print(tomllib.load(open("Cargo.toml", "rb"))["package"]["version"])')
out=${1:-"$PWD/dist"}/v$version
mkdir -p "$out"
out=$(cd "$out" && pwd)
cli=landfold-$version-linux-x86_64
cargo build --release --locked --bin landfold
install -m 755 "${CARGO_TARGET_DIR:-target}/release/landfold" "$out/$cli"
[[ $("$out/$cli" --version) == "landfold $version" ]]
"${run[@]}" --with 'maturin>=1.7,<2' maturin build --locked --release -i python --out "$out"
wheels=("$out/landfold-$version-cp312-cp312-"*x86_64.whl)
[[ ${#wheels[@]} -eq 1 && -f ${wheels[0]} ]]
"${run[@]}" --with "${wheels[0]}[chemparseplot]" --with pytest python -m pytest -q tests/python
(
    cd "$out"
    sha256sum "$cli" "${wheels[0]##*/}" > SHA256SUMS
    sha256sum -c SHA256SUMS
    readelf --version-info "$cli" | grep -oE 'GLIBC_[0-9.]+' | sort -Vu | tail -1
)

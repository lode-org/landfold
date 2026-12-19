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
# Keep panic locations useful without publishing the builder's home or checkout.
if [[ -z ${CARGO_ENCODED_RUSTFLAGS:-} && -n ${RUSTFLAGS:-} ]]; then
    read -r -a flags <<< "$RUSTFLAGS"
    printf -v CARGO_ENCODED_RUSTFLAGS '%s\x1f' "${flags[@]}"
    CARGO_ENCODED_RUSTFLAGS=${CARGO_ENCODED_RUSTFLAGS%
install -m 755 "${CARGO_TARGET_DIR:-target}/release/landfold" "$out/$cli"
[[ $("$out/$cli" --version) == "landfold $version" ]]
"${run[@]}" --with 'maturin>=1.7,<2' maturin build --locked --release -i python --out "$out"
wheels=("$out/landfold-$version-cp312-cp312-"*x86_64.whl)
[[ ${#wheels[@]} -eq 1 && -f ${wheels[0]} ]]
"${run[@]}" python - "$out/$cli" "${wheels[0]}" <<'PY'
from pathlib import Path
import sys
from zipfile import ZipFile

def check(name, data):
    for path in (Path.home(), Path.cwd()):
        if path != Path("/") and bytes(path) + b"/" in data:
            raise SystemExit(f"Builder path in {name}")

check(sys.argv[1], Path(sys.argv[1]).read_bytes())
with ZipFile(sys.argv[2]) as archive:
    for member in archive.namelist():
        check(member, archive.read(member))
PY
"${run[@]}" --with "${wheels[0]}[chemparseplot]" --with pytest python -m pytest -q tests/python
(
    cd "$out"
    sha256sum "$cli" "${wheels[0]##*/}" > SHA256SUMS
    sha256sum -c SHA256SUMS
    readelf --version-info "$cli" | grep -oE 'GLIBC_[0-9.]+' | sort -Vu | tail -1
)
\x1f'}
fi
for mapping in "$HOME=/build" "${CARGO_HOME:-$HOME/.cargo}=/cargo" "$PWD=/landfold"; do
    CARGO_ENCODED_RUSTFLAGS="${CARGO_ENCODED_RUSTFLAGS:+$CARGO_ENCODED_RUSTFLAGS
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
\x1f'}--remap-path-prefix=$mapping"
done
export CARGO_ENCODED_RUSTFLAGS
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

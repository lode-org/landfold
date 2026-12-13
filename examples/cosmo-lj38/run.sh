#!/usr/bin/env bash
# LJ38 teaching map: landmarks -> embed -> project -> FES -> xyzrender.
# Exercise 5 parameters: fun-hd 5,8,1  fun-ld 5,2,2  kT=0.168
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
LANDFOLD="${LANDFOLD:-}"
if [ -z "$LANDFOLD" ]; then
  if [ -x "$ROOT/../../target/release/landfold" ]; then
    LANDFOLD="$ROOT/../../target/release/landfold"
  elif command -v landfold >/dev/null; then
    LANDFOLD="$(command -v landfold)"
  else
    echo "landfold binary not found; set LANDFOLD=" >&2
    exit 1
  fi
elif [ ! -x "$LANDFOLD" ]; then
  # relative to the caller's cwd
  if [ -x "$OLDPWD/$LANDFOLD" ]; then
    LANDFOLD="$OLDPWD/$LANDFOLD"
  else
    echo "LANDFOLD=$LANDFOLD is not executable" >&2
    exit 1
  fi
fi
echo "using $LANDFOLD"

mkdir -p out
# Use the row order of the measured committors for both views.
awk '{for(i=3;i<=12;i++) printf "%s ", $i; print ""}' ts.all > out/ts.cv
uv run --no-project --with numpy python ../../scripts/lj38_refs.py

# 200 landmarks (exercise used 500 on a longer out.all)
"$LANDFOLD" landmarks -D 10 -n 200 --seed 1 < out/ts.cv > out/lj38.lm

# Ceriotti reproduction (exercise 5). Full C++ mix-down is
# --preopt 100 --grid GW,21,201 --gopt 10 -v; teaching uses a short preopt.
"$LANDFOLD" embed -D 10 -d 2 -w --fun-hd ceriotti,5,8,1 --fun-ld ceriotti,5,2,2 \
  --preopt 40 < out/lj38.lm > out/lj38.ld

for sample in ts allrefs; do
  "$LANDFOLD" project -D 10 -d 2 -w \
    --high-file out/lj38.lm --low-file out/lj38.ld \
    --fun-hd 5,8,1 --fun-ld 5,2,2 \
    --grid 12,11,41 --refine 3 \
    < "out/$sample.cv" > "out/$sample.proj"
done

"$LANDFOLD" fes --input out/ts.proj --nx 80 --ny 80 --kt 0.168 --csv-metadata \
  --csv out/fes.csv --svg out/fes.svg

# Keep the teaching coordinates untouched. Ar is a drawing proxy for LJ sites.
for f in lj38_fcc.xyz lj38_ico.xyz lj38.17.xyz lj38.19.xyz lj38.xyz; do
  [ -f "$f" ] || continue
  sed 's/^X /Ar /' "$f" > "out/$f"
  uv run --no-project --with 'xyzrender>=0.3.8' --with resvg-py \
    xyzrender -t --orient --no-bonds --vdw --vdw-scale 0.28 --vdw-opacity 1 -S 480 --mol-color '#2a6f97' \
    -o "out/${f%.xyz}.png" "out/$f"
done

uv run --script "$ROOT/compose_fes.py"
uv run --script "$ROOT/compose_committor.py"
echo "wrote $ROOT/out"

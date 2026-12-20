#!/usr/bin/env bash
# Embed a precomputed structure distance block and project the book.
# Required env:
#   LANDFOLD  release landfold binary
#   WORK      directory with D_lm.dist, Q.dist, sigma.txt
# Optional:
#   INIT      existing LD table for --init (same n as D_lm)
set -euo pipefail
: "${LANDFOLD:?set LANDFOLD to the release binary}"
: "${WORK:?set WORK to the working directory}"
test -x "$LANDFOLD" || { echo "missing LANDFOLD=$LANDFOLD" >&2; exit 2; }
test -s "$WORK/D_lm.dist" || { echo "missing $WORK/D_lm.dist" >&2; exit 2; }
test -s "$WORK/Q.dist" || { echo "missing $WORK/Q.dist" >&2; exit 2; }
test -s "$WORK/sigma.txt" || { echo "missing $WORK/sigma.txt" >&2; exit 2; }

SIGMA=$(tr -d '[:space:]' < "$WORK/sigma.txt")
N=$(awk 'NF && $1 !~ /^#/ {print NF; exit}' "$WORK/D_lm.dist")
echo "# lfstruc nland=$N sigma=$SIGMA"

EMBED=(
  "$LANDFOLD" embed -D "$N" -d 2 --similarity
  --fun-hd "asinh,$SIGMA" --fun-ld "asinh,$SIGMA"
  --init-f --preopt 40 --steps 40 --center
)
if [ -n "${INIT:-}" ] && [ -s "$INIT" ]; then
  EMBED+=(--init "$INIT")
fi
"${EMBED[@]}" < "$WORK/D_lm.dist" > "$WORK/lm.ld" 2> "$WORK/lm.err"
echo "# embed $(tr '\n' ' ' < "$WORK/lm.err")"

"$LANDFOLD" project -D "$N" -d 2 --similarity \
  --fun-hd "asinh,$SIGMA" --fun-ld "asinh,$SIGMA" \
  --high-file "$WORK/D_lm.dist" --low-file "$WORK/lm.ld" \
  --grid 12,11,41 --refine 3 \
  < "$WORK/Q.dist" > "$WORK/all.proj" 2> "$WORK/all.err"
echo "# project lines=$(awk 'NF && $1 !~ /^#/ {c++} END{print c+0}' "$WORK/all.proj")"

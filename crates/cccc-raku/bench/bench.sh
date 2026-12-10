#!/usr/bin/env bash
# Time how long it takes to get the RakuAST of each file in files.txt.
#
#   MUTSU_REPO=path/to/mutsu bench/bench.sh [runs]
#
# MUTSU_REPO: a checkout of mutsu's `rakuast-json` branch, built with
#             `cargo build --release`. files.txt lists paths inside it.
# RAKU:       optional Rakudo `raku` binary, timed for comparison.
set -euo pipefail

runs=${1:-3}
here=$(cd "$(dirname "$0")" && pwd)
repo=${MUTSU_REPO:?set MUTSU_REPO to a mutsu checkout}
mutsu=${MUTSU:-$repo/target/release/mutsu}
mapfile -t files < <(sed "s#^#$repo/#" "$here/files.txt")

lines=$(cat "${files[@]}" | wc -l | tr -d ' ')
echo "files: ${#files[@]}, lines: $lines, runs: $runs"
echo "mutsu: $(git -C "$repo" rev-parse --short HEAD)"

TIMEFORMAT='%R'
measure() {
  local label=$1; shift
  local t
  for _ in $(seq "$runs"); do
    # A file that fails to parse still counts: its time is part of the run.
    t=$( { time "$@" >/dev/null 2>&1 || true; } 2>&1 )
    printf '%-28s %6.2fs  %5.1f ms/file\n' "$label" "$t" \
      "$(echo "$t * 1000 / ${#files[@]}" | bc -l)"
  done
}

mutsu_per_file() { for f in "${files[@]}"; do "$mutsu" --dump-rakuast-json "$f"; done; }
measure "mutsu, one process per file" mutsu_per_file

if [ -n "${RAKU:-}" ]; then
  echo "rakudo: $("$RAKU" -e 'print $*RAKU.compiler.version')"
  raku_per_file() { for f in "${files[@]}"; do "$RAKU" -e 'print @*ARGS[0].IO.slurp.AST.raku' "$f"; done; }
  raku_batch() { "$RAKU" -e 'try print .IO.slurp.AST.raku for @*ARGS' "${files[@]}"; }
  measure "rakudo, one process per file" raku_per_file
  measure "rakudo, one process" raku_batch
fi

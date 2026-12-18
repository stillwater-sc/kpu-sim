#!/usr/bin/env bash
# ============================================================================
# scripts/regenerate-runs.sh
# Regenerates the debug server's run directories: the tile-pipelining rungs and the big matmuls on 16 x 16 arrays.
# Each case runs at every level (L-B, L-T1, L-T2, L-CA) with its PE-array record (aflow), is checked, and gets a row
# in <root>/INDEX.md.
#
#   scripts/regenerate-runs.sh [--root <dir>] [--list] [name-pattern ...]
#
#   --root <dir>   where the run directories go (default: runs, which the debug server serves:
#                  python3 tools/debug-server/kpu_debug_server.py --root runs)
#   --list         print the cases and exit
#   name-pattern   run only the cases whose names match one of these shell patterns (e.g. 'pe16_mm*')
#
# Each case writes <root>/<name>/ (kpu-run --run-dir) and, for a generated program, <root>/programs/<name>.csp.
# A run directory is replaced only by its own case: other directories under <root> are left alone.
# Environment: BUILD (default build) holds tools/kpu-run/kpu-run and tools/csp-gen/kpu-csp-gen; LEVEL (default all)
# is kpu-run's --level: cycle-accurate for L-CA alone (no tflow/ then, so no tile-flow view).
#
# SPDX-License-Identifier: MIT
# Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
# ============================================================================
set -uo pipefail

cd "$(dirname "$0")/.."
BUILD=${BUILD:-build}
RUN="$BUILD/tools/kpu-run/kpu-run"
GEN="$BUILD/tools/csp-gen/kpu-csp-gen"
LEVEL=${LEVEL:-all}
ROOT=runs
LIST=0
PATTERNS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --root) ROOT=${2:?--root needs a directory}; shift 2 ;;
        --list) LIST=1; shift ;;
        -h|--help) sed -n 4,16p "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*) echo "regenerate-runs: unknown option $1" >&2; exit 2 ;;
        *) PATTERNS+=("$1"); shift ;;
    esac
done

PE16=tests/program/deploy/kpu_dmm_1x1_pe16.json
MESH=tests/program/deploy/kpu_dmm_4x4_pe16.json
CSP2=tests/program/csp2

# The cases: name | deck | aflow spec | the program, a checked-in file ("file:<path>") or csp-gen's arguments ("gen:...")
CASES=(
    # The tile-pipelining rungs (tests/program/csp2/README.md), the names the earlier runs used
    "pe16|$PE16|on|file:$CSP2/matmul_int8_32x16x32_t16_pe16.csp"
    "matmul_int8_32x64x32_k64_pe16|$PE16|on|file:$CSP2/matmul_int8_32x64x32_k64_pe16.csp"
    "matmul_int8_32x64x32_t16_pe16_l2acc|$PE16|on|file:$CSP2/matmul_int8_32x64x32_t16_pe16_l2acc.csp"
    # Big square matmuls on one 16 x 16 node, K reduced in the PEs (--tile-k K). 112 is the largest that fits:
    # a node holds A's and B's tiles and 2 C slots in its 16 L3 slots.
    "pe16_mm48_k48|$PE16|on|gen:--size 48 --tile 16 --tile-k 48"
    "pe16_mm64_k64|$PE16|on|gen:--size 64 --tile 16 --tile-k 64"
    "pe16_mm80_k80|$PE16|on|gen:--size 80 --tile 16 --tile-k 80"
    "pe16_mm96_k96|$PE16|on|gen:--size 96 --tile 16 --tile-k 96"
    "pe16_mm112_k112|$PE16|on|gen:--size 112 --tile 16 --tile-k 112"
    # A long K on one node, accumulated in L2 (16 merges a C tile) and reduced in the PEs
    "pe16_mm32x32x256_l2acc|$PE16|on|gen:--m 32 --n 32 --k 256 --tile 16"
    "pe16_mm32x32x256_k256|$PE16|on|gen:--m 32 --n 32 --k 256 --tile 16 --tile-k 256"
    # 128^3 on a 4 x 4 mesh of 16 x 16 nodes, K's tile from 16 (accumulated in L2) to 128 (in the PEs); a corner,
    # an inner and the far corner node recorded
    "mesh4_pe16_mm64|$MESH|node=0,node=5,node=15|gen:--size 64 --tile 16"
    "mesh4_pe16_mm128_k16|$MESH|node=0,node=5,node=15|gen:--size 128 --tile 16"
    "mesh4_pe16_mm128_k32|$MESH|node=0,node=5,node=15|gen:--size 128 --tile 16 --tile-k 32"
    "mesh4_pe16_mm128_k64|$MESH|node=0,node=5,node=15|gen:--size 128 --tile 16 --tile-k 64"
    "mesh4_pe16_mm128_k128|$MESH|node=0,node=5,node=15|gen:--size 128 --tile 16 --tile-k 128"
)

selected() {
    [ ${#PATTERNS[@]} -eq 0 ] && return 0
    local p
    for p in "${PATTERNS[@]}"; do
        # shellcheck disable=SC2053
        [[ $1 == $p ]] && return 0
    done
    return 1
}

if [ "$LIST" = 1 ]; then
    for c in "${CASES[@]}"; do
        IFS='|' read -r name deck aflow prog <<<"$c"
        selected "$name" && printf '%-40s %-45s %s\n' "$name" "$(basename "$deck")" "$prog"
    done
    exit 0
fi

for tool in "$RUN" "$GEN"; do
    [ -x "$tool" ] || { echo "regenerate-runs: $tool is not built (cmake --build $BUILD)" >&2; exit 2; }
done
mkdir -p "$ROOT/programs"
INDEX="$ROOT/INDEX.md"
ROWS=$(mktemp)
trap 'rm -f "$ROWS"' EXIT
failed=0
REV=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)

for c in "${CASES[@]}"; do
    IFS='|' read -r name deck aflow prog <<<"$c"
    selected "$name" || continue
    dir="$ROOT/$name"
    echo "== $name"
    case "$prog" in
        file:*) program=${prog#file:} ;;
        gen:*)
            program="$ROOT/programs/$name.csp"
            # shellcheck disable=SC2086
            if ! "$GEN" --algo matmul --dtype int8 ${prog#gen:} --target "$deck" -o "$program" >"$ROOT/programs/$name.gen.log" 2>&1; then
                echo "   csp-gen refused: $(tail -1 "$ROOT/programs/$name.gen.log")"
                printf '| %s | %s | %s | %s | refused by csp-gen | | | |\n' "$name" "$(basename "$deck")" "$LEVEL" "$REV" >>"$ROWS"
                failed=$((failed + 1))
                continue
            fi ;;
        *) echo "regenerate-runs: case $name: bad program \"$prog\"" >&2; exit 2 ;;
    esac
    rm -rf "$dir"
    levels=()
    [ "$LEVEL" = all ] || levels=(--level "$LEVEL")
    out=$("$RUN" --program "$program" --deploy "$deck" "${levels[@]}" --run-dir "$dir" --aflow "$aflow" 2>&1)
    code=$?
    clocks=$(grep -oE '[0-9]+ kpu cycles' <<<"$out" | head -1 | cut -d' ' -f1)
    if [ "$code" = 0 ] && grep -q "matches L-B's" <<<"$out"; then values="L-B's"; else values="**MISMATCH or failure (exit $code)**"; failed=$((failed + 1)); fi
    check=$(python3 tools/trace/aflow_check.py "$dir/aflow" --summary 2>&1)
    verdict=$(tail -1 <<<"$check" | tr -d ' ')
    [ "$verdict" = PASS ] || failed=$((failed + 1))
    # The invariants this record was checked for, on its own row: a partial rerun keeps older rows, and a record
    # without the array's map is not checked for A19 (#917), so a column heading cannot say what each row covers.
    covered=$(grep -oE '^  checked .*' <<<"$check" | awk '{print $2 "-" $NF}')
    [ -n "$covered" ] && verdict="$verdict ($covered)"
    # node 0's fires: "N fires; M waited past their interval, X clocks: causes"
    fires=$(grep -oE '[0-9]+ fires; [0-9]+ waited[^:]*(: .*)?' <<<"$check" | head -1)
    printf '%s\n' "$check" >"$dir/aflow_check.txt"
    echo "   $clocks clocks, values $values, aflow $verdict; node 0: ${fires:-no fires}"
    printf '| %s | %s | %s | %s | %s | %s | %s | %s |\n' "$name" "$(basename "$deck")" "$LEVEL" "$REV" "${clocks:-?}" "$values" \
        "$verdict" "${fires:-}" >>"$ROWS"
done

# The new index is written beside the old one and replaces it only when every write succeeded, so a failed write
# (a full disk) keeps the old index and the rows a partial rerun did not touch.
NEW="$INDEX.tmp.$$"
# A partial rerun keeps the other cases' rows from the last index, in the cases' order.
body=""
for c in "${CASES[@]}"; do
    IFS='|' read -r name _ <<<"$c"
    # grep's 1 is no row; 2 is a file it could not read, which must not publish an index missing that file's rows
    row=$(grep -m1 "^| $name |" "$ROWS"); st=$?
    if [ "$st" = 1 ] && [ -e "$INDEX" ]; then row=$(grep -m1 "^| $name |" "$INDEX"); st=$?; fi
    if [ "$st" -gt 1 ]; then
        echo "regenerate-runs: could not read the rows for $name; the previous index is kept" >&2
        exit 1
    fi
    [ -n "$row" ] && body+="$row"$'\n'
done
header="# Runs

Written by \`scripts/regenerate-runs.sh\`, last run $(date -u '+%Y-%m-%d %H:%M UTC').
A partial rerun keeps the other cases' rows, so each row says the kpu-run level and the revision it ran at.
KPU clocks are L-CA's, and values are every level's that ran, against L-B's (kpu-run's exit).
\`<run>/summary.txt\` has the levels, and \`<run>/aflow_check.txt\` has the array record's check; each row's aflow
verdict names the invariants its record was checked for (A19 needs a record that names its map, from #917 on).

| run | deck | level | revision | KPU clocks | values | aflow (the invariants checked) | node 0: fires, and the waits past their interval |
|---|---|---|---|---|---|---|---|"
# One write, whose status says whether it all reached the file; then the rename.
if ! printf '%s\n%s' "$header" "$body" >"$NEW" || ! mv -f "$NEW" "$INDEX"; then
    rm -f "$NEW"
    echo "regenerate-runs: could not write $INDEX; the previous index is kept" >&2
    exit 1
fi
echo
echo "wrote $INDEX"
[ "$failed" = 0 ] || { echo "regenerate-runs: $failed problem(s); see above" >&2; exit 1; }

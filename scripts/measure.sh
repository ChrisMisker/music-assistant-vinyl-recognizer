#!/usr/bin/env bash
# Measure one commit of the engine against another: the case library, the record cases and the full
# regression, replayed in a separate git worktree (never the working tree: every replay imports the
# engine fresh, so editing while it runs would mix versions). Prints each regression's summary
# against the baseline commit's newest run of the same kind, then a scorecard on the checked truths.
#
#   scripts/measure.sh <commit> <baseline-commit> [--skip-full] [--set NAME=VALUE]... [--off RULE]...
#
# A baseline commit without saved runs: measure it first (scripts/measure.sh <it> <it>). For a rule
# switched off, give the same commit twice: the run is compared with that commit's plain run.
# Settings in .measure.env (untracked):
#   MEASURE_WORKTREE         a worktree of this repo used only for measuring (git worktree add --detach)
#   MEASURE_COLLECTION       the Discogs collection DB the case replays use
#   MEASURE_LIBRARY_CASES    file with the case library's recording folders (whitespace-separated)
#   MEASURE_RECORD_CASES     file with the record cases' recording folders
# The worktree's debug-recordings must be a symlink to this repo's, so all runs land in one place.
set -euo pipefail
cd "$(dirname "$0")/.."
# keep a Mac awake for the whole measurement: each replay holds its own caffeinate, but between two
# replays nothing did, and idle sleep took over (2026-12-23: two hours asleep in one queue)
if command -v caffeinate >/dev/null; then caffeinate -is -w $$ & fi
[[ -f .measure.env ]] && source .measure.env
: "${MEASURE_WORKTREE:?set it in .measure.env}" "${MEASURE_COLLECTION:?}"
: "${MEASURE_LIBRARY_CASES:?}" "${MEASURE_RECORD_CASES:?}"

COMMIT=$(git rev-parse --short "${1:?commit to measure}")
BASE=$(git rev-parse --short "${2:?baseline commit}")
shift 2
FULL=1
EXTRA=()
while (($#)); do
  case $1 in
    --skip-full) FULL=0 ;;
    --set | --off) EXTRA+=("$1" "$2"); shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
SAVED=()

replay() {  # replay <name> <regression options...>: run, print the summary, remember the saved run
  local name=$1 out
  shift
  echo "--- $name ($(date +%H:%M))"
  out=$(cd "$MEASURE_WORKTREE" && nice -n 10 uv run python scripts/regression.py "$@" \
    --baseline-commit "$BASE" ${EXTRA[@]+"${EXTRA[@]}"} 2>&1) || { echo "$out" | tail -20; exit 1; }
  echo "$out" | grep -E "^Baseline|^(recent|older) " || true
  echo "changed passages: $(echo "$out" | grep -cE "^  20[0-9]{6}-[0-9]{6} .*(→|new passage|passage gone)" || true)"
  SAVED+=("$(echo "$out" | sed -n 's/^Saved: //p')")
}

git -C "$MEASURE_WORKTREE" checkout -q --detach "$COMMIT"
echo "=== measuring $(git -C "$MEASURE_WORKTREE" log --oneline -1) against $BASE"
CASES=(--service shazam --collection "$MEASURE_COLLECTION" --keep-logs --jobs 2)
replay library --library "$MEASURE_LIBRARY_CASES" "${CASES[@]}"
replay record --library "$MEASURE_RECORD_CASES" "${CASES[@]}"
((FULL)) && replay full --jobs 3

echo "=== scorecard on the checked truths: $COMMIT (library, record)"
uv run python scripts/scorecard.py "${SAVED[@]:0:2}"
echo "=== done $(date +%H:%M)"

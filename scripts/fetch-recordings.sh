#!/usr/bin/env bash
# Copy finished input recordings (+ their session logs) and a database snapshot to this Mac.
#
#   scripts/fetch-recordings.sh [--delete] [--wav] [--idle-minutes N]
#
# Needs the provider setting "Record the input stream for debugging" (advanced). Only sessions
# whose files have not changed for --idle-minutes (default 2) are copied, so a recording that is
# still running is never cut off; fetch again later for it. Files land in
# $RECORDINGS_DIR/<timestamp>/ (default ./debug-recordings, git-ignored: audio of your own
# records, never commit it). Segments are stored as FLAC (lossless, ~60 % of the WAV size; each
# file is verified sample by sample before its WAV is deleted); --wav keeps WAV. Needs ffmpeg.
# Every file is checked against a SHA-256 taken on the host and fetched again if it differs
# (up to 3 times). --delete removes exactly the copied files on the HA host afterwards, and only
# when every file arrived intact (never the live database).
# Database copies identical to earlier fetched ones are stored as APFS clones (on disk once).
# Replay them offline: uv run python scripts/replay_recording.py <folder> --report --oracle

source "$(dirname "$0")/_common.sh"

DELETE=0
KEEP_WAV=0
IDLE_MINUTES=2
while [[ $# -gt 0 ]]; do
  case "$1" in
    --delete) DELETE=1 ;;
    --wav) KEEP_WAV=1 ;;
    --idle-minutes) shift; IDLE_MINUTES="${1:-}" ;;
    -h | --help) sed -n '2,16p' "$0"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
  shift
done
[[ "$IDLE_MINUTES" =~ ^[0-9]+$ ]] || die "--idle-minutes needs a whole number"
if [[ $KEEP_WAV == 0 ]] && ! command -v ffmpeg >/dev/null; then
  die "ffmpeg not found (brew install ffmpeg), or use --wav"
fi

resolve_container
resolve_runtime
REC_DIR="$MA_DATA_DIR/$PACKAGE/recordings"
DB="$MA_DATA_DIR/$PACKAGE/fingerprints.sqlite3"
[[ "$REC_DIR" == */vinyl_recognizer/recordings ]] || die "refusing recordings dir $REC_DIR"

log "Looking for finished recording sessions on $MA_CONTAINER (idle >= ${IDLE_MINUTES} min)"
names="$(remote "$DOCKER exec -i '$MA_CONTAINER' '$CONTAINER_PY' -" <<PY
import os, re, time
from collections import defaultdict
folder = "$REC_DIR"
groups = defaultdict(list)
for name in os.listdir(folder) if os.path.isdir(folder) else []:
    if re.fullmatch(r"\d{8}-\d{6}(_\d\d\.wav|_db\.sqlite3|\.log)", name):
        groups[name[:15]].append(name)
now = time.time()
for started, files in sorted(groups.items()):
    newest = max(os.path.getmtime(os.path.join(folder, name)) for name in files)
    if now - newest >= $IDLE_MINUTES * 60:
        print("\n".join(sorted(files)))
PY
)"
if [[ -z "$names" ]]; then
  log "Nothing to fetch (no finished recordings; a running one is fetched after it ends)"
  exit 0
fi
while IFS= read -r name; do
  [[ "$name" =~ ^[0-9]{8}-[0-9]{6}(_[0-9]{2}\.wav|_db\.sqlite3|\.log)$ ]] || die "unexpected file '$name'"
done <<<"$names"
name_args="$(tr '\n' ' ' <<<"$names")"

BASE="${RECORDINGS_DIR:-$REPO_ROOT/debug-recordings}"
STAMP="$(date +%Y%m%d-%H%M%S)"
# Fetched and compressed in a staging folder, moved into place (one rename) only when complete and
# verified: a regression or replay running meanwhile never reads a half-written file (2026-12-25:
# two runs crashed on a fingerprints.sqlite3 being copied, "database disk image is malformed").
# The staging folder holds no segments itself and matches no recording glob, so runs skip it.
FINAL="$BASE/$STAMP"
DEST="$BASE/.staging/$STAMP"
[[ ! -e "$FINAL" ]] || die "$FINAL exists already"
mkdir -p "$DEST"

ATTEMPTS=3
container_py() { remote "$DOCKER exec -i '$MA_CONTAINER' '$CONTAINER_PY' -"; }
local_sha() { shasum -a 256 "$1" | cut -d' ' -f1; }

# Sizes and SHA-256 of the files on the HA host, computed inside the container: every copy is
# checked against them, and a copy that differs (a dropped SSH stream, 2026-11-22/23) is fetched
# again, at most $ATTEMPTS times.
log "Checksumming $(wc -l <<<"$names" | tr -d ' ') files on $MA_CONTAINER"
sums="$(container_py <<PY
import hashlib, os
for name in """$names""".split():
    h = hashlib.sha256()
    with open(os.path.join("$REC_DIR", name), "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    print(name, h.hexdigest())
PY
)"
[[ "$(wc -l <<<"$sums")" == "$(wc -l <<<"$names")" ]] || die "could not checksum the recordings"

# fetch_verified <local file> <expected sha256> <command that writes the file to stdout...>
fetch_verified() {
  local dest="$1" expected="$2" try
  shift 2
  for ((try = 1; try <= ATTEMPTS; try++)); do
    # </dev/null: ssh would otherwise read the caller's stdin, e.g. the rest of the file list
    # in the copy loop below, which then ended after the first file (2026-11-23)
    if "$@" >"$dest" </dev/null && [[ "$(local_sha "$dest")" == "$expected" ]]; then
      return 0
    fi
    warn "$(basename "$dest"): copy $try/$ATTEMPTS incomplete or different, retrying"
  done
  rm -f "$dest"
  return 1
}

log "Copying and verifying the files"
failed=()
while read -r name sha; do
  fetch_verified "$DEST/$name" "$sha" remote "$DOCKER exec '$MA_CONTAINER' cat '$REC_DIR/$name'" ||
    failed+=("$name")
done <<<"$sums"

log "Copying a consistent, verified snapshot of the fingerprint database"
SNAP="$REC_DIR/.snapshot-$(date +%s).sqlite3"
snap_sha="$(container_py <<PY
import hashlib, sqlite3
src = sqlite3.connect("file:$DB?mode=ro", uri=True)
dst = sqlite3.connect("$SNAP"); src.backup(dst); dst.close(); src.close()
h = hashlib.sha256()
with open("$SNAP", "rb") as f:  # in blocks: the HA host has little free memory
    for block in iter(lambda: f.read(1 << 20), b""):
        h.update(block)
print(h.hexdigest())
PY
)"
fetch_verified "$DEST/fingerprints.sqlite3" "$snap_sha" \
  remote "$DOCKER exec '$MA_CONTAINER' cat '$SNAP'" || failed+=("database snapshot")
remote "$DOCKER exec '$MA_CONTAINER' rm -f '$SNAP'" || warn "could not remove $SNAP on the host"

if [[ ${#failed[@]} -gt 0 ]]; then
  warn "Not copied after $ATTEMPTS tries: ${failed[*]}"
  warn "Nothing was deleted on the HA host; run the script again for a complete copy"
  DELETE=0
fi

pcm_sum() { ffmpeg -nostdin -loglevel error -i "$1" -f s16le - | shasum | cut -d' ' -f1; }
if [[ $KEEP_WAV == 0 ]]; then
  log "Compressing to FLAC (lossless, verified)"
  for wav in "$DEST"/*.wav; do
    [[ -e "$wav" ]] || continue
    flac="${wav%.wav}.flac"
    ffmpeg -nostdin -loglevel error -y -i "$wav" -compression_level 8 "$flac"
    if [[ "$(pcm_sum "$wav")" == "$(pcm_sum "$flac")" ]]; then
      rm -f "$wav"
    else
      rm -f "$flac"
      warn "FLAC of $(basename "$wav") differs from the WAV; kept the WAV"
    fi
  done
fi

# A database copy is often byte-identical to one fetched before (the host shares one copy between
# sessions, and the snapshot after a session is the next recording's start copy). Store such a
# copy as an APFS clone of the earlier file: same file, its content on disk only once. The index
# $BASE/.db-sha256 ("sha256 size path" per line) is extended as files are hashed; files of the same
# size that it lacks are hashed once when needed. Without clone support (not APFS) cp -c fails and
# the plain copy is kept.
INDEX="$BASE/.db-sha256"
touch "$INDEX"
index_add() {
  grep -qF " ${2#"$BASE"/}" "$INDEX" ||
    printf '%s %s %s\n' "$1" "$(stat -f %z "$2")" "${2#"$BASE"/}" >>"$INDEX"
}
dedupe_db() {
  # No `cmd && action` as the last command of a loop body: under set -e + pipefail a false test
  # there ended the whole script (2026-12-07).
  local file="$1" sha size rel other="" candidate candidate_sha
  sha="$(local_sha "$file")"
  size="$(stat -f %z "$file")"
  while read -r rel; do
    if [[ -f "$BASE/$rel" && "$BASE/$rel" != "$file" ]]; then
      other="$BASE/$rel"
      break
    fi
  done < <(awk -v s="$sha" -v z="$size" '$1 == s && $2 == z { print $3 }' "$INDEX")
  if [[ -z "$other" ]]; then  # same-size files the index does not know yet
    while IFS= read -r candidate; do
      if [[ "$candidate" == "$file" ]] || grep -qF " ${candidate#"$BASE"/}" "$INDEX"; then
        continue
      fi
      candidate_sha="$(local_sha "$candidate")"
      index_add "$candidate_sha" "$candidate"
      if [[ "$candidate_sha" == "$sha" ]]; then
        other="$candidate"
        break
      fi
    done < <(find "$BASE" -name '*.sqlite3' -type f -size "${size}c" 2>/dev/null)
  fi
  if [[ -n "$other" ]] && cmp -s "$other" "$file" && cp -c -p "$other" "$file.clone" 2>/dev/null; then
    mv -f "$file.clone" "$file"
    echo "  $(basename "$file") = ${other#"$BASE"/} (stored once)"
  fi
  rm -f "$file.clone"
  index_add "$sha" "$file"
}
mv "$DEST" "$FINAL"
DEST="$FINAL"
rmdir "$BASE/.staging" 2>/dev/null || true

log "Storing database copies that match earlier ones only once (APFS clones)"
for db in "$DEST"/*.sqlite3; do
  if [[ -e "$db" ]]; then dedupe_db "$db"; fi
done

segments="$(find "$DEST" \( -name '*.wav' -o -name '*.flac' \) | wc -l | tr -d ' ')"
sessions="$(find "$DEST" -name '*_01.*' \( -name '*.wav' -o -name '*.flac' \) | wc -l | tr -d ' ')"
logs="$(find "$DEST" -name '*.log' | wc -l | tr -d ' ')"
log "$sessions sessions, $segments segments, $logs session logs + database snapshot in $DEST ($(du -sh "$DEST" | cut -f1))"

if [[ $DELETE == 1 ]]; then
  log "Deleting the copied (verified) files on the HA host"
  remote "$DOCKER exec '$MA_CONTAINER' sh -c 'cd $REC_DIR && rm -f $name_args'"
fi
log "Replay offline: uv run python scripts/replay_recording.py $DEST --report --oracle"

# Shared helpers for the deployment scripts. Sourced, not executed.
# Configuration comes from the environment or the untracked file .deploy.env
# (copy .deploy.env.example). Nothing secret is stored or printed here.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# A container named on the command line wins over .deploy.env (e.g. a second, beta add-on):
#   MA_CONTAINER=<name> scripts/deploy-to-ma.sh
_PRESET_MA_CONTAINER="${_PRESET_MA_CONTAINER:-${MA_CONTAINER:-}}"
if [[ -f "$REPO_ROOT/.deploy.env" ]]; then
  # shellcheck disable=SC1091
  source "$REPO_ROOT/.deploy.env"
fi

HA_HOST="${HA_HOST:-homeassistant.local}"
HA_USER="${HA_USER:-homeassistant}"
HA_SSH_PORT="${HA_SSH_PORT:-22}"
REMOTE_SRC="${REMOTE_SRC:-/share/music-assistant-vinyl-recognizer}"
# Container name of the Music Assistant Nightly add-on. Empty = auto-detect.
MA_CONTAINER="${_PRESET_MA_CONTAINER:-${MA_CONTAINER:-}}"
# How docker is invoked on the host (e.g. "sudo -n docker" if needed).
DOCKER="${DOCKER:-docker}"
# Prefix for writing to /share on the host (e.g. "sudo -n" when /share is root-owned).
REMOTE_SUDO="${REMOTE_SUDO:-}"
# MA data dir inside the container (mass.storage_path); the add-on uses /data.
MA_DATA_DIR="${MA_DATA_DIR:-/data}"
PACKAGE="vinyl_recognizer"

SSH_OPTS=(-p "$HA_SSH_PORT" -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=4
  -o ControlMaster=auto -o "ControlPath=$HOME/.ssh/cm-%r@%h:%p" -o ControlPersist=120)

log() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mWARN:\033[0m %s\n' "$*" >&2; }
die() { printf '\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }

remote() { ssh "${SSH_OPTS[@]}" "$HA_USER@$HA_HOST" "$@"; }

# Restart the MA container without hanging: on 2026-12-18 the ssh running `docker restart` never
# returned (16+ min) although the container had restarted. Give up waiting after 3 minutes and
# report the container's state instead.
restart_container() {
  if remote "timeout 180 $DOCKER restart '$MA_CONTAINER'" >/dev/null; then
    return 0
  fi
  warn "the restart call did not finish within 3 minutes; the container now reports:"
  remote "$DOCKER inspect -f 'running={{.State.Running}} started={{.State.StartedAt}}' '$MA_CONTAINER'" \
    || warn "could not read the container state"
}

# Values end up inside remote shell commands (single-quoted). Only allow characters that can
# never break that quoting or add commands, and no path traversal.
check_safe() {  # name value [extra allowed chars]
  local name="$1" value="$2" extra="${3:-}"
  [[ "$value" =~ ^[A-Za-z0-9_./:@${extra}-]*$ ]] || die "$name contains unsafe characters: '$value'"
  [[ "$value" != *..* ]] || die "$name must not contain '..': '$value'"
}
check_safe HA_HOST "$HA_HOST"
check_safe HA_USER "$HA_USER"
[[ "$HA_SSH_PORT" =~ ^[0-9]+$ ]] || die "HA_SSH_PORT must be a number"
check_safe REMOTE_SRC "$REMOTE_SRC"
check_safe MA_CONTAINER "$MA_CONTAINER"
check_safe MA_DATA_DIR "$MA_DATA_DIR"
check_safe DOCKER "$DOCKER" " "        # e.g. "sudo -n docker"
check_safe REMOTE_SUDO "$REMOTE_SUDO" " "
[[ "$MA_DATA_DIR" == /* ]] || die "MA_DATA_DIR must be an absolute path"

# Resolve the MA container (configured name or the single running music_assistant one).
resolve_container() {
  if [[ -n "$MA_CONTAINER" ]]; then
    remote "$DOCKER inspect -f '{{.State.Running}}' '$MA_CONTAINER'" >/dev/null \
      || die "container '$MA_CONTAINER' not found on $HA_HOST"
    return
  fi
  local found
  found="$(remote "$DOCKER ps --format '{{.Names}}' | grep -i 'music_assistant' || true")"
  [[ -n "$found" ]] || die "no running music_assistant container found; set MA_CONTAINER"
  if [[ "$(printf '%s\n' "$found" | wc -l | tr -d ' ')" != "1" ]]; then
    die "several music_assistant containers found; set MA_CONTAINER to one of: $(echo $found)"
  fi
  MA_CONTAINER="$found"
  check_safe MA_CONTAINER "$MA_CONTAINER"
}

# Python and provider directory inside the container.
resolve_runtime() {
  CONTAINER_PY="$(remote "$DOCKER exec '$MA_CONTAINER' sh -c 'command -v python3 || command -v python'")"
  [[ -n "$CONTAINER_PY" ]] || die "no python found in $MA_CONTAINER"
  check_safe CONTAINER_PY "$CONTAINER_PY"
  PROVIDERS_DIR="$(remote "$DOCKER exec '$MA_CONTAINER' '$CONTAINER_PY' -c \
    'import os, music_assistant.providers as p; print(os.path.dirname(p.__file__))'")"
  [[ "$PROVIDERS_DIR" == */music_assistant/providers ]] \
    || die "unexpected MA providers dir: '$PROVIDERS_DIR'"
  check_safe PROVIDERS_DIR "$PROVIDERS_DIR"
  PROVIDER_DEST="$PROVIDERS_DIR/$PACKAGE"
}

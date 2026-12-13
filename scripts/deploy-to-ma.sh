#!/usr/bin/env bash
# Deploy the local working tree to the Music Assistant Nightly add-on on Home Assistant.
#
#   scripts/deploy-to-ma.sh [--skip-checks] [--skip-perf] [--restart] [--logs]
#   scripts/deploy-to-ma.sh --remove [--logs]   # back to the Marketplace version
#
# 1. run local tests + ruff (unless --skip-checks)
# 2. copy the source to $REMOTE_SRC on the HA host
# 3. replace ONLY the vinyl_recognizer provider directory inside the MA container
# 4. py_compile + import the provider with the container's own Python (real MA runtime)
# 5. perf check on the host (scripts/perf_check.py, unless --skip-perf): time fingerprinting, the
#    AudD sample, read-only lookups in the real database and the worst GIL wait against budgets;
#    a budget overrun is a warning, not a failure (~30 s at nice 15; deploy when nothing plays)
# 6. optionally restart the MA container and follow the provider logs
#
# Never touches the fingerprint database, MA core, other providers, or GitHub.
# NOTE: the provider lives in the container's site-packages, so an add-on update or
# container re-creation (also an HA restart) removes it. A plain container restart keeps it.
#
# Marketplace (2026-12-13): with Vinyl Recognizer installed from the Marketplace too, the copy
# deployed here wins: MA registers the server's own providers first and then does not load a
# community provider of the same name ("Not loading community provider vinyl_recognizer"; checked
# in the server's community_catalog/controller.py _gate_installed). The Marketplace copy in
# /data/community_providers stays installed and untouched, with the same settings and database,
# and loads again once the deployed copy is gone: --remove (or an add-on update / HA restart).

source "$(dirname "$0")/_common.sh"

SKIP_CHECKS=0 SKIP_PERF=0 RESTART=0 LOGS=0 REMOVE=0
for arg in "$@"; do
  case "$arg" in
    --remove) REMOVE=1 ;;
    --skip-checks) SKIP_CHECKS=1 ;;
    --skip-perf) SKIP_PERF=1 ;;
    --restart) RESTART=1 ;;
    --logs) LOGS=1 ;;
    -h | --help) sed -n '2,25p' "$0"; exit 0 ;;
    *) die "unknown option: $arg" ;;
  esac
done

cd "$REPO_ROOT"

if [[ $REMOVE == 1 ]]; then
  resolve_container
  resolve_runtime
  [[ "$PROVIDER_DEST" == */music_assistant/providers/$PACKAGE ]] || die "refusing dest $PROVIDER_DEST"
  log "Removing the deployed copy from $MA_CONTAINER, then restarting (the Marketplace copy loads)"
  remote "$DOCKER exec '$MA_CONTAINER' rm -rf '$PROVIDER_DEST' && $DOCKER restart '$MA_CONTAINER'" >/dev/null
  [[ $LOGS == 1 ]] && exec "$(dirname "$0")/logs.sh" --follow
  log "Done."
  exit 0
fi

if [[ $SKIP_CHECKS == 0 ]]; then
  log "Local checks (pytest, ruff, mypy, codespell; same as CI minus the server tests)"
  uv run --quiet pytest -q
  uv run --quiet ruff check .
  uv run --quiet ruff format --check .
  scripts/typecheck-with-ma-sources.sh | tail -1   # mypy as CI runs it (MA sources, no install)
  uv run --quiet codespell $(git ls-files)   # tracked files, as CI (local notes are not checked)
fi

VERSION="$(grep -m1 '^VERSION' "$PACKAGE/provider.py" | cut -d'"' -f2)"
COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo none)"
DIRTY="$(git status --porcelain 2>/dev/null | grep -q . && echo '+dirty' || true)"
log "Deploying v$VERSION ($COMMIT$DIRTY) to $HA_USER@$HA_HOST"

resolve_container
resolve_runtime
log "Container: $MA_CONTAINER  provider dir: $PROVIDER_DEST"

log "Syncing source to $HA_HOST:$REMOTE_SRC"
[[ "$REMOTE_SRC" == /share/* ]] || die "REMOTE_SRC must live under /share"
# Replace the package dir there (scoped delete), keep everything else in REMOTE_SRC.
COPYFILE_DISABLE=1 tar -czf - \
  --exclude '__pycache__' --exclude '*.pyc' --exclude '*.sqlite3*' \
  "$PACKAGE" scripts tests pyproject.toml README.md CLAUDE.md ROADMAP.md AGENTS.md LICENSE CHANGELOG.md \
  | remote "$REMOTE_SUDO mkdir -p '$REMOTE_SRC' && $REMOTE_SUDO rm -rf '$REMOTE_SRC/$PACKAGE' \
      && $REMOTE_SUDO tar -xzf - -o -C '$REMOTE_SRC' \
      && echo '$VERSION $COMMIT$DIRTY' | $REMOTE_SUDO tee '$REMOTE_SRC/DEPLOYED_VERSION' >/dev/null"

log "Installing provider into the container"
[[ "$PROVIDER_DEST" == */music_assistant/providers/$PACKAGE ]] || die "refusing dest $PROVIDER_DEST"
remote "$DOCKER exec '$MA_CONTAINER' rm -rf '$PROVIDER_DEST' \
  && $DOCKER cp '$REMOTE_SRC/$PACKAGE' '$MA_CONTAINER:$PROVIDER_DEST'"

log "Compile + import check in the MA runtime"
remote "$DOCKER exec -i '$MA_CONTAINER' '$CONTAINER_PY' -" <<PY
import importlib, pathlib, py_compile, sys
dest = pathlib.Path("$PROVIDER_DEST")
for path in sorted(dest.glob("*.py")):
    py_compile.compile(str(path), doraise=True)
mod = importlib.import_module("music_assistant.providers.$PACKAGE.provider")
print(f"provider v{mod.VERSION} compiles and imports OK on Python {sys.version.split()[0]}")
try:
    import scipy  # noqa: F401
except ImportError:
    print("WARNING: scipy not installed yet (MA installs manifest requirements on load)")
PY

if [[ $SKIP_PERF == 0 ]]; then
  log "Perf check on $HA_HOST (installed provider, read-only database lookups)"
  remote "$DOCKER exec -i '$MA_CONTAINER' '$CONTAINER_PY' - \
    --db '$MA_DATA_DIR/$PACKAGE/fingerprints.sqlite3'" < scripts/perf_check.py \
    || warn "perf check failed to run (the deploy itself is done)"
  # After an add-on update scipy arrives only when MA loads the provider; then rerun:
  #   scripts/deploy-to-ma.sh --skip-checks   (or pipe scripts/perf_check.py into the container)
fi

if [[ $RESTART == 1 ]]; then
  log "Restarting $MA_CONTAINER"
  remote "$DOCKER restart '$MA_CONTAINER'" >/dev/null
  # sh -c: a bare `test` in the container is Python's unittest runner (2026-12-13)
  if remote "$DOCKER exec '$MA_CONTAINER' sh -c 'test -d /data/community_providers/$PACKAGE'"; then
    log "The Marketplace copy stays installed but does not load while this copy is deployed;"
    log "scripts/deploy-to-ma.sh --remove goes back to it."
  fi
else
  log "Not restarted. Run with --restart (or restart the add-on) to load the new code."
fi

if [[ $LOGS == 1 ]]; then
  exec "$(dirname "$0")/logs.sh" --follow
fi
log "Done."

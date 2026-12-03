#!/usr/bin/env bash
# sync_memory.sh — explicitly move Claude Code auto-memory between this repo and the machine-local
# live memory dir. Claude Code has NO built-in cross-machine sync; memory lives outside the repo at
# ~/.claude/projects/<munged-repo-path>/memory/ and does NOT travel with iCloud/git.
#
# This is a DELIBERATE push/pull (not a live symlink) — symlinking a live-written dir into iCloud
# risks conflicted copies / corruption if two machines ever run sessions at once.
#
#   ./sync_memory.sh push     live ~/.claude memory  ->  repo (context/memory/)   [before you switch machines]
#   ./sync_memory.sh pull     repo (context/memory/) ->  live ~/.claude memory    [on the new machine]
#   ./sync_memory.sh status   show both sides + whether they differ
#
# Both directions back up the destination first (to <dest>.bak-<timestamp>).
# The live dir name is derived from the git repo root path, so this works on any machine/username.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && git rev-parse --show-toplevel 2>/dev/null || true)"
if [ -z "$REPO_ROOT" ]; then
  echo "ERROR: not inside a git repo — cannot derive the memory dir." >&2; exit 1
fi
# Claude Code munges the absolute repo path into the project dir name: / _ ~ and spaces -> '-'
MUNGED="$(printf '%s' "$REPO_ROOT" | sed 's/[\/_~ ]/-/g')"
LIVE_DIR="$HOME/.claude/projects/${MUNGED}/memory"
REPO_DIR="$REPO_ROOT/RNN_modeling/context/memory"
STAMP="$(date +%Y%m%d-%H%M%S)"

backup() { [ -d "$1" ] && [ -n "$(ls -A "$1" 2>/dev/null)" ] && cp -R "$1" "$1.bak-$STAMP" && echo "  backed up -> $1.bak-$STAMP" || true; }

case "${1:-status}" in
  push)
    [ -d "$LIVE_DIR" ] || { echo "ERROR: no live memory at $LIVE_DIR" >&2; exit 1; }
    echo "push: $LIVE_DIR -> $REPO_DIR"; backup "$REPO_DIR"
    mkdir -p "$REPO_DIR" && cp "$LIVE_DIR"/*.md "$REPO_DIR"/ && echo "  done ($(ls -1 "$REPO_DIR"/*.md | wc -l | tr -d ' ') files). Commit/let iCloud sync it."
    ;;
  pull)
    [ -d "$REPO_DIR" ] || { echo "ERROR: no repo memory at $REPO_DIR" >&2; exit 1; }
    echo "pull: $REPO_DIR -> $LIVE_DIR"; backup "$LIVE_DIR"
    mkdir -p "$LIVE_DIR" && cp "$REPO_DIR"/*.md "$LIVE_DIR"/ && echo "  done ($(ls -1 "$LIVE_DIR"/*.md | wc -l | tr -d ' ') files). New sessions will load it."
    ;;
  status)
    echo "repo memory : $REPO_DIR"; [ -d "$REPO_DIR" ] && ls -1 "$REPO_DIR"/*.md 2>/dev/null | sed 's|.*/|    |' || echo "    (none)"
    echo "live memory : $LIVE_DIR"; [ -d "$LIVE_DIR" ] && ls -1 "$LIVE_DIR"/*.md 2>/dev/null | sed 's|.*/|    |' || echo "    (none — this machine has no memory for this repo yet; run: $0 pull)"
    if [ -d "$REPO_DIR" ] && [ -d "$LIVE_DIR" ]; then
      if diff -rq "$REPO_DIR" "$LIVE_DIR" >/dev/null 2>&1; then echo "STATUS: in sync"; else
        echo "STATUS: DIFFER —"; diff -rq "$REPO_DIR" "$LIVE_DIR" 2>/dev/null | sed 's/^/    /'; fi
    fi
    ;;
  *) echo "usage: $0 {push|pull|status}" >&2; exit 2 ;;
esac

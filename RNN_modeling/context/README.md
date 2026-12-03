# context/ — portable project memory (read this first on a new machine)

These are **verbatim copies of the Claude Code memory files** for this project. The live memory lives
outside the repo (`~/.claude/projects/<project>/memory/`) and is **machine-specific — it does NOT sync**.
These copies exist so a fresh Claude Code session on any machine has the full hard-won history without it.

**If you are a new session: read `memory/MEMORY.md` first (the index), then the phase files below, then
`../prompts/CLAUDE_CODE_PHASE5_TWOAXIS_HANDOFF.md` (the current task).**

## What's here

| file | what it holds |
|---|---|
| `memory/MEMORY.md` | the index — one line per memory, read this first |
| `memory/rnn-modeling-subproject.md` | the subproject overview: the two regimes, the GLM-readout facts, early hard-won findings |
| `memory/rnn-coupling-result.md` | the §2.2 enriched model + why the coupling slope is noise-dominated (multi-seed lesson); the N-scaling gate |
| `memory/rnn-phase4-ppc-model.md` | the EXHAUSTIVE Phase-4 record: every emergent route FAILED (wrong sign), the paper reading, the 3-factor inversion diagnosis |
| `memory/rnn-phase5-twopop.md` | **most current** — the two-population build, the shared-CI-state result, the N=256 failure (CD-block scaling), and the two-axis redesign now in progress |
| `memory/results-doc-preference.md` | Akhil wants a readable question→method→result doc + figures every analysis round |

## Syncing memory across machines — use `sync_memory.sh`

Claude Code has **no built-in cross-machine sync**; the live memory dir is machine-local and does not travel
with git/iCloud. Use the helper (it derives the live dir from the git repo root, so it works on any
machine/username, and backs up the destination before overwriting):

```bash
./RNN_modeling/context/sync_memory.sh status   # show both sides + whether they differ
./RNN_modeling/context/sync_memory.sh push     # live ~/.claude memory -> repo   (BEFORE switching machines)
./RNN_modeling/context/sync_memory.sh pull     # repo -> live ~/.claude memory   (ON the new machine)
```

**Workflow:** `push` at the end of a session on machine A → let iCloud/git carry the repo → `pull` on machine B
before starting. That keeps memory current on both without a live symlink.

**Why not symlink `~/.claude` into iCloud?** Memory is *live-written* during sessions. Symlinking it into a
cloud-synced folder risks conflicted copies/corruption if both machines ever run at once — and per the docs it
is an undocumented, unsupported, untested scenario. The explicit push/pull above avoids that.

If you skip syncing entirely, nothing breaks: the handoff doc tells a new session to read
`RNN_modeling/context/memory/*.md` directly.

## What does NOT travel with the repo

- `RNN_modeling/results/` is **~18 GB** (checkpoints + GLM fit pkls) and is git-ignored. It lives in iCloud so
  it *may* sync, but don't rely on it — iCloud "optimize storage" can evict it and 18 GB is slow to sync.
  **You don't need it:** every driver is checkpoint-cached by a config hash and simply **retrains/refits on a
  cache miss**. Training is cheap (N=256 ≈ 4 min); the GLM fits recompute. Deleting/ignoring `results/` on the
  new machine is safe.
- Session transcripts and tool outputs do not transfer. Everything needed is in `prompts/`, `context/`,
  `report/`, and the code.
- The paper PDF lives outside this repo (see the handoff doc for the path); it's in iCloud so it should sync.
  The key paper facts and targets are already written into the handoff doc and the memory files, so you do not
  need the PDF to proceed.

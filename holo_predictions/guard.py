"""Read-only repository audit. Run before project imports and at every gate.

    python -B -m holo_predictions.guard snapshot
    python -B -m holo_predictions.guard check
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import errno
import hashlib
import os
from pathlib import Path
import subprocess
import time

from .lib.io import ROOT, REPO, write_json

HASH_EXTENSIONS = set(".py .ipynb .md .json .csv .parquet .pkl .svg .pdf .txt .yaml .npz .pt".split())
MAX_HASH_SIZE = 50_000_000


def retry_read(operation):
    """iCloud can temporarily refuse reads; never touch the original to fix it."""
    for attempt in range(7):
        try:
            return operation()
        except OSError as exc:
            if exc.errno not in (errno.EDEADLK, errno.EAGAIN) or attempt == 6:
                raise
            time.sleep(min(2 ** attempt, 10))


def sha256(path):
    def digest():
        h = hashlib.sha256()
        with open(path, "rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        return h.hexdigest()
    return retry_read(digest)


def git_status():
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    return subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO, env=env).decode("utf-8")


def normalized_status(status):
    return [line for line in status.splitlines() if line != "?? holo_predictions/"]


def inventory():
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    import stat

    files = {}
    metadata = {}
    hash_paths = []
    directories = [REPO]
    started = time.monotonic()
    last_progress = started

    def signature(info):
        return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns

    def verify(path, before):
        after = retry_read(path.lstat)
        if signature(before) != signature(after):
            raise RuntimeError(f"File changed while auditing: {path.relative_to(REPO)}")

    def names_in(directory):
        # Retry the complete directory read if iCloud refuses enumeration.
        with os.scandir(directory) as entries:
            return sorted(entry.name for entry in entries)

    while directories:
        parent = directories.pop()
        for name in retry_read(lambda: names_in(parent)):
            path = parent / name
            if path == ROOT or path == REPO / ".git" / "objects":
                continue
            before = retry_read(path.lstat)
            if stat.S_ISDIR(before.st_mode):
                directories.append(path)
                continue
            record = dict(size=before.st_size, mtime_ns=before.st_mtime_ns)
            if stat.S_ISLNK(before.st_mode):
                record["symlink"] = retry_read(lambda: os.readlink(path))
            elif stat.S_ISREG(before.st_mode) and before.st_size < MAX_HASH_SIZE and path.suffix.lower() in HASH_EXTENSIONS:
                hash_paths.append(path)
            verify(path, before)
            metadata[path] = before
            files[str(path.relative_to(REPO))] = record
        now = time.monotonic()
        if now - last_progress >= 10:
            print(f"AUDIT metadata: {len(files)} protected files enumerated; {now - started:.0f}s elapsed.", flush=True)
            last_progress = now

    total_bytes = sum(metadata[path].st_size for path in hash_paths)
    print(f"AUDIT: {len(files)} protected files; hashing {len(hash_paths)} files, "
          f"{total_bytes} bytes ({total_bytes / 1024 ** 3:.2f} GiB), with 8 read-only workers.", flush=True)

    def hash_checked(path):
        verify(path, metadata[path])
        digest = sha256(path)
        verify(path, metadata[path])
        return digest

    # Bound both active workers and queued reads. A slow hydration therefore
    # cannot accumulate an unbounded set of pending operations or descriptors.
    remaining = iter(hash_paths)
    completed = 0
    completed_bytes = 0
    last_progress = time.monotonic()
    with ThreadPoolExecutor(max_workers=8, thread_name_prefix="guard-read") as pool:
        pending = {}

        def submit_next():
            path = next(remaining, None)
            if path is not None:
                pending[pool.submit(hash_checked, path)] = path

        for _ in range(min(8, len(hash_paths))):
            submit_next()
        try:
            while pending:
                timeout = max(0.0, 10.0 - (time.monotonic() - last_progress))
                ready, _ = wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
                for future in ready:
                    path = pending.pop(future)
                    files[str(path.relative_to(REPO))]["sha256"] = future.result()
                    completed += 1
                    completed_bytes += metadata[path].st_size
                    submit_next()
                now = time.monotonic()
                if now - last_progress >= 10 or not pending:
                    print(f"AUDIT hashes: {completed}/{len(hash_paths)} files; "
                          f"{completed_bytes / 1024 ** 3:.2f}/{total_bytes / 1024 ** 3:.2f} GiB; "
                          f"{now - started:.0f}s elapsed.", flush=True)
                    last_progress = now
        except BaseException:
            for future in pending:
                future.cancel()
            raise

    # Hashing may hydrate many files. Recheck even metadata-only files against
    # their initial state before certifying the inventory.
    for path, before in metadata.items():
        verify(path, before)
        record = files[str(path.relative_to(REPO))]
        if "symlink" in record and retry_read(lambda: os.readlink(path)) != record["symlink"]:
            raise RuntimeError(f"Symlink changed while auditing: {path.relative_to(REPO)}")
    return files


def timestamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")


def snapshot():
    status_before = git_status()
    files = inventory()
    status_after = git_status()
    if normalized_status(status_before) != normalized_status(status_after):
        raise RuntimeError("Git status changed while taking the snapshot")
    manifest = dict(repo=str(REPO), created_utc=timestamp(), files=files, git_status_porcelain=status_after)
    dest = write_json(f"_guard/manifest_{manifest['created_utc']}.json", manifest)
    print(f"SNAPSHOT: {len(files)} protected files; {dest.relative_to(REPO)}", flush=True)
    return dest


def check():
    import json
    manifests = sorted((ROOT / "_guard").glob("manifest_*.json"))
    if not manifests:
        raise RuntimeError("No baseline manifest. Run snapshot before importing project modules.")
    baseline = json.loads(manifests[0].read_text())
    current = inventory()
    previous = baseline["files"]
    added = sorted(current.keys() - previous.keys())
    removed = sorted(previous.keys() - current.keys())
    changed = {p: {key: {"before": previous[p].get(key), "after": current[p].get(key)}
                   for key in previous[p].keys() | current[p].keys() if previous[p].get(key) != current[p].get(key)}
               for p in sorted(previous.keys() & current.keys()) if previous[p] != current[p]}
    status = git_status()
    status_ok = normalized_status(status) == normalized_status(baseline["git_status_porcelain"])
    passed = not (added or removed or changed) and status_ok
    result = dict(passed=passed, baseline=str(manifests[0].relative_to(REPO)), protected_files=len(current),
                  added=added, removed=removed, changed=changed, git_status_unchanged=status_ok)
    if not status_ok:
        result["git_status_before"] = baseline["git_status_porcelain"]
        result["git_status_after"] = status
    write_json(f"_guard/check_{timestamp()}.json", result)
    if passed:
        print(f"GUARD PASS: {len(current)} protected files; 0 added, 0 removed, 0 changed; git status unchanged (excluding ?? holo_predictions/).", flush=True)
    else:
        print("GUARD FAIL: STOP. Do not repair protected files.", flush=True)
        print(json.dumps(result, indent=2), flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["snapshot", "check"])
    args = parser.parse_args()
    if args.command == "snapshot":
        snapshot()
    elif not check():
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Checksummed, resumable file copy and the drive manifest (MANIFEST.csv)."""
import csv, hashlib, os

FIELDS = ['path', 'bytes', 'sha256', 'source', 'figures', 'mtime']     # mtime: of the source, in ns, when it was copied
_BLOCK = 8 * 1024 * 1024
_SKIP_FILES = {'.DS_Store'}
_SKIP_DIRS = {'.Spotlight-V100', '.fseventsd', '.Trashes', '.TemporaryItems'}
_STRICT = ('mouse', 'monkey', 'rnn', 'reference')          # folders nothing may be added to

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(_BLOCK)
            if not b:
                return h.hexdigest()
            h.update(b)

def copy_one(src, dst):
    """Copy src to dst and return (bytes, sha256 of src). The source is only ever opened for reading. An existing dst with
    the same size and checksum is left alone; otherwise the copy goes to dst.part and is renamed once its checksum matches."""
    size = os.path.getsize(src)
    if os.path.isfile(dst) and os.path.getsize(dst) == size:
        hs = sha256(src)
        if sha256(dst) == hs:
            return size, hs
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    part, h = dst + '.part', hashlib.sha256()
    with open(src, 'rb') as fi, open(part, 'wb') as fo:
        while True:
            b = fi.read(_BLOCK)
            if not b:
                break
            h.update(b); fo.write(b)
        fo.flush(); os.fsync(fo.fileno())
    hs = h.hexdigest()
    if sha256(part) != hs:
        os.remove(part)
        raise OSError(f'checksum mismatch after copying {src}')
    os.replace(part, dst)
    return size, hs

def write_manifest(root, rows):
    tmp = os.path.join(root, 'MANIFEST.csv.part')
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader()
        for r in sorted(rows, key=lambda r: r['path']):
            w.writerow({k: r.get(k, '') for k in FIELDS})
    os.replace(tmp, os.path.join(root, 'MANIFEST.csv'))

def read_manifest(root):
    with open(os.path.join(root, 'MANIFEST.csv'), newline='') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r['bytes'] = int(r['bytes'])
    return rows

def _ignored(name):
    return name in _SKIP_FILES or name.startswith('._') or name.endswith('.part')

def verify(root, quick=False, progress=None):
    """Problems as strings ('missing: p', 'size: p', 'checksum: p', 'unlisted: p'); [] means the drive matches its manifest.
    quick=True skips checksums. Files macOS adds to a drive (.DS_Store, ._*) are ignored."""
    rows, problems = read_manifest(root), []
    listed = {r['path'] for r in rows}
    for i, r in enumerate(rows):
        p = os.path.join(root, r['path'])
        if not os.path.isfile(p):
            problems.append(f"missing: {r['path']}")
        elif os.path.getsize(p) != r['bytes']:
            problems.append(f"size: {r['path']}")
        elif not quick and sha256(p) != r['sha256']:
            problems.append(f"checksum: {r['path']}")
        if progress and (i + 1) % 500 == 0:
            progress(i + 1, len(rows))
    for top in _STRICT:
        for d, dirs, files in os.walk(os.path.join(root, top)):
            dirs[:] = [x for x in dirs if x not in _SKIP_DIRS]
            for f in files:
                rel = os.path.relpath(os.path.join(d, f), root).replace(os.sep, '/')
                if not _ignored(f) and rel not in listed:
                    problems.append(f'unlisted: {rel}')
    return problems

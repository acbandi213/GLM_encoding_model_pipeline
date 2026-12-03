"""Loaded by every Python process that has this folder on PYTHONPATH. When PAPER_TRACE_OUT is set, logs every file the
process opens (and every folder it lists) to <PAPER_TRACE_OUT>.<pid>.jsonl, one JSON object per line.

Write guard: PAPER_TRACE_DENY_WRITES is an os.pathsep-separated list of folders the process must not modify; a write, delete
or rename under one of them raises PermissionError before it happens, unless the path is under a folder listed in
PAPER_TRACE_ALLOW_WRITES. Apart from that guard the hook never raises."""
import os, sys

def _install():
    out = os.environ.get('PAPER_TRACE_OUT')
    if not out:
        return
    import json
    state = {'pid': None, 'fd': None, 'seen': set(), 'busy': False}
    wflags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
    split = lambda v: tuple(os.path.realpath(x) for x in os.environ.get(v, '').split(os.pathsep) if x)
    deny, allow = split('PAPER_TRACE_DENY_WRITES'), split('PAPER_TRACE_ALLOW_WRITES')
    noise = (os.sep + '__pycache__' + os.sep, os.sep + '.ipynb_checkpoints' + os.sep)

    def under(p, roots):
        return any(p == r or p.startswith(r + os.sep) for r in roots)

    def guard(p, what):
        if not deny:
            return
        rp = os.path.realpath(p)
        if under(rp, deny) and not under(rp, allow) and not any(n in rp for n in noise):
            raise PermissionError(f'{what} blocked: {rp} is in a protected folder (PAPER_TRACE_DENY_WRITES)')

    def text(p):
        return os.fsdecode(p) if isinstance(p, bytes) else p if isinstance(p, str) else os.fspath(p) if hasattr(p, '__fspath__') else None

    def emit(path, mode):
        pid = os.getpid()
        if state['pid'] != pid:                       # first call, or a forked child
            state.update(pid=pid, seen=set(), fd=os.open(f'{out}.{pid}.jsonl', os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644))
        key = (path, mode)
        if key in state['seen']:
            return
        state['seen'].add(key)
        os.write(state['fd'], (json.dumps({'path': path, 'mode': mode}) + '\n').encode())

    def hook(event, args):
        if state['busy'] or event not in ('open', 'os.listdir', 'os.scandir', 'os.remove', 'os.rename', 'os.rmdir', 'os.truncate'):
            return
        state['busy'] = True
        blocked = None
        try:
            if event in ('os.remove', 'os.rename', 'os.rmdir', 'os.truncate'):
                try:
                    for a in (args[:2] if event == 'os.rename' else args[:1]):
                        if text(a) is not None:
                            guard(os.path.abspath(text(a)), event)
                except PermissionError as e:
                    blocked = e
                return
            p = args[0]
            if p is None and event != 'open':
                p = '.'
            if isinstance(p, bytes):
                p = os.fsdecode(p)
            elif not isinstance(p, str):
                if isinstance(p, int) or not hasattr(p, '__fspath__'):
                    return
                p = os.fspath(p)
            p = os.path.abspath(p)
            if p.startswith(out + '.'):
                return
            mode = 'r'
            if event == 'open':
                m, flags = args[1], args[2] if len(args) > 2 else 0
                if isinstance(m, str):
                    mode = 'w' if any(c in m for c in 'wax+') else 'r'
                elif isinstance(flags, int) and flags & wflags:
                    mode = 'w'
            if mode == 'w':
                try:
                    guard(p, 'write')
                except PermissionError as e:
                    blocked = e
                    mode = 'blocked'
            emit(p, mode)
        except Exception:
            pass
        finally:
            state['busy'] = False
            if blocked is not None:
                raise blocked

    sys.addaudithook(hook)

try:
    _install()
except Exception:
    pass

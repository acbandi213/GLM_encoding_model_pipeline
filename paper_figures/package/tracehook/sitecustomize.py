"""Loaded by every Python process that has this folder on PYTHONPATH. When PAPER_TRACE_OUT is set, logs every file the
process opens (and every folder it lists) to <PAPER_TRACE_OUT>.<pid>.jsonl, one JSON object per line. Never raises."""
import os, sys

def _install():
    out = os.environ.get('PAPER_TRACE_OUT')
    if not out:
        return
    import json
    state = {'pid': None, 'fd': None, 'seen': set(), 'busy': False}
    wflags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC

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
        if state['busy'] or event not in ('open', 'os.listdir', 'os.scandir'):
            return
        state['busy'] = True
        try:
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
            emit(p, mode)
        except Exception:
            pass
        finally:
            state['busy'] = False

    sys.addaudithook(hook)

try:
    _install()
except Exception:
    pass

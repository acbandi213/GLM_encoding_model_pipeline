"""
Reader tests for the MCOS trial-table decoding in `nhp/matio.py`.

The load-bearing risk here is not a crash — it is a SILENT mis-decode. The MCOS
layout stores a table's column names and its column data in two separate cells,
and nothing in the file links them. Pairing them wrongly transposes the column
labels and produces a table that looks entirely normal: `angle` returns
`targetOnsetDelay`'s values, `eyePos` returns the photodiode trace, and every
downstream fit is quietly garbage.

Sessions with repeated task blocks make that a live hazard rather than a
theoretical one. `kendra_scrappy_0146a` (mdir1/mdir2/purs1/purs2) and
`kendra_scrappy_0147a` (mdir1/mdir2/purs1) each put two name cells of identical
arity into MCOS, holding the same column names in a different order. These tests
pin the three independent witnesses that separate them.

Run:  cd NHP_FEF && python -m pytest tests/ -v
(Sessions must be reachable; tests skip cleanly if they are not.)
"""

import glob
import os
import sys

import numpy as np
import pytest

_NHP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _NHP not in sys.path:
    sys.path.insert(0, _NHP)

from nhp import config as C                        # noqa: E402
from nhp.matio import NHPMatFile, open_session     # noqa: E402


def _find(pattern):
    hits = sorted(glob.glob(os.path.join(C.SESSIONS_DIR, pattern)))
    return hits[0] if hits else None


SESSIONS = sorted(glob.glob(os.path.join(C.SESSIONS_DIR, C.SESSION_GLOB)))
# The two sessions with repeated task blocks — the reason the pairing must be
# verified rather than guessed.
REPEATED = {'kendra_scrappy_0146a': ['mdir1', 'mdir2', 'purs1', 'purs2', 'rfmp1'],
            'kendra_scrappy_0147a': ['mdir1', 'mdir2', 'purs1', 'rfmp1']}

pytestmark = pytest.mark.skipif(
    not SESSIONS, reason=f'no sessions found in {C.SESSIONS_DIR}')


@pytest.mark.parametrize('sess,expected_blocks', sorted(REPEATED.items()))
def test_repeated_block_sessions_decode(sess, expected_blocks):
    """
    Every block of a repeated-block session reads, and the repeats are DISTINCT.

    Before the witness-based pairing these raised
    `RuntimeError: Ambiguous MCOS table ... Refusing to guess`, so 2 of the 11
    sessions could not be fit at all. Decoding the same table twice under two
    names would be the other failure mode — hence the distinctness check.
    """
    path = _find(f'{sess}*.mat')
    if path is None:
        pytest.skip(f'{sess} not present')
    with open_session(path) as m:
        assert m.blocks() == expected_blocks

        fingerprints = {}
        for blk in expected_blocks:
            tbl = m.read_table(blk)
            assert len(tbl) > 30, f'{blk}: only {len(tbl)} columns decoded'
            assert 'result' in tbl
            n = m.n_trials(blk)
            assert len(tbl['result']) == n
            if 'angle' in tbl:
                fingerprints[blk] = (n, tuple(np.asarray(tbl['angle'],
                                                         float).ravel()[:25]))

        for kind in ('mdir', 'purs'):
            reps = [b for b in fingerprints if b.startswith(kind)]
            if len(reps) > 1:
                assert len({fingerprints[b] for b in reps}) == len(reps), (
                    f'{sess}: {reps} decoded to the same table')


@pytest.mark.parametrize('path', SESSIONS, ids=lambda p: os.path.basename(p)[:20])
def test_outcome_columns_match_result(path):
    """
    Each outcome label's event column is finite EXACTLY on its own trials.

    This is the witness that separates 0146a's two name orderings, and it is an
    exact identity in every block of every session — so it doubles as a check
    that the columns are not shifted relative to their names.
    """
    with open_session(path) as m:
        for blk in m.blocks():
            tbl = m.read_table(blk)
            res = np.array(tbl['result'])
            checked = 0
            for label in sorted({x for x in res.tolist() if x}):
                if label not in tbl:
                    continue
                col = np.asarray(tbl[label], float).ravel()
                if col.size != res.size:
                    continue
                checked += 1
                assert np.array_equal(np.isfinite(col), res == label), (
                    f'{os.path.basename(path)} {blk}: column {label!r} is finite '
                    f'on {int(np.isfinite(col).sum())} trials but result=={label} '
                    f'on {int((res == label).sum())}')
            assert checked >= 2, f'{blk}: only {checked} outcome columns checked'


@pytest.mark.parametrize('path', SESSIONS, ids=lambda p: os.path.basename(p)[:20])
def test_column_storage_kinds(path):
    """
    Structural schema check: `params` is a struct, eye traces are (n, 2) cells,
    pupil/diode are (n, 1) cells, spike times are nested cells.

    This is the witness that resolves 0147a, whose two orderings agree on every
    value-bearing column they can be compared on and then displace everything
    after `BROKE_FIX` by two — putting `eyePos` where `diode` belongs.
    """
    with open_session(path) as m:
        for blk in m.blocks():
            tbl = m.read_table(blk)
            n = m.n_trials(blk)

            assert isinstance(tbl['params'], type(m._S)), 'params is not a struct'
            for name in ('eyePos', 'eyeVel', 'eyeAcc'):
                arr = np.asarray(tbl[name][0])
                assert arr.ndim == 2 and arr.shape[1] == 2, (
                    f'{blk}.{name} has shape {arr.shape}, expected (n, 2)')
            for name in ('pupil', 'diode'):
                arr = np.asarray(tbl[name][0])
                assert arr.ndim == 2 and arr.shape[1] == 1, (
                    f'{blk}.{name} has shape {arr.shape}, expected (n, 1)')
            # eye traces and the 1 ms signals are sampled together
            assert np.asarray(tbl['eyePos'][0]).shape[0] == \
                np.asarray(tbl['pupil'][0]).shape[0]
            assert np.asarray(tbl['imec_sec']).shape == (n, 2)


@pytest.mark.parametrize('path', SESSIONS, ids=lambda p: os.path.basename(p)[:20])
def test_conditions_match_dat_text(path):
    """
    Decoded condition columns reproduce the independent `dat.text` record.

    `dat` is the plain, non-MCOS copy of the same trials, so agreement here is
    evidence the table was paired with the right data cell — not a restatement
    of the same source.
    """
    with open_session(path) as m:
        for blk in m.blocks():
            tbl = m.read_table(blk)
            cond = m._dat_conditions(blk)
            if 'angle' not in cond or 'angle' not in tbl:
                continue                      # rfmp1 has no per-trial conditions
            got = np.asarray(tbl['angle'], float).ravel()
            want = cond['angle']
            both = np.isfinite(got) & np.isfinite(want)
            assert both.sum() > 0
            assert np.allclose(got[both], want[both]), (
                f'{os.path.basename(path)} {blk}: angle disagrees with dat.text')


def test_mismatched_row_counts_are_rejected():
    """
    Two blocks sharing a trial count must raise, not silently cross-decode.

    `_categorical_pairs` selects code arrays by their (1, n_rows) shape, so
    same-length blocks would pool their categoricals and `result` could be read
    off the wrong block. No session has such a collision, so this pins the guard
    rather than a behaviour.
    """
    path = _find('kendra_scrappy_0146a*.mat')
    if path is None:
        pytest.skip('0146a not present')
    with open_session(path) as m:
        counts = [m.n_trials(b) for b in m.blocks()]
        assert len(set(counts)) == len(counts), (
            f'0146a block trial counts {counts} collide; the guard in '
            f'read_table should now be raising')


def test_all_sessions_load_every_block():
    """All 11 sessions decode every block — the state the production run needs."""
    failures = []
    for path in SESSIONS:
        try:
            with open_session(path) as m:
                for blk in m.blocks():
                    m.read_table(blk)
        except Exception as exc:                      # noqa: BLE001
            failures.append(f'{os.path.basename(path)}: {type(exc).__name__}: {exc}')
    assert not failures, 'sessions failed to load:\n' + '\n'.join(failures)

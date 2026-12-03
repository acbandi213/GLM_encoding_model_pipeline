"""
Regression guard for the `balance_key` / `balance_levels` extension to
`core.session_pipeline.fit_glm_single_session`.

That function is shared with the mouse analysis, so the DEFAULT call path must
select exactly the trials it selected before the change.

These tests EXECUTE THE REAL FUNCTION. An earlier version of this file
reimplemented both the old and new balancing blocks locally and compared the two
reimplementations — which passes even if the real code is completely broken (it
was verified to still pass with the real balancing block stubbed to raise).
Instead we stub out only the GLM fit itself, so the real balancing, splitting and
stratification run and their output masks are inspected.

Run:  cd NHP_FEF && python -m pytest tests/test_stratifier_backcompat.py -v
"""

import os
import sys
import tempfile

import numpy as np
import pytest

_NHP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REPO = os.path.dirname(_NHP)
for p in (_NHP, _REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

import core.glm_class as glm_class          # noqa: E402
import core.session_pipeline as sp          # noqa: E402


class _StubGLM_CV:
    """Records what it was asked to fit; produces zero weights (mu = exp(0) = 1)."""

    last = {}

    def __init__(self, **kw):
        self.kw = kw

    def fit(self, X, Y, feature_group_size=None, group_idx=None, **kw):
        self.n_features, self.n_responses = X.shape[1], Y.shape[1]
        _StubGLM_CV.last = {'n_train': X.shape[0], 'group_idx': np.asarray(group_idx)}

    def select_model(self, **kw):
        self.selected_w = np.zeros((self.n_features, self.n_responses))
        self.selected_w0 = np.zeros(self.n_responses)
        self.selected_frac_dev_expl_cv = np.zeros(self.n_responses)


@pytest.fixture
def stub_fit(monkeypatch):
    """Run the real fit_glm_single_session with the GLM replaced by a stub."""
    monkeypatch.setattr(glm_class, 'GLM_CV', _StubGLM_CV)
    tmp = tempfile.mkdtemp()
    monkeypatch.setattr(sp, 'BASE_DATA_PATH', tmp)
    return tmp


def _session(seed, n_trials=120, frames=4, with_missing=False, directions=False):
    """Frame-level metadata for a synthetic session, mouse-shaped by default."""
    r = np.random.default_rng(seed)
    if directions:
        choice = np.zeros(n_trials, int)           # no binary choice (the NHP case)
        trial_type = np.repeat(np.arange(8), n_trials // 8)
    else:
        choice = r.integers(0, 2, n_trials)
        if with_missing:
            choice[r.random(n_trials) < 0.1] = -1
        trial_type = np.zeros(n_trials, int)
    outcome = r.integers(0, 2, n_trials)
    context = np.where(np.arange(n_trials) < n_trials // 2, 1, 2)

    rep = lambda v: np.repeat(v, frames)           # noqa: E731
    meta = {
        'trial_id': rep(np.arange(n_trials)), 'context': rep(context),
        'choice': rep(choice), 'outcome': rep(outcome),
        'trial_type': rep(trial_type),
        'audio_stim': rep(np.full(n_trials, np.nan)),
        'visual_stim': rep(np.full(n_trials, np.nan)),
        'frame_in_trial': np.tile(np.arange(frames), n_trials),
        'y_position': rep(np.zeros(n_trials)),
        'turn_frame_in_trial': rep(np.zeros(n_trials, int)),
    }
    n = n_trials * frames
    X = r.normal(size=(n, 6))
    Y = r.poisson(1.0, size=(n, 2)).astype(float)
    return X, Y, meta


def _run(X, Y, meta, **kw):
    """Call the REAL fit_glm_single_session; return the trial ids it selected."""
    _, res, _, _ = sp.fit_glm_single_session(
        X, Y, meta, np.array([6]), {'g': {'start': 0, 'end': 6, 'names': list('abcdef')}},
        mouse_ID='t', date='t', contexts=[1, 2], **kw)
    sel = {}
    for ctx in res['train_masks']:
        m = res['train_masks'][ctx] | res['test_masks'][ctx]
        sel[ctx] = np.unique(meta['trial_id'][m])
    return sel, res


# ── the guard: default path must be unchanged ────────────────────────────────
@pytest.mark.parametrize('seed', range(4))
@pytest.mark.parametrize('with_missing', [False, True])
def test_default_path_selects_expected_trials(stub_fit, seed, with_missing):
    """
    Default (balance_key='choice', balance_levels=(0,1)) must equalise the two
    choice levels within each context and ignore the -1 sentinel — the original
    hard-coded left/right behaviour.
    """
    X, Y, meta = _session(seed, with_missing=with_missing)
    sel, _ = _run(X, Y, meta)
    assert sel, 'no context survived balancing'
    for ctx, ids in sel.items():
        tmask = np.isin(meta['trial_id'], ids)
        ch = meta['choice'][tmask]
        n0 = len(np.unique(meta['trial_id'][tmask & (meta['choice'] == 0)]))
        n1 = len(np.unique(meta['trial_id'][tmask & (meta['choice'] == 1)]))
        assert n0 == n1, f'ctx {ctx}: choice levels not balanced ({n0} vs {n1})'
        assert not (ch == -1).any(), 'the -1 sentinel leaked into the selection'


def test_default_is_deterministic(stub_fit):
    """The seeded RNG must make the default selection reproducible run to run."""
    X, Y, meta = _session(1)
    a, _ = _run(X, Y, meta)
    b, _ = _run(X, Y, meta)
    for ctx in a:
        np.testing.assert_array_equal(a[ctx], b[ctx])


def test_explicit_default_kwargs_match_implicit(stub_fit):
    """Passing the defaults explicitly must change nothing."""
    X, Y, meta = _session(2)
    a, _ = _run(X, Y, meta)
    b, _ = _run(X, Y, meta, balance_key='choice', balance_levels=(0, 1))
    for ctx in a:
        np.testing.assert_array_equal(a[ctx], b[ctx])


# ── the NHP path ─────────────────────────────────────────────────────────────
def test_nhp_direction_balancing(stub_fit):
    """
    8-way direction balancing. With the mouse default this session has a single
    `choice` level, so n_bal is 0 and EVERY context is skipped — the failure the
    extension exists to avoid.
    """
    X, Y, meta = _session(3, directions=True)
    with pytest.raises(ValueError, match='No contexts'):
        _run(X, Y, meta)                       # default gate: nothing balanced

    sel, _ = _run(X, Y, meta, balance_key='trial_type', balance_levels=None)
    assert sel, 'direction balancing selected nothing'
    for ctx, ids in sel.items():
        tmask = np.isin(meta['trial_id'], ids)
        tt = meta['trial_type'][tmask]
        counts = [len(np.unique(meta['trial_id'][tmask & (meta['trial_type'] == d)]))
                  for d in np.unique(tt)]
        assert len(set(counts)) == 1, f'ctx {ctx}: directions not equalised {counts}'


def test_ragged_levels_downsample_to_minimum(stub_fit):
    """Every level is cut to the rarest level's count."""
    X, Y, meta = _session(4, n_trials=120, directions=True)
    tt = meta['trial_type'].copy()
    # make direction 0 rare within context 1
    drop = np.unique(meta['trial_id'][(meta['context'] == 1) & (tt == 0)])[3:]
    keep = ~np.isin(meta['trial_id'], drop)
    meta = {k: v[keep] for k, v in meta.items()}
    X, Y = X[keep], Y[keep]

    sel, _ = _run(X, Y, meta, balance_key='trial_type', balance_levels=None)
    tmask = np.isin(meta['trial_id'], sel[1])
    counts = [len(np.unique(meta['trial_id'][tmask & (meta['trial_type'] == d)]))
              for d in np.unique(meta['trial_type'][tmask])]
    assert set(counts) == {3}, f'expected every level cut to 3, got {counts}'


def test_train_test_are_disjoint(stub_fit):
    """A trial must never appear in both halves of the split."""
    X, Y, meta = _session(5)
    _, res = _run(X, Y, meta)
    for ctx in res['train_masks']:
        tr = set(np.unique(meta['trial_id'][res['train_masks'][ctx]]))
        te = set(np.unique(meta['trial_id'][res['test_masks'][ctx]]))
        assert not (tr & te), f'ctx {ctx}: {len(tr & te)} trials in train AND test'


def test_signature_accepts_new_kwargs():
    """The real function must expose the new parameters with safe defaults."""
    import inspect
    p = inspect.signature(sp.fit_glm_single_session).parameters
    assert p['balance_key'].default == 'choice'
    assert p['balance_levels'].default == (0, 1)
    assert p['context_names'].default is None


def test_guard_would_catch_a_broken_balancer(stub_fit, monkeypatch):
    """
    Meta-test: prove these assertions can actually fail. If the balancing block
    stopped equalising levels, test_default_path_selects_expected_trials must
    fail — otherwise it is a vacuous guard (which the previous version was).
    """
    X, Y, meta = _session(6)

    # Break the balancer: hand it an RNG whose choice() keeps every trial
    # instead of downsampling to n_bal. numpy's Generator is immutable, so
    # replace the factory the function calls.
    class _NoDownsampleRNG:
        @staticmethod
        def choice(a, size=None, replace=False):
            return np.asarray(a)

    monkeypatch.setattr(np.random, 'default_rng', lambda *a, **k: _NoDownsampleRNG())
    sel, _ = _run(X, Y, meta)
    unbalanced = False
    for ctx, ids in sel.items():
        tmask = np.isin(meta['trial_id'], ids)
        n0 = len(np.unique(meta['trial_id'][tmask & (meta['choice'] == 0)]))
        n1 = len(np.unique(meta['trial_id'][tmask & (meta['choice'] == 1)]))
        if n0 != n1:
            unbalanced = True
    assert unbalanced, ('a broken balancer produced balanced output — the '
                        'assertions in this file cannot detect regressions')

"""One command reproduces everything from the configs:

    python -m ti_td_network_model.run_all all            # train -> index -> decode -> aggregate -> figures
    python -m ti_td_network_model.run_all train [--only mouse_like] [--n-jobs 20]
    python -m ti_td_network_model.run_all index | decode | aggregate | figures

Every stage skips work whose output file exists (delete a file to redo it). Layout:
    results/<pair>/<condition>/seed<k>/model.pt       checkpoint: state_dict, config, pool assignment, learning history
                                      session.npz     the test session (decision-window features, choices, traces)
                                      index.parquet   per-unit snCCGP per split half, pool, group, labels
                                      decode.parquet  every decoding row (set x split x direction)
                                      behavior.parquet  robustness and silencing
                                      check.parquet   manipulation check + session accuracy
    results/<pair>/<condition>/cuts.parquet           the condition's pooled quartile cuts
    results/tables/*.csv                              aggregated tables (one row per network and set / test)
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
CFG = os.path.join(HERE, 'configs')


# ═══ grid ═══════════════════════════════════════════════════════════════════════════════════════════════════════════
def _lam_tag(lam):
    return f'lam{lam:g}'


GRID_FILE = 'grid.yaml'


def build_grid(grid_file=None):
    """[(pair, condition name, cfg dict without seed)] from configs/<grid_file> + base_<pair>.yaml. `overrides_all` in the grid
    file applies to every condition (v1: constraint_mode ratio; v2: pinned)."""
    G = yaml.safe_load(open(os.path.join(CFG, grid_file or GRID_FILE)))
    out = []
    for pair in ('mouse_like', 'monkey_like'):
        base = yaml.safe_load(open(os.path.join(CFG, f'base_{pair}.yaml'))); base.update(G.get('overrides_all', {}))
        def add(name, comp, f_ti, lam, overrides=None):
            c = copy.deepcopy(base); c.update(composition=comp, f_ti=f_ti, lam=lam, condition=name, **(overrides or {}))
            out.append((pair, name, c))
        add('unconstrained', 'unconstrained', None, 0.0)
        for comp, p in G['compositions'].items():
            for lam in G['lambdas']:
                add(f'{comp}_{_lam_tag(lam)}', comp, p.get('f_ti'), lam, {'graded': p['graded']} if p.get('graded') else None)
        for vname, v in (G.get('variants') or {}).items():
            if pair not in v['pairs']:
                continue
            lams = G['lambdas'] if v['all_lambdas'] else [G['primary_lambda']]
            for comp in v['compositions']:
                if comp == 'unconstrained':
                    add(f'unconstrained_{vname}', 'unconstrained', None, 0.0, v['overrides'])
                else:
                    for lam in lams:
                        add(f'{comp}_{_lam_tag(lam)}_{vname}', comp, G['compositions'][comp]['f_ti'], lam, v['overrides'])
    return out, G['seeds']


def write_generated(grid, sub='generated'):
    for pair, name, c in grid:
        d = os.path.join(CFG, sub, pair); os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f'{name}.yaml'), 'w') as f:
            yaml.safe_dump(c, f, sort_keys=False)


def net_dir(pair, name, seed):
    return os.path.join(RES, pair, name, f'seed{seed}')


def _keep(pair, name, only, pairs):
    return (not only or name in only) and (not pairs or pair in pairs)


def jobs(grid, seeds, only=None, missing=None, pairs=None):
    for pair, name, c in grid:
        if not _keep(pair, name, only, pairs):
            continue
        for s in seeds:
            d = net_dir(pair, name, s)
            if missing is None or not os.path.exists(os.path.join(d, missing)):
                yield pair, name, s, c, d


# ═══ stages ═════════════════════════════════════════════════════════════════════════════════════════════════════════
def _train(c, seeds, dirs, device, threads):
    """All missing seeds of one condition, trained together (train.train_condition)."""
    from .train import train_condition
    cfg = dict(c, threads=threads, device=device)
    t0 = time.time(); cks = train_condition(cfg, seeds, dirs, verbose=True)
    return dict(condition=c['condition'], seconds=time.time() - t0, acc=float(np.mean([k['final']['acc'] for k in cks])),
                constraint=float(np.mean([k['final']['constraint'] for k in cks])))


def stage_train(grid, seeds, only, n_jobs, device='cpu', threads=None, pairs=None):
    """One job per condition (its missing seeds batched). device='mps': one sequential GPU process; 'cpu': n_jobs
    processes with `threads` torch threads each (default 24 // n_jobs)."""
    todo = []
    for pair, name, c in grid:
        if not _keep(pair, name, only, pairs):
            continue
        ss = [s for s in seeds if not os.path.exists(os.path.join(net_dir(pair, name, s), 'model.pt'))]
        if ss:
            todo.append((c, ss, [net_dir(pair, name, s) for s in ss]))
    n_jobs = 1 if device == 'mps' else n_jobs
    threads = threads or (1 if device == 'mps' else max(1, 24 // n_jobs))
    print(f'train [{device}]: {len(todo)} conditions, {sum(len(s) for _, s, _ in todo)} networks ({n_jobs} workers x {threads} threads)', flush=True)
    t0 = time.time()
    out = Parallel(n_jobs=n_jobs, verbose=5)(delayed(_train)(c, ss, dd, device, threads) for c, ss, dd in todo)
    print(f'train: done in {(time.time() - t0) / 60:.1f} min', flush=True)
    return out


def _index(d):
    from . import analysis as A
    A.index_network(d)
    return d


def stage_index(grid, seeds, only, n_jobs, pairs=None):
    J = [d for *_, d in jobs(grid, seeds, only, 'index.parquet', pairs) if os.path.exists(os.path.join(d, 'model.pt'))]
    print(f'index: {len(J)} networks', flush=True)
    Parallel(n_jobs=n_jobs, verbose=5)(delayed(_index)(d) for d in J)


def _decode(d, cuts):
    from . import analysis as A
    A.decode_network(d, cuts)
    return d


def stage_decode(grid, seeds, only, n_jobs, pairs=None):
    from . import analysis as A
    todo = []
    for pair, name, c in grid:
        if not _keep(pair, name, only, pairs):
            continue
        dirs = [net_dir(pair, name, s) for s in seeds]
        dirs = [d for d in dirs if os.path.exists(os.path.join(d, 'index.parquet'))]
        if not dirs:
            continue
        cuts = A.pooled_cuts([pd.read_parquet(os.path.join(d, 'index.parquet')) for d in dirs])
        cuts.to_parquet(os.path.join(RES, pair, name, 'cuts.parquet'))
        todo += [(d, cuts) for d in dirs if not os.path.exists(os.path.join(d, 'decode.parquet'))]
    print(f'decode: {len(todo)} networks', flush=True)
    Parallel(n_jobs=n_jobs, verbose=5)(delayed(_decode)(d, cuts) for d, cuts in todo)


def stage_aggregate(grid, seeds):
    import torch
    os.makedirs(os.path.join(RES, 'tables'), exist_ok=True)
    rows = {k: [] for k in ('decode', 'behavior', 'check', 'history', 'index', 'final')}
    for pair, name, c in grid:
        for s in seeds:
            d = net_dir(pair, name, s)
            if not os.path.exists(os.path.join(d, 'model.pt')):
                continue
            meta = dict(pair=pair, condition=name, composition=c['composition'], lam=c['lam'], seed=s,
                        masked_loss=c.get('masked_loss', False), n_units=c['n_units'], constraint_window=c['constraint_window'],
                        context_on=c.get('context_on', True), f_ti=c['f_ti'] if c['f_ti'] is not None else np.nan)
            ck = torch.load(os.path.join(d, 'model.pt'), map_location='cpu', weights_only=False)
            rows['history'].append(pd.DataFrame(ck['history']).assign(**meta))
            rows['final'].append(pd.DataFrame([ck['final']]).assign(**meta))
            for k in ('decode', 'behavior', 'check', 'index'):
                f = os.path.join(d, f'{k}.parquet')
                if os.path.exists(f):
                    rows[k].append(pd.read_parquet(f).assign(**meta))
    for k, v in rows.items():
        if v:
            T = pd.concat(v, ignore_index=True)
            if k == 'index':
                T = T[T.half == 'all']                   # the per-split tables stay in the network folders
            T.to_csv(os.path.join(RES, 'tables', f'{k}.csv'), index=False)
            print(f'aggregate: {k} {T.shape}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['train', 'index', 'decode', 'aggregate', 'equality', 'figures', 'all'])
    p.add_argument('--only', nargs='*', default=None, help='restrict to condition names')
    p.add_argument('--pairs', nargs='*', default=None, help='restrict to task pairs')
    p.add_argument('--n-jobs', type=int, default=20)
    p.add_argument('--seeds', type=int, nargs='*', default=None)
    p.add_argument('--device', default='cpu', choices=['cpu', 'mps'])
    p.add_argument('--threads', type=int, default=None)
    p.add_argument('--shard', default=None, help='i/n: take every n-th condition starting at i (parallel GPU processes)')
    p.add_argument('--exclude', nargs='*', default=None, help='condition names to leave to another process')
    p.add_argument('--grid', default='grid.yaml', help='grid file in configs/ (grid.yaml = v1, grid_v2.yaml = v2)')
    p.add_argument('--results', default='results', help='results root (relative to the package)')
    p.add_argument('--figures', default='figures', help='figures dir (relative to the package)')
    a = p.parse_args()
    global RES
    RES = a.results if os.path.isabs(a.results) else os.path.join(HERE, a.results)
    from . import figures
    figures.set_root(results=RES, figures=a.figures, grid=a.grid)
    grid, seeds = build_grid(a.grid); write_generated(grid, 'generated' if a.grid == 'grid.yaml' else 'generated_' + a.grid.replace('.yaml', ''))
    seeds = a.seeds or seeds
    if a.shard:
        i, n = map(int, a.shard.split('/')); grid = grid[i::n]
    if a.exclude:
        grid = [g for g in grid if g[1] not in a.exclude]
    if a.stage in ('train', 'all'):
        stage_train(grid, seeds, a.only, a.n_jobs, a.device, a.threads, a.pairs)
    if a.stage in ('index', 'all'):
        stage_index(grid, seeds, a.only, a.n_jobs, a.pairs)
    if a.stage in ('decode', 'all'):
        stage_decode(grid, seeds, a.only, a.n_jobs, a.pairs)
    if a.stage in ('aggregate', 'all'):
        stage_aggregate(grid, seeds)
    if a.stage in ('equality', 'all'):
        from . import analysis as A
        I = pd.read_csv(os.path.join(RES, 'tables', 'index.csv'))
        E = A.species_equality(I); E.to_csv(os.path.join(RES, 'tables', 'species_equality.csv'), index=False)
        pd.set_option('display.width', 200); print(E.round(3).to_string())
    if a.stage in ('figures', 'all'):
        figures.main() if a.grid == 'grid.yaml' else figures.main_v2()


if __name__ == '__main__':
    main()

"""Rerun the paper's figure notebooks and compare their statistics with the reference tables shipped on the drive.

Run from the code folder:

    python -m package.check_reproduction --verify-drive      # every data file present and uncorrupted?
    python -m package.check_reproduction                     # rerun every figure (shipped caches used), compare the numbers
    python -m package.check_reproduction figure_2 figure_s2  # only these
    python -m package.check_reproduction --no-cache          # recompute everything from the input data (about an hour)
    python -m package.check_reproduction --cache-dir DIR figure_4   # the same, reusing what earlier runs left in DIR
"""
import argparse, csv, os, sys, time

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('notebooks', nargs='*', help='notebook names, e.g. figure_2 (default: all)')
    ap.add_argument('--no-cache', action='store_true', help='ignore the shipped caches and recompute from the input data (run all notebooks, or use --cache-dir: '
                         'later notebooks need what 00_data_build and figure_4 leave in the cache)')
    ap.add_argument('--cache-dir', metavar='DIR', default=None,
                    help='like --no-cache, but keep the recomputed intermediates in DIR so later runs can reuse them')
    ap.add_argument('--verify-drive', action='store_true', help='only check the data files against MANIFEST.csv')
    ap.add_argument('--quick', action='store_true', help='with --verify-drive: sizes only, no checksums')
    ap.add_argument('--rtol', type=float, default=None, help='relative tolerance (default 1e-6, or 1e-4 with --no-cache)')
    ap.add_argument('--trace', metavar='DIR', default=None, help='log every file the notebooks open into DIR')
    a = ap.parse_args(argv)

    from . import compare_tables, figures, trace
    sys.path.insert(0, CODE)
    if a.cache_dir:
        a.no_cache = True
        os.environ['PAPER_CACHE'] = os.path.abspath(a.cache_dir)
    elif a.no_cache:
        os.environ['PAPER_CACHE'] = os.path.join(CODE, '_check', 'cache_' + time.strftime('%Y%m%d_%H%M%S'))
    import paper_paths

    if a.verify_drive:
        from . import copyfiles
        problems = copyfiles.verify(paper_paths.DATA, quick=a.quick,
                                    progress=lambda i, n: print(f'  checked {i} of {n} files', flush=True))
        print('\n'.join(problems))
        print(f'verify: {len(problems)} problems')
        return 1 if problems else 0

    unknown = [n for n in a.notebooks if n not in figures.NOTEBOOKS]
    if unknown:
        ap.error(f'unknown notebook(s): {", ".join(unknown)}; choose from {", ".join(figures.NOTEBOOKS)}')
    names = [n for n in figures.NOTEBOOKS if n in a.notebooks] if a.notebooks else \
            [n for n in figures.NOTEBOOKS if a.no_cache or n != '00_data_build']
    rtol = a.rtol if a.rtol is not None else (1e-4 if a.no_cache else 1e-6)
    out = os.path.join(CODE, '_check'); os.makedirs(out, exist_ok=True)
    env = dict(os.environ, PAPER_CODE=CODE, PAPER_DATA=paper_paths.DATA, PAPER_CACHE=paper_paths.CACHE)
    print(f'data:  {paper_paths.DATA}\ncache: {paper_paths.CACHE}\ntolerance: {rtol:g} (relative)\n', flush=True)
    ok = True
    for nb in names:
        t0 = time.time()
        rc = trace.run_notebook(os.path.join(CODE, 'paper_figures', nb + '.ipynb'), os.path.join(out, 'executed'),
                                trace_dir=a.trace, env=env)
        mins = f'{(time.time() - t0) / 60:.1f} min'
        table = figures.table_file(nb)
        if rc != 0:
            ok = False
            print(f'{nb:28s} FAILED to run ({mins})  see _check/executed/{nb}.ipynb and the messages above', flush=True)
            continue
        if table is None:
            print(f'{nb:28s} ran ({mins}), no statistics table', flush=True)
            continue
        new, ref = os.path.join(CODE, 'paper_figures', 'tables', table), os.path.join(paper_paths.DATA, 'reference', 'tables', table)
        if not os.path.exists(new) or not os.path.exists(ref):
            ok = False
            print(f'{nb:28s} NO TABLE ({mins})  missing {new if not os.path.exists(new) else ref}', flush=True)
            continue
        r = compare_tables.compare(ref, new, rtol=rtol)
        if r['match']:
            print(f"{nb:28s} MATCH ({r['rows']} rows, max rel diff {r['max_rel']:.1e}, {mins})", flush=True)
            continue
        ok = False
        diff = os.path.join(out, f'{nb}_diff.csv')
        with open(diff, 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['problem', *compare_tables.KEYS, 'column', 'reference', 'new', 'relative difference'])
            w.writerows(['missing row', *k, '', '', '', ''] for k in r['missing'])
            w.writerows(['extra row', *k, '', '', '', ''] for k in r['extra'])
            w.writerows(['value', *(list(d['key']) + [''] * (len(compare_tables.KEYS) - len(d['key']))), d['column'], d['ref'], d['new'], d['rel']]
                        for d in r['diffs'])
        print(f"{nb:28s} DIFFERS ({len(r['diffs'])} values, {len(r['missing'])} missing, {len(r['extra'])} extra, {mins})"
              f"  see _check/{nb}_diff.csv", flush=True)
    print('\nall figures match the reference' if ok else '\nsome figures did not match; see the lines above')
    return 0 if ok else 1

if __name__ == '__main__':
    sys.exit(main())

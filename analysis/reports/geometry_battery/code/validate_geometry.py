"""Positive and negative controls for the geometry battery.

The battery must produce the textbook dissociation on synthetic data with KNOWN
geometry, or it is not measuring what it claims:

  abstract (additive / factorized)  -> CCGP HIGH, PS HIGH, SD moderate
  random high-dimensional           -> CCGP ~chance, PS ~0, SD HIGH
  pure noise                        -> everything at chance, PS ~0

If 'abstract' does not beat 'random' on CCGP, and 'random' does not beat
'abstract' on SD, the battery is broken and nothing downstream is interpretable.
"""
import numpy as np
from geometry import run_battery, balanced_dichotomies

N_NEU, N_TR, SIG = 120, 30, 1.0
rng = np.random.default_rng(7)

# 8 conditions = the vertices of a 3-bit cube
codes = [(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
cond_ids = np.arange(8)
named = {
    'v1':  ([i for i, c in enumerate(codes) if c[0] == -1], [i for i, c in enumerate(codes) if c[0] == 1]),
    'v2':  ([i for i, c in enumerate(codes) if c[1] == -1], [i for i, c in enumerate(codes) if c[1] == 1]),
    'xor12': ([i for i, c in enumerate(codes) if c[0]*c[1] == -1], [i for i, c in enumerate(codes) if c[0]*c[1] == 1]),
}


def make(kind, amp=2.0):
    if kind == 'abstract':
        W = rng.normal(size=(3, N_NEU))
        mus = np.array([amp * (c[0]*W[0] + c[1]*W[1] + c[2]*W[2]) / np.sqrt(3) for c in codes])
    elif kind == 'random':
        mus = amp * rng.normal(size=(8, N_NEU))
    elif kind == 'noise':
        mus = np.zeros((8, N_NEU))
    X, cond = [], []
    for i in range(8):
        X.append(mus[i] + SIG * rng.normal(size=(N_TR, N_NEU)))
        cond.append(np.full(N_TR, cond_ids[i]))
    return np.vstack(X), np.concatenate(cond)


print(f'{len(balanced_dichotomies(range(8)))} balanced dichotomies of 8 conditions '
      f'(expect 35); of 4 conditions: {len(balanced_dichotomies(range(4)))} (expect 3)\n')

print('NOTE: ccgp_mean/ps_mean average over ALL 35 dichotomies, most of which')
print('      correspond to no task variable. For an abstract geometry those sit at')
print('      chance and dilute the signal, so CCGP/PS are asserted on the NAMED task')
print('      dichotomies (the Bernardi convention). Only SD is an all-dichotomy mean.\n')
print(f"{'geometry':10s} {'ccgp_v1':>8s} {'ps_v1':>7s} {'SD':>7s} | "
      f"{'ccgp_all':>8s} {'ps_all':>7s} {'dec_xor12':>10s}")
res = {}
for kind in ['abstract', 'random', 'noise']:
    X, cond = make(kind)
    r = run_battery(X, cond, named=named)
    res[kind] = r
    print(f"{kind:10s} {r['ccgp_v1']:8.3f} {r['ps_v1']:7.3f} {r['sd']:7.3f} | "
          f"{r['ccgp_mean']:8.3f} {r['ps_mean']:7.3f} {r['dec_xor12']:10.3f}")

print('\n--- assertions ---')
ok = True
checks = [
    ('abstract CCGP(v1) > random CCGP(v1)', res['abstract']['ccgp_v1'] > res['random']['ccgp_v1'] + 0.2),
    ('abstract CCGP(v1) high in absolute terms', res['abstract']['ccgp_v1'] > 0.8),
    ('abstract PS(v1)   > random PS(v1)',   res['abstract']['ps_v1'] > res['random']['ps_v1'] + 0.2),
    ('random SD         > abstract SD',     res['random']['sd'] > res['abstract']['sd'] + 0.05),
    ('noise CCGP(v1) ~ chance',             abs(res['noise']['ccgp_v1'] - 0.5) < 0.08),
    ('noise SD       ~ chance',             abs(res['noise']['sd'] - 0.5) < 0.05),
    ('noise PS(v1)   ~ 0',                  abs(res['noise']['ps_v1']) < 0.2),
    ('abstract: xor NOT decodable',         res['abstract']['dec_xor12'] < 0.65),
    ('random:   xor IS  decodable',         res['random']['dec_xor12'] > 0.8),
]
for name, passed in checks:
    print(f'  [{"PASS" if passed else "FAIL"}] {name}')
    ok &= passed
print('\nBATTERY VALIDATION:', 'PASS' if ok else 'FAIL')

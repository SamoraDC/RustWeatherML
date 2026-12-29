"""Size of the pool test. (1) seeds of the same model against each other; (2) arms relabelled at random with different dependence structures; (3) interval that allows autocorrelated weeks (long-run variance); (4) seed noise not covered by the interval."""
import os, sys, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, numpy as np
from scipy import stats
m = C.meta(); ok, cell = m['ok'], m['cell']; L = C.load; W_ = np.arange(52); f = lambda e: C.weekly(np.where(ok, np.abs(e), 0.)); mean = lambda *n: np.mean([L(x) for x in n], 0); out = {}
print('-- (1) placebo: two seeds of the same model, and two implementations of the same model')
for a, b in (('ma_s1', 'ma_s2'), ('ma_s1', 'ma_s3'), ('ma_s2', 'ma_s3'), ('treel1_s1', 'treel1_s2'), ('treel1_s1', 'treel1_s3'), ('treel1_s2', 'treel1_s3'), ('treel2_s1', 'treel2_s2'), ('treel2_s1', 'treel2_s3'), ('treel2_s2', 'treel2_s3'), ('ma_s1', 'new_sum')):
    r = C.two_way(f(L(a)), f(L(b)), cell, W_); p2 = 2 * min(r['p'], 1 - r['p']); out[f'{a} {b}'] = {k: v for k, v in r.items() if k not in ('gi', 'keep')}; print(f"{a:10} -> {b:10} {C.show(r, 3)}  two-sided p {p2:.3f}")
u, inv = np.unique(cell, return_inverse=True); fold = (np.random.default_rng(20261225).permutation(50000) * 0)  # folds are rebuilt below from the station pool, as in the study
import json
J = json.load(open(f'{C.DATA}/explora_pool/pool.json')); la, lo = np.array(J['lat'], float), np.array(J['lon'], float); c618 = np.floor((la + 90) / 8).astype(int) * 100 + np.floor((lo + 180) / 8).astype(int); uu, ii = np.unique(c618, return_inverse=True); fold = (np.random.default_rng(20261225).permutation(len(uu)) % 5)[ii][m['U']]
P = []
for a, b in (('ma_s1', 'ma_s2'), ('ma_s1', 'ma_s3'), ('ma_s2', 'ma_s3')):
    A, B = f(L(a)), f(L(b))
    for k in range(5): r = C.two_way(A[fold == k], B[fold == k], cell[fold == k], W_); P.append((r['gain'], 2 * min(r['p'], 1 - r['p'])))
P = np.array(P); print('seed against seed inside each of the 5 regional folds (15 comparisons): gains', P[:, 0].round(2).tolist(), '| p < 0.05 in', int((P[:, 1] < .05).sum()), 'of 15'); out['fold seeds'] = P
print('   station folds', np.bincount(fold), '| gain of C1 by fold', [round(C.two_way(f(mean('treel1_s1', 'treel1_s2', 'treel1_s3'))[fold == k], f(mean('ma_s1', 'ma_s2', 'ma_s3'))[fold == k], cell[fold == k], W_)['gain'], 2) for k in range(5)], 'RAW against trees', [round(C.two_way(f(L('treel1_s1'))[fold == k], f(L('raw_s1'))[fold == k], cell[fold == k], W_)['gain'], 2) for k in range(5)])
print('-- (2) random relabelling of the arms: share of |t| above the 5 % limit, nominal 0.05')
def fast(A, B, i1):
    """same statistic as common.two_way for unit weights, on precomputed cell index"""
    a, b = A.sum(1), B.sum(1); R = b / a; gi = 100 * (1 - R); g = gi.mean(); inf = (-100 * (B - R[:, None] * A) / a[:, None] + (gi - g)[:, None] / 52) / len(a); M = np.zeros((i1.max() + 1, 52)); np.add.at(M, i1, inf); c, w = M.shape; v1, v2, v12 = (M.sum(1) ** 2).sum() * c / (c - 1), (M.sum(0) ** 2).sum() * w / (w - 1), (M ** 2).sum(); return g, np.sqrt(max(v1 + v2 - v12, v1, v2))
q = stats.t.ppf(.975, 51); rng = np.random.default_rng(11); reg = np.unique(m['region'], return_inverse=True)[1]; c16 = np.unique(np.floor((m['lat'] + 90) / 16) * 1000 + np.floor((m['lon'] + 180) / 16), return_inverse=True)[1]; nc = inv.max() + 1; sg = lambda *s: rng.choice([False, True], s)
def ar(rho):
    x = np.zeros(52, bool); x[0] = rng.random() < .5
    for t in range(1, 52): x[t] = x[t - 1] if rng.random() < (1 + rho) / 2 else ~x[t - 1]
    return x
DES = {'station x week': lambda: sg(541, 52), 'cell x week': lambda: sg(nc, 52)[inv], 'whole cells': lambda: np.repeat(sg(nc)[inv][:, None], 52, 1), 'whole weeks': lambda: np.repeat(sg(52)[None], 541, 0), 'cell and week together': lambda: sg(nc)[inv][:, None] ^ sg(52)[None], 'whole 16-degree cells': lambda: np.repeat(sg(c16.max() + 1)[c16][:, None], 52, 1), 'region x month (4 weeks)': lambda: np.repeat(sg(7, 13), 4, 1)[reg], 'weeks with persistence 0.4': lambda: np.repeat(ar(.4)[None], 541, 0), 'weeks with persistence 0.7': lambda: np.repeat(ar(.7)[None], 541, 0)}
for t, a, b in (('C1', mean('treel1_s1', 'treel1_s2', 'treel1_s3'), mean('ma_s1', 'ma_s2', 'ma_s3')), ('C1r', L('treel1_s1'), L('raw_s1')), ('C2', L('nomem_s1'), L('ma_s1')), ('C3', L('abl_duas'), L('ma_s1'))):
    A, B = f(a), f(b); row = []
    for d, g in DES.items():
        Z = np.array([fast(np.where(s, B, A), np.where(s, A, B), inv) for s in (g() for _ in range(1000))]); row.append((np.abs(Z[:, 0] / Z[:, 1]) > q).mean()); out.setdefault('size', {}).setdefault(t, {})[d] = dict(rate=row[-1], largest=float(np.abs(Z[:, 0]).max()), sd=float(Z[:, 0].std()))
    print(f'{t:4}' + ' | '.join(f'{d} {x:.3f}' for d, x in zip(DES, row)) + f" | largest |gain| in 1000 draws, station x week {out['size'][t]['station x week']['largest']:.2f} %, whole cells {out['size'][t]['whole cells']['largest']:.2f} %", flush=True)
print('-- (3) interval with autocorrelated weeks (Bartlett weights over L weeks for pairs of different cells, any lag inside a cell)')
def hac(A, B, lag, detrend=False):
    k = A.sum(1) > 0; A, B, i1 = A[k], B[k], inv[k]; a, b = A.sum(1), B.sum(1); R = b / a; gi = 100 * (1 - R); g = gi.mean(); inf = (-100 * (B - R[:, None] * A) / a[:, None] + (gi - g)[:, None] / 52) / len(a); M = np.zeros((nc, 52)); np.add.at(M, i1, inf); T = M.sum(0); v1 = (M.sum(1) ** 2).sum() * nc / (nc - 1); v = v1
    for l in range(lag + 1): w = (1 - l / (lag + 1)) * (1 if l == 0 else 2); v += w * ((T[l:] * T[:52 - l]).sum() - (M[:, l:] * M[:, :52 - l]).sum())
    se = np.sqrt(max(v, v1)); nb = 52 / max(1, lag) if lag else 52; df = max(5, min(51, 1.5 * nb)); q_ = stats.t.ppf(.975, df); return g, g - q_ * se, g + q_ * se, se
for t, a, b in (('C1', mean('treel1_s1', 'treel1_s2', 'treel1_s3'), mean('ma_s1', 'ma_s2', 'ma_s3')), ('C1r', L('treel1_s1'), L('raw_s1')), ('C1R', L('treel1_s1'), L('raw_long_s1')), ('C2', L('nomem_s1'), L('ma_s1')), ('C3', L('abl_duas'), L('ma_s1'))):
    A, B = f(a), f(b); r = {l: hac(A, B, l) for l in (0, 4, 8, 13)}; out.setdefault('hac', {})[t] = r; print(t, ' | '.join(f'L={l}: {x[0]:+.2f}% [{x[1]:+.2f}; {x[2]:+.2f}] se {x[3]:.3f}' for l, x in r.items()))
print('-- (4) seed noise'); G = np.array([[C.two_way(f(L(f'treel1_s{i}')), f(L(f'ma_s{j}')), cell, W_)['gain'] for j in (1, 2, 3)] for i in (1, 2, 3)]); print('C1 with every pair of single seeds', G.round(2).tolist(), 'spread', G.std().round(3)); out['seed pairs'] = G
C.record('placebo_pool', out)

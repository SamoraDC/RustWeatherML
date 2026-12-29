"""C4 against comparators that already exist in the study: v3 trained on absolute error (the score), and an ordinary 2 x 128 network on v3's own inputs, 14 cities only (l1/). Same rows for every arm; same number of seeds where possible."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cities as M, common as C, numpy as np
from cities import E, F, y, gain, S, BR, ALL, H0
A = lambda n: np.load(C.path('l1', 'arr', n + '.npy'))[:, H0:]
yy = np.load(C.path('l1', 'arr', 'y.npy'))[:, H0:]; print('same observations:', np.nanmax(np.abs(yy - y[..., 0])))
N = {}
for v in ('v3', 'agn'):
    for k in (1, 2, 3): N[f'L1 {v} s{k}'] = A(f'l1_{v}_s{k}'); N[f'net {v} s{k}'] = A(f'rede_real_{v}_s{k}')
for k in (1, 2, 3): N[f'net fixed s{k}'] = A(f'rede_fixo_v3_s{k}')
av = lambda *n: np.mean([N[x] if x in N else F[x] for x in n], 0); s3 = lambda p: [f'{p} s{k}' for k in (1, 2, 3)]
N['L1 v3 x3'] = av(*s3('L1 v3')); N['L1 agn x3'] = av(*s3('L1 agn')); N['net fixed x3'] = av(*s3('net fixed')); N['net v3 x3'] = av(*s3('net v3')); N['net agn x3'] = av(*s3('net agn')); N['v3 + net fixed x3'] = av('v3 x3', 'net fixed x3'); N['v3 + net fixed s1'] = av('v3 x3', 'net fixed s1'); N['v3 + net v3 x3'] = av('v3 x3', 'net v3 x3'); N['v3L1 + net fixed x3'] = av('L1 v3 x3', 'net fixed x3'); N['v3L1 + raw'] = av('L1 v3 x3', 'raw seen'); N['two nets'] = av('net v3 x3', 'net agn x3'); N['four old models'] = av('v3 x3', 'agn seen (trees)', 'net v3 x3', 'net agn x3'); N['v3 + net fixed + raw'] = av('v3 x3', 'net fixed x3', 'raw seen'); N['four old + raw'] = .5 * N['four old models'] + .5 * F['raw seen']; N['net fixed + raw'] = av('net fixed x3', 'raw seen')
for k in (1, 2, 3): N[f'v3 + net fixed s{k}'] = av('v3 x3', f'net fixed s{k}')
F.update(N); E.update({k: y - v for k, v in N.items()}); ok2 = M.ok & np.all([np.isfinite(E[k]) for k in N], 0); print('rows', M.ok.sum(), '->', ok2.sum()); M.ok = ok2; out = {}
print('MAE by day:'); [print(f"  {k:26}{np.nanmean(np.where(ok2, np.abs(E[k]), np.nan), (0, 1)).round(4)}  Brazil {np.nanmean(np.where(ok2[:4], np.abs(E[k][:4]), np.nan), (0, 1)).round(4)}") for k in ('v3 x3', 'L1 v3 x3', 'net fixed s1', 'net fixed x3', 'net v3 x3', 'net agn x3', 'raw seen', 'v3 + raw', 'v3 + net fixed s1', 'v3 + net fixed x3', 'v3L1 + raw', 'four old models', 'four old + raw')]
def row(a, b, **k):
    r, h = gain(a, b, **k), gain(a, b, BR, **k); sq = {**k, 'loss': np.square, 'power': .5}; r2, h2 = gain(a, b, **sq), gain(a, b, BR, **sq); out[f'{a} -> {b}'] = {n: {q: v for q, v in x.items() if q in ('gain', 'lo', 'hi', 'p')} for n, x in (('all', r), ('brazil', h), ('rmse all', r2), ('rmse brazil', h2))}
    print(f"{a + ' -> ' + b:46} MAE all {S(r)} Brazil {S(h)} | RMSE all {S(r2)} Brazil {S(h2)}", flush=True)
print('\n-- how much is the training loss (v3 is trained on squared error and scored on absolute error)'); row('v3 x3', 'L1 v3 x3'); row('L1 v3 x3', 'raw seen'); row('L1 v3 s1', 'raw seen'); row('L1 v3 x3', 'v3L1 + raw'); row('v3 x3', 'v3 + raw')
print('\n-- an ordinary network on the inputs v3 already has'); row('v3 x3', 'net fixed s1'); row('v3 x3', 'net fixed s2'); row('v3 x3', 'net fixed s3'); row('v3 x3', 'net fixed x3'); row('net fixed s1', 'raw seen'); row('net fixed s2', 'raw seen'); row('net fixed s3', 'raw seen'); row('net fixed x3', 'raw seen')
print('\n-- blends with v3'); row('v3 x3', 'v3 + net fixed s1'); row('v3 x3', 'v3 + net fixed x3'); row('v3 + net fixed s1', 'v3 + raw'); row('v3 + net fixed s2', 'v3 + raw'); row('v3 + net fixed s3', 'v3 + raw'); row('v3 + net fixed x3', 'v3 + raw')
print('\n-- the four models that existed before (2 tree sets + 2 plain networks, 3 seeds each, equal weights)'); row('v3 x3', 'four old models'); row('four old models', 'v3 + raw'); row('four old models', 'raw seen'); row('four old models', 'four old + raw'); row('v3 x3', 'four old + raw'); row('v3 x3', 'two nets'); row('two nets', 'raw seen')
print('\n-- by day, v3 + net fixed s1 -> v3 + raw, and four old models -> v3 + raw'); lead = np.zeros(ok2.shape, int) + np.arange(3)
for a in ('v3 + net fixed s1', 'four old models'):
    for l in range(3): r, h = gain(a, 'v3 + raw', mask=lead == l), gain(a, 'v3 + raw', BR, mask=lead == l); print(f'{a:20} day {l + 1}: all {S(r)} Brazil {S(h)}')
print('\n-- by city: four old models -> v3 + raw', dict(zip(C.CITIES, gain('four old models', 'v3 + raw')['by'].round(2).tolist())))
C.record('fair_cities', out)

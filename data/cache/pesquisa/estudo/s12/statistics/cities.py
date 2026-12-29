"""C4 and C5 at the 14 cities, days 1-3, 2025-02-01 .. 2026-01-31, with own code. Statistic: mean over the cities of 100 (1 - MAE_b / MAE_a) with a Student t on weekly values; then longer blocks, long-run variance, cities as clusters, leads, metrics, seeds and fair comparators."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, numpy as np
from scipy import stats
H0 = C.DAY2 * 24; y = np.load(C.path('s5', 'cid_temp.npz'))['y'][:, H0:, None]; an = np.load(C.path('s5', 'cid_temp.npz'))['an'][:, H0:]; anr = np.load(C.path('s5', 'cid_cru_temp.npz'))['an'][:, H0:]; cid = lambda n, k='m': np.load(C.path('s8', f'cid_{n}.npz'))[k][:, H0:]; npy = lambda *p: np.load(C.path(*p))[:, H0:]
F = {'v3 x3': npy('base', 'v3_visto.npy'), **{f'v3 s{k}': npy('base', f'v3_visto_s{k}.npy') for k in (1, 2, 3)}, 'raw seen': cid('cru_temp_lead_visto_s1'), 'filter-MA seen': cid('temp_lead_visto_s1'), 'raw unseen': cid('cru_temp_base_s1'), **{f'filter-MA unseen s{k}': cid(f'temp_base_s{k}') for k in (1, 2, 3)}, 'filter-MA unseen lead': cid('temp_lead_fora_s1'), 'trees unseen': npy('s4', 'UP_enc.npy'), 'filter': an, 'mean of models': anr, 'agn seen (trees)': npy('base', 'agn_visto.npy'), 'agn unseen (trees)': npy('base', 'agn_fora.npy'), 'no memory unseen': cid('temp_sem_aprendiz_s1')}
F['filter-MA unseen x3'] = np.mean([F[f'filter-MA unseen s{k}'] for k in (1, 2, 3)], 0)
F['v3 + raw'] = .5 * F['v3 x3'] + .5 * F['raw seen']; F['v3 + filter-MA'] = .5 * F['v3 x3'] + .5 * F['filter-MA seen']; F['v3 + trees unseen'] = .5 * F['v3 x3'] + .5 * F['trees unseen']; F['v3 + filter'] = .5 * F['v3 x3'] + .5 * F['filter']; F['v3 + mean of models'] = .5 * F['v3 x3'] + .5 * F['mean of models']; F['v3 + agn seen'] = .5 * F['v3 x3'] + .5 * F['agn seen (trees)']; F['v3 + raw unseen'] = .5 * F['v3 x3'] + .5 * F['raw unseen']; F['v3 s1 + raw'] = .5 * F['v3 s1'] + .5 * F['raw seen']
E = {k: y - v for k, v in F.items()}; ok = np.all([np.isfinite(e) for e in E.values()], 0); print('rows', ok.sum(), 'of', ok.size, '| rows by city', ok.sum((1, 2)).tolist()); only_v3 = np.isfinite(E['v3 x3']) & np.isfinite(E['raw seen']); print('rows of the claim itself (v3 and raw only)', only_v3.sum())
BR = np.arange(4); ALL = np.arange(14); GROUP = np.array([0, 1, 0, 0, 2, 3, 4, 4, 4, 5, 6, 6, 6, 7])  # cities within ~1000 km together
def sums(e, k, days=7, loss=np.abs): l = np.where(k, loss(np.where(k, e, 0)), 0.).sum(2); n = l.shape[1] // (24 * days); return l[:, :n * days * 24].reshape(14, n, -1).sum(2)
def gain(a, b, cities=ALL, mask=None, days=7, loss=np.abs, lag=0, cityclust=False, power=1.):
    k = ok if mask is None else ok & mask; A, B = sums(E[a], k, days, loss)[cities], sums(E[b], k, days, loss)[cities]; q = A.sum(1) > 0; A, B, gr = A[q], B[q], GROUP[cities][q]; n = A.shape[1]; R = B.sum(1) / A.sum(1); gi = 100 * (1 - R ** power); g = gi.mean(); u = -100 * power * R[:, None] ** (power - 1) * (B - R[:, None] * A) / A.sum(1, keepdims=True) * n; z = u.mean(0)
    if cityclust:  # 'any city' : groups of cities x weeks
        gg, ii = np.unique(gr, return_inverse=True); inf = (u + (gi - g)[:, None]) / len(gi) / n; M = np.zeros((len(gg), n)); np.add.at(M, ii, inf); c = len(gg); v1, v2, v12 = (M.sum(1) ** 2).sum() * c / (c - 1), (M.sum(0) ** 2).sum() * n / (n - 1), (M ** 2).sum(); se = np.sqrt(max(v1 + v2 - v12, v1, v2)); df = min(c, n) - 1
    else:
        v = z.var(ddof=1)
        for l in range(1, lag + 1): v += 2 * (1 - l / (lag + 1)) * (z[l:] * z[:-l]).sum() / (n - 1)
        se = np.sqrt(max(v, 1e-12) / n); df = n - 1 if not lag else max(5, 1.5 * n / lag)
    t = stats.t.ppf(.975, df); return dict(gain=g, lo=g - t * se, hi=g + t * se, se=se, p=float(stats.t.sf(g / se, df)), by=gi, z=z, n=n)
S = C.show; out = {}
def row(t, a, b, **k): r, h = gain(a, b, **k), gain(a, b, BR, **k); out[t] = dict(all={q: v for q, v in r.items() if q != 'z'}, brazil={q: v for q, v in h.items() if q != 'z'}); print(f"{t:58} all {S(r)} p={r['p']:.1e} | Brazil {S(h)} p={h['p']:.1e}", flush=True); return r, h
if __name__ == '__main__':
    print('\nMAE by lead:'); [print(f"  {k:24} {np.nanmean(np.where(ok, np.abs(E[k]), np.nan), (0, 1)).round(4)}  Brazil {np.nanmean(np.where(ok[:4], np.abs(E[k][:4]), np.nan), (0, 1)).round(4)}") for k in E]
    print('\n-- the claims'); row('C4 v3 x3 -> raw seen s1', 'v3 x3', 'raw seen'); row('C4 v3 x3 -> half v3 + half raw', 'v3 x3', 'v3 + raw'); row('C5 v3 x3 -> raw unseen s1', 'v3 x3', 'raw unseen'); row('C5 v3 x3 -> filter-MA unseen x3', 'v3 x3', 'filter-MA unseen x3'); row('C5 v3 x3 -> filter-MA unseen, lead known s1', 'v3 x3', 'filter-MA unseen lead')
    print('\n-- same number of seeds, seeds of v3'); [row(f'v3 s{k} -> raw seen s1', f'v3 s{k}', 'raw seen') for k in (1, 2, 3)]; row('v3 s1 -> half v3 s1 + half raw s1', 'v3 s1', 'v3 s1 + raw'); row('v3 x3 -> half v3 s1 + half raw s1 (2 members against 3)', 'v3 x3', 'v3 s1 + raw'); row('placebo v3 s1 -> v3 s2', 'v3 s1', 'v3 s2'); row('placebo v3 s2 -> v3 s3', 'v3 s2', 'v3 s3'); row('v3 s1 -> v3 x3', 'v3 s1', 'v3 x3'); [row(f'C5 v3 x3 -> filter-MA unseen s{k}', 'v3 x3', f'filter-MA unseen s{k}') for k in (1, 2, 3)]; row('placebo filter-MA unseen s1 -> s2', 'filter-MA unseen s1', 'filter-MA unseen s2'); row('placebo filter-MA unseen s1 -> s3', 'filter-MA unseen s1', 'filter-MA unseen s3')
    print('\n-- what does any second model add to v3? (half-half blends)')
    for b in ('v3 + raw', 'v3 + filter-MA', 'v3 + trees unseen', 'v3 + filter', 'v3 + mean of models', 'v3 + agn seen', 'v3 + raw unseen'): row('v3 x3 -> ' + b, 'v3 x3', b)
    for a in ('v3 + trees unseen', 'v3 + agn seen', 'v3 + filter', 'raw seen'): row(a + ' -> v3 + raw', a, 'v3 + raw')
    print('\n-- wider intervals for C4')
    for t, b in (('raw alone', 'raw seen'), ('blend', 'v3 + raw')):
        row(f'{t}: 2-week blocks', 'v3 x3', b, days=14); row(f'{t}: 4-week blocks', 'v3 x3', b, days=28); row(f'{t}: weekly, long-run variance 8 weeks', 'v3 x3', b, lag=8); r = gain('v3 x3', b, cityclust=True); print(f'{t}: cities as a sample of 8 groups ("any city")  {S(r)}'); out[t + ' any city'] = {k: v for k, v in r.items() if k != 'z'}
        z = gain('v3 x3', b)['z']; z = z - z.mean(); print(f'    weekly sd {z.std(ddof=1):.2f} points, autocorrelation lags 1-4', [round(float((z[l:] * z[:-l]).sum() / (z ** 2).sum()), 2) for l in (1, 2, 3, 4)]); zb = gain('v3 x3', b, BR)['z']; zb = zb - zb.mean(); print(f'    Brazil weekly sd {zb.std(ddof=1):.2f}, autocorrelation', [round(float((zb[l:] * zb[:-l]).sum() / (zb ** 2).sum()), 2) for l in (1, 2, 3, 4)])
    C.record('cities', out)

"""Remaining questions: C5 day by day and as a non-inferiority test; season of the Brazilian gain; CRPS at the cities; relabelling placebo at the cities; tenth-degree rows of airports with enough data; INMET by season; empty training inputs."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cities as M, common as C, numpy as np
from cities import E, F, y, gain, S, BR, ALL, H0
from scipy import stats
out = {}; lead = np.zeros(M.ok.shape, int) + np.arange(3)
def rec(n, r): out[n] = {k: r[k] for k in ('gain', 'lo', 'hi', 'p')}; return r
print('-- C5 day by day against v3 x3 (positive = better than v3); lower end = what the tie still allows')
for t, k in (('RAW unseen s1', 'raw unseen'), ('filter-MA unseen x3', 'filter-MA unseen x3'), ('filter-MA unseen, lead known s1', 'filter-MA unseen lead')):
    for c, cs in (('14 cities', ALL), ('Brazil', BR)): print(f'{t:32}{c:10} MAE ' + ' '.join(f"day {l + 1} {S(rec(f'C5 {t} {c} day {l + 1}', gain('v3 x3', k, cs, mask=lead == l)))}" for l in range(3)) + f" all days {S(rec(f'C5 {t} {c}', gain('v3 x3', k, cs)))} | RMSE all days {S(rec(f'C5 {t} {c} rmse', gain('v3 x3', k, cs, loss=np.square, power=.5)))}")
d = {c: [gain('v3 x3', 'raw unseen', cs, mask=lead == l)['z'] for l in (0, 2)] for c, cs in (('all', ALL),)}['all']; g1, g3 = (gain('v3 x3', 'raw unseen', mask=lead == l)['gain'] for l in (0, 2)); dz = d[0] - d[1]; print(f'   day 1 minus day 3 for RAW unseen: {g1 - g3:+.2f} points, t {(g1 - g3) / (dz.std(ddof=1) / 52 ** .5):.1f}')
print('\n-- is the gain in Brazil the same in the confirmation months (Feb-Sep) and in the rainy months (Oct-Jan)?'); mon = np.repeat(C.month_of_day(), 24)[None, :, None] * np.ones(M.ok.shape, int); dry, wet = (mon >= 2) & (mon <= 9), (mon >= 10) | (mon == 1)
for t, k in (('blend', 'v3 + raw'), ('RAW alone', 'raw seen')):
    for c, cs in (('14 cities', ALL), ('Brazil', BR)): a, b = gain('v3 x3', k, cs, mask=dry), gain('v3 x3', k, cs, mask=wet); se = np.hypot(a['se'], b['se']); dd = a['gain'] - b['gain']; p = 2 * stats.t.sf(abs(dd) / se, 50); out[f'season {t} {c}'] = dict(dry=a['gain'], wet=b['gain'], diff=dd, p=p); print(f"{t:10}{c:10} Feb-Sep {S(a)}  Oct-Jan {S(b)}  difference {dd:+.2f} (p {p:.3f}, two-sided, chosen after seeing the months)")
print('\n-- CRPS at the cities, same simple causal spread for both arms (30-day memory of the arm\'s own absolute error, city x lead x 6-hour block), and RAW with its own spread')
def spread(e, half=30.):
    o = np.full(e.shape, np.nan); a = np.where(M.ok, np.abs(e), 0).reshape(14, 365, 4, 6, 3).sum(3); n = M.ok.reshape(14, 365, 4, 6, 3).sum(3).astype(float); g = .5 ** (1 / half)
    for l in range(3):
        s = np.zeros((14, 4)); c = np.zeros((14, 4)); q = np.zeros((14, 365, 4)); p0 = 1.0
        for d_ in range(365):
            if d_ >= l + 2: s = g * s + a[:, d_ - l - 2, :, l]; c = g * c + n[:, d_ - l - 2, :, l]
            q[:, d_] = (s + 12 * p0) / (c + 12)
        o[:, :, l] = np.repeat(q[:, :, :, None], 6, 3).reshape(14, -1)
    return o * np.sqrt(np.pi / 2)
own = np.load(C.path('s8', 'cid_cru_temp_lead_visto_s1.npz'))['dp'][:, H0:]; CR = {k: C.crps_normal(E[k], spread(E[k])) for k in ('v3 x3', 'raw seen', 'v3 + raw', 'raw unseen')}; CR['raw seen, own spread'] = C.crps_normal(E['raw seen'], own); warm = np.zeros(M.ok.shape, bool); warm[:, 24 * 30:] = True; keep = dict(E); [E.__setitem__('crps ' + k, v) for k, v in CR.items()]; idn = lambda e: e
for k in ('raw seen', 'v3 + raw', 'raw unseen', 'raw seen, own spread'): a, b = gain('crps v3 x3', 'crps ' + k, mask=warm, loss=idn), gain('crps v3 x3', 'crps ' + k, BR, mask=warm, loss=idn); rec('CRPS ' + k, a); rec('CRPS Brazil ' + k, b); print(f"   v3 -> {k:22} all {S(a)}  Brazil {S(b)}  mean CRPS {np.nanmean(np.where(M.ok & warm, CR['v3 x3'], np.nan)):.4f} -> {np.nanmean(np.where(M.ok & warm, CR[k], np.nan)):.4f}")
print('\n-- relabelling placebo at the cities (C4 blend and RAW alone): share of |t| above the 5 % limit'); rng = np.random.default_rng(6); q = stats.t.ppf(.975, 51)
for k in ('v3 + raw', 'raw seen'):
    A, B = M.sums(E['v3 x3'], M.ok), M.sums(E[k], M.ok); r = {}
    for nm, fn in (('city x week', lambda: rng.random((14, 52)) < .5), ('whole weeks', lambda: np.repeat(rng.random((1, 52)) < .5, 14, 0)), ('whole cities', lambda: np.repeat(rng.random((14, 1)) < .5, 52, 1)), ('city x 4 weeks', lambda: np.repeat(rng.random((14, 13)) < .5, 4, 1))):
        T = []
        for _ in range(4000): s = fn(); a, b = np.where(s, B, A), np.where(s, A, B); R = b.sum(1) / a.sum(1); z = (-100 * (b - R[:, None] * a) / a.sum(1, keepdims=True) * 52).mean(0); T.append(100 * (1 - R).mean() / (z.std(ddof=1) / 52 ** .5))
        r[nm] = float((np.abs(T) > q).mean())
    out['placebo cities ' + k] = r; print('  ', k, r)
m = C.meta(); ok, cell, obs = m['ok'], m['cell'], m['obs']; L = C.load; mean = lambda *n: np.mean([L(x) for x in n], 0); PA = {'C1': (mean('treel1_s1', 'treel1_s2', 'treel1_s3'), mean('ma_s1', 'ma_s2', 'ma_s3')), 'C1r (RAW s1)': (L('treel1_s1'), L('raw_s1')), 'C1R (RAW 1800)': (L('treel1_s1'), L('raw_long_s1')), 'C2': (L('nomem_s1'), L('ma_s1')), 'C3': (L('abl_duas'), L('ma_s1'))}
whole = np.isfinite(obs) & (np.abs(obs - np.round(obs)) < .02); share = np.where(ok, whole, 0).sum(1) / np.maximum(ok.sum(1), 1); rnd = ok & whole & (share[:, None, :] > .5); air = (m['net'] == 'metar')[:, None, None]; ten = ok & air & ~rnd; ten &= (ten.sum((1, 2)) >= 500)[:, None, None]; rn2 = rnd & ((rnd.sum((1, 2)) >= 500)[:, None, None]); print(f'\n-- airports split by the resolution of the report (stations with at least 500 such rows: tenths {int(ten.any((1, 2)).sum())}, whole degrees {int(rn2.any((1, 2)).sum())})')
for t, k in (('tenths', ten), ('whole degrees', rn2)): print(f'   {t:14}' + '  '.join(f'{n} {S(rec(f"airports {t} {n}", C.paired_pool(a, b, k, cell)))}' for n, (a, b) in PA.items()))
mo = np.broadcast_to(C.month_of_day()[None, :, None], ok.shape); inm = np.broadcast_to((m['net'] == 'inmet')[:, None, None], ok.shape); print('-- INMET stations by part of the year')
for t, k in (('Feb-Sep', (mo >= 2) & (mo <= 9)), ('Oct-Jan', (mo >= 10) | (mo == 1))): print(f'   {t:14}' + '  '.join(f'{n} {S(rec(f"INMET {t} {n}", C.paired_pool(a, b, ok & inm & k, cell)))}' for n, (a, b) in PA.items()))
import json
for v, d in (('raw', 'cru_temp_p3'), ('filter', 'explora_pool_temp_p3')):
    nm = json.load(open(f'{C.DATA}/linhas_pool/{d}/nomes.json')); X = np.load(f'{C.DATA}/linhas_pool/{d}/X.npy', mmap_mode='r'); h = np.load(f'{C.DATA}/linhas_pool/{d}/h.npy'); i1, i2 = np.flatnonzero(h < 359 * 24)[::211], np.flatnonzero(h >= C.DAY2 * 24)[::211]; a, b = np.asarray(X[i1]), np.asarray(X[i2]); print(f'-- {v} table: inputs with no value at all in the training year:', [(nm[k], f'{100 * np.isfinite(b[:, k]).mean():.0f} % present in year 2') for k in range(len(nm)) if not np.isfinite(a[:, k]).any()])
C.record('extras', out)

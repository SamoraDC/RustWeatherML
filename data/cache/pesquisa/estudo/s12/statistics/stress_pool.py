"""Tries to make C1, C2, C3 disappear at the 541 held-out stations: other metrics, stricter clusters, network, region, hour, season, month, history length, whole-degree reports, worst station-days removed."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, numpy as np
from scipy import stats
m = C.meta(); ok, cell = m['ok'], m['cell']; L = C.load; mean = lambda *n: np.mean([L(x) for x in n], 0); obs = m['obs']; n_st, n_d, n_h = ok.shape
T3 = mean('treel1_s1', 'treel1_s2', 'treel1_s3'); CL = {'C1 trees x3 -> MA filter x3': (T3, mean('ma_s1', 'ma_s2', 'ma_s3')), 'C1r trees s1 -> RAW s1': (L('treel1_s1'), L('raw_s1')), 'C1R trees s1 -> RAW 1800': (L('treel1_s1'), L('raw_long_s1')), 'C2 no memory -> MA s1': (L('nomem_s1'), L('ma_s1')), 'C3 two-stage -> MA s1': (L('abl_duas'), L('ma_s1'))}
out = {k: {} for k in CL}; short = [k.split()[0] for k in CL]
def line(name, f):
    row = []
    for k, (a, b) in CL.items(): r = f(a, b); out[k][name] = {q: v for q, v in r.items() if q not in ('gi', 'keep')}; row.append(C.show(r))
    print(f"{name:46}" + ' '.join(f'{x:24}' for x in row), flush=True)
def lossgain(loss, mask=None, days=7, g1=None, g2=None, weight=None, power=1., one_way=None):
    k = ok if mask is None else ok & mask
    def f(a, b):
        A, B = (C.weekly(np.where(k, loss(e), 0.), days) for e in (a, b)); lab = np.arange(A.shape[1]) if g2 is None else g2; u = cell if g1 is None else g1
        if power == 1.: return C.two_way(A, B, u, lab, weight, one_way)
        # gain in (sum of loss)^power, e.g. RMSE: delta method on the station ratio
        q = A.sum(1) > 0; A, B, u = A[q], B[q], np.asarray(u)[q]; R = B.sum(1) / A.sum(1); gi = 100 * (1 - R ** power); g = gi.mean(); inf = (-100 * power * R[:, None] ** (power - 1) * (B - R[:, None] * A) / A.sum(1, keepdims=True) + (gi - g)[:, None] / A.shape[1]) / len(A); return cluster(inf, g, gi, u, lab)
    return f
def cluster(inf, g, gi, g1, g2):
    _, i1 = np.unique(g1, return_inverse=True); _, i2 = np.unique(g2, return_inverse=True); c, w = i1.max() + 1, i2.max() + 1; t = np.zeros((c, inf.shape[1])); np.add.at(t, i1, inf); M = np.zeros((c, w)); np.add.at(M.T, i2, t.T); v1, v2, v12 = (M.sum(1) ** 2).sum() * c / (c - 1), (M.sum(0) ** 2).sum() * w / (w - 1), (M ** 2).sum(); se = np.sqrt(max(v1 + v2 - v12, v1, v2)); q = stats.t.ppf(.975, min(c, w) - 1); return dict(gain=float(g), lo=float(g - q * se), hi=float(g + q * se), se=float(se), p=float(stats.t.sf(g / se, min(c, w) - 1)), units=len(gi), c1=c, c2=w, better=float((gi > 0).mean()), median=float(np.median(gi)))
def med(a, b):
    """gain in the median absolute error of each station; influence function of the median with a kernel density"""
    I = np.zeros((n_st, 52)); G = np.zeros(n_st)
    for i in range(n_st):
        k = ok[i, :364]; w = np.repeat(np.arange(52), 7)[:, None].repeat(8, 1)[k]; r = []
        for e in (np.abs(a[i, :364][k]), np.abs(b[i, :364][k])):
            q = np.median(e); h = 1.06 * e.std() * len(e) ** -.2; f = np.mean(np.exp(-.5 * ((e - q) / h) ** 2)) / h / np.sqrt(2 * np.pi); r.append((q, np.bincount(w, (.5 - (e <= q)) / f / len(e), 52)))
        (qa, ia), (qb, ib) = r; G[i] = 100 * (1 - qb / qa); I[i] = -100 * (ib / qa - qb * ia / qa ** 2)
    g = G.mean(); return cluster((I + (G - g)[:, None] / 52) / n_st, g, G, cell, np.arange(52))
print(' ' * 46 + ' '.join(f'{s:24}' for s in short)); A1 = np.abs; A2 = np.square
print('-- metric'); line('MAE (as claimed)', lossgain(A1)); line('RMSE', lossgain(A2, power=.5)); line('MSE', lossgain(A2)); line('median absolute error', med); line('share of errors above 2 C (exceedances)', lossgain(lambda e: (np.abs(e) > 2).astype(float))); line('tail: mean excess above 3 C', lossgain(lambda e: np.maximum(np.abs(e) - 3, 0)))
print('-- clustering (same point estimate, wider net)')
big = lambda s: np.floor((m['lat'] + 90) / s).astype(int) * 1000 + np.floor((m['lon'] + 180) / s).astype(int); mon = C.month_of_day(); u, inv = np.unique(cell, return_inverse=True); fold = (np.random.default_rng(0).permutation(len(u)) % 5)[inv]
four = np.arange(52) // 4; line('station x week', lossgain(A1, g1=np.arange(n_st))); line('8-degree cell x 4 weeks', lossgain(A1, g2=four)); line('16-degree cell x week', lossgain(A1, g1=big(16))); line('16-degree cell x 4 weeks', lossgain(A1, g1=big(16), g2=four)); line('24-degree cell x month', lossgain(A1, days=1, g1=big(24), g2=mon)); line('region (7) x week', lossgain(A1, g1=m['region'])); line('region (7) x month', lossgain(A1, days=1, g1=m['region'], g2=mon)); line('region (7) x quarter', lossgain(A1, days=1, g1=m['region'], g2=(np.arange(365) // 92)))
print('-- weights'); cnt = dict(zip(*np.unique(cell, return_counts=True))); line('one vote per 8-degree cell', lossgain(A1, weight=np.array([1 / cnt[c] for c in cell]))); cr = dict(zip(*np.unique(m['region'], return_counts=True))); line('one vote per region (7)', lossgain(A1, weight=np.array([1 / cr[c] for c in m['region']])))
print('-- network'); st = lambda q: np.broadcast_to(np.asarray(q)[:, None, None], ok.shape)
for n, t in (('inmet', 'INMET stations (Brazil)'), ('metar', 'airports (abroad)')): line(t, lossgain(A1, st(m['net'] == n)))
for r in np.unique(m['region']): line(f"region {r} ({(m['region'] == r).sum()})", lossgain(A1, st(m['region'] == r)))
print('-- local solar hour'); hour = (np.arange(8)[None] * 3 + m['phase'][:, None] + m['lon'][:, None] / 15) % 24; hb = np.broadcast_to((hour // 3).astype(int)[:, None, :], ok.shape)
for h in range(8): line(f'solar hour {3 * h:02d}-{3 * h + 3:02d}', lossgain(A1, hb == h))
print('-- local season'); mo = np.broadcast_to(mon[None, :, None], ok.shape); sh = np.where(st(m['lat'] < 0), (mo + 5) % 12 + 1, mo); ssn = (sh % 12) // 3
for s, t in enumerate(('winter', 'spring', 'summer', 'autumn')): line('local ' + t, lossgain(A1, ssn == s))
print('-- calendar month')
for q in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1): line(f'month {q:02d}', lossgain(A1, mo == q))
print('-- valid days already in the memory'); H = m['hist'][:, C.DAY2 - 2:-2]; H = np.broadcast_to(H[:, :365, None], ok.shape)
for a, b in ((0, 200), (200, 300), (300, 400), (400, 500), (500, 600), (600, 800)): line(f'{a}-{b} days ({(np.any(ok & (H >= a) & (H < b), (1, 2))).sum()} st.)', lossgain(A1, (H >= a) & (H < b)))
print('-- station size of error'); tot = np.nanmean(np.abs(L('rawmean')), (1, 2)); qt = np.quantile(tot, [1 / 3, 2 / 3])
for t, k in (('lowest third of raw error', tot < qt[0]), ('middle third', (tot >= qt[0]) & (tot < qt[1])), ('highest third', tot >= qt[1])): line(t, lossgain(A1, st(k)))
C.record('stress_pool', out)

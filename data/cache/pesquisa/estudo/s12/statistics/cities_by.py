"""C4, C5 by city, month, season, hour, lead and metric; whole-degree reports; worst days removed; every city tested with Holm; how much of the Brazilian gain is noise."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, numpy as np, datetime as dt
from scipy import stats
from cities import E, F, ok, y, gain, row, sums, ALL, BR, GROUP, S, H0
import cities as M
out = {}
print('-- by city: gain in MAE over v3 x3 with a t on 52 weeks; * = Holm over the 14 cities at 5 % (two-sided)')
for t, b in (('raw seen', 'raw seen'), ('blend', 'v3 + raw'), ('raw unseen', 'raw unseen'), ('filter-MA unseen x3', 'filter-MA unseen x3')):
    R = [gain('v3 x3', b, np.array([c])) for c in range(14)]; p = np.array([2 * min(r['p'], 1 - r['p']) for r in R]); o = np.argsort(p); sig = np.zeros(14, bool)
    for j, i in enumerate(o):
        if p[i] < .05 / (14 - j): sig[i] = True
        else: break
    out[t] = {C.CITIES[c]: dict(gain=R[c]['gain'], lo=R[c]['lo'], hi=R[c]['hi'], p=p[c], holm=sig[c]) for c in range(14)}; print(f'{t}: ' + '; '.join(f"{C.CITIES[c]} {R[c]['gain']:+.2f} [{R[c]['lo']:+.2f}; {R[c]['hi']:+.2f}]{'*' if sig[c] else ''}" for c in range(14))); print('    losing cities:', [C.CITIES[c] for c in range(14) if R[c]['gain'] < 0], '| significantly worse:', [C.CITIES[c] for c in range(14) if sig[c] and R[c]['gain'] < 0])
def rec(t, r, h): out[t] = {k: {q: v for q, v in x.items() if q in ('gain', 'lo', 'hi', 'p')} for k, x in (('all', r), ('brazil', h))}
PAIR = (('raw alone', 'raw seen'), ('blend', 'v3 + raw'), ('raw unseen', 'raw unseen'))
def multi(t, **k):
    s = f'{t:44}'
    for n, b in PAIR: r, h = gain('v3 x3', b, **k), gain('v3 x3', b, BR, **k); rec(f'{n} | {t}', r, h); s += f'{n}: {S(r)} BR {S(h)} | '
    print(s, flush=True)
print('\n-- by lead'); lead = np.zeros(ok.shape, int) + np.arange(3)
for l in range(3): multi(f'day {l + 1}', mask=lead == l)
print('\n-- metrics'); multi('MAE'); multi('RMSE', loss=np.square, power=.5); multi('errors above 2 C', loss=lambda e: (np.abs(e) > 2).astype(float))
frac = np.abs(y - np.round(y)) < .02; rnd = np.broadcast_to(frac & (np.nanmean(np.where(np.isfinite(y), frac, np.nan), 1, keepdims=True) > .9), ok.shape)
def withmask(fn):
    """loss that needs the rounding mask: swap the errors for the transformed ones"""
    keep = dict(E); [E.__setitem__(k, fn(v)) for k, v in keep.items()]; return keep
for t, fn in (('distance to obs +- 0.5 (11 whole-degree cities)', lambda e: np.where(rnd, np.maximum(np.abs(e) - .5, 0), np.abs(e))), ('truth uniform in obs +- 0.5', lambda e: np.where(rnd & (np.abs(e) < .5), e ** 2 + .25, np.abs(e))), ('forecast rounded too', lambda e: np.where(rnd, np.abs(np.round(e)), np.abs(e)))): keep = withmask(fn); multi(t); [E.__setitem__(k, v) for k, v in keep.items()]
def median_gain(b, cities):
    g = []; rng = np.random.default_rng(0); wk = np.repeat(np.arange(52), 168)
    X = [[np.abs(E[k][c, :8736][ok[c, :8736]]) for k in ('v3 x3', b)] + [np.repeat(wk[:, None], 3, 1)[ok[c, :8736]]] for c in cities]
    pt = np.mean([100 * (1 - np.median(x[1]) / np.median(x[0])) for x in X]); srt = []
    for a, bb, w in X: oa, ob = np.argsort(a), np.argsort(bb); srt.append((a[oa], w[oa], bb[ob], w[ob]))
    for _ in range(400):
        n = np.bincount(rng.integers(0, 52, 52), minlength=52); r = []
        for a, wa, bb, wb in srt: ca, cb = np.cumsum(n[wa]), np.cumsum(n[wb]); r.append(100 * (1 - bb[np.searchsorted(cb, cb[-1] / 2)] / a[np.searchsorted(ca, ca[-1] / 2)]))
        g.append(np.mean(r))
    return f'{pt:+.2f}% [{np.percentile(g, 2.5):+.2f}; {np.percentile(g, 97.5):+.2f}]'
print('median absolute error                       ' + ' | '.join(f'{n}: {median_gain(b, ALL)} BR {median_gain(b, BR)}' for n, b in PAIR))
print('\n-- worst 5 % of city-days removed (mean of both arms)')
for n, b in PAIR:
    da, db = (np.where(ok, np.abs(E[k]), 0).reshape(14, 365, 24, 3).sum(2) / np.maximum(ok.reshape(14, 365, 24, 3).sum(2), 1) for k in ('v3 x3', b)); v = da + db; k = np.repeat((v <= np.quantile(v, .95))[:, :, None], 24, 2).reshape(ok.shape); r, h = gain('v3 x3', b, mask=k), gain('v3 x3', b, BR, mask=k); rec(f'{n} | trimmed', r, h); print(f'{n}: {S(r)} Brazil {S(h)}')
print('\n-- by month (4 to 5 weeks each: read the pattern, not the single month)'); mon = np.repeat(C.month_of_day(), 24)[None, :, None] * np.ones(ok.shape, int)
for q in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1): multi(f'month {q:02d}', mask=mon == q)
print('\n-- Feb-Sep (the months of the confirmation period) and Oct-Jan'); multi('Feb-Sep', mask=(mon >= 2) & (mon <= 9)); multi('Oct-Jan', mask=(mon >= 10) | (mon == 1))
print('\n-- local solar time'); lon = np.array([-46.655, -43.163, -45.861, -47.135, -73.9692, -118.387, 0.055, 13.531, 10.720, 139.781, 121.337, 106.639, 118.863, 55.366]); sol = ((np.arange(ok.shape[1])[None] % 24 + lon[:, None] / 15) % 24)[..., None] * np.ones(3)
for a, b_ in ((0, 6), (6, 12), (12, 18), (18, 24)): multi(f'solar hour {a:02d}-{b_:02d}', mask=(sol >= a) & (sol < b_))
print('\n-- by third of the training block (weeks since the network was last trained): 4-month blocks'); day = np.arange(365)[None, :, None] * np.ones((1, 1, 1), int); st = np.array([0, 120, 242]); since = np.arange(365) - st[np.searchsorted(st, np.arange(365), 'right') - 1]; sd = np.repeat(since, 24)[None, :, None] * np.ones(ok.shape, int)
for a, b_ in ((0, 41), (41, 82), (82, 130)): multi(f'{a}-{b_} days after the last training day', mask=(sd >= a) & (sd < b_))
C.record('cities_by', out)

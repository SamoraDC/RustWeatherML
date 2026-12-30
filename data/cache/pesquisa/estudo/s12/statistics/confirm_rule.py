"""The registered primary test of the confirmation (confirm/score.py: half v3 + half new beats v3 by >= 1.0 % with one-sided p < 0.01, 14 cities, days 1-3). (1) Which ORDINARY second models would pass it on the same calendar window one year earlier (1 Feb - 21 Sep 2025)? (2) Probability of passing in 33 weeks, blocks of 4 weeks. (3) Weeks needed by this exact rule when the true gain is 2 %. (4) Does the placebo of score.py see the gain of averaging?"""
import os, sys, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, numpy as np
with contextlib.redirect_stdout(io.StringIO()): import fair_cities as FC; from fair_cities import M
from cities import E, F, y, gain, S, BR, ALL, H0
from scipy import stats
rng = np.random.default_rng(12); out = {}; v3 = F['v3 x3']; T = y.shape[1]; hour = np.arange(T)[None, :, None] * np.ones(M.ok.shape, int); window = hour < 232 * 24 + 24 * 1  # 1 Feb .. 21 Sep 2025 = 233 days
def permute_days(x, seed):  # correction of another day of the same city and month, like the placebo of score.py
    r = np.random.default_rng(seed); mo = C.month_of_day()[:T // 24]; o = x.reshape(14, T // 24, 24, 3).copy(); src = o.copy()
    for c in range(14):
        for m in np.unique(mo): d = np.flatnonzero(mo == m); o[c, d] = src[c, r.permutation(d)]
    return o.reshape(14, T, 3)
second = {'NEW: raw seen (1 seed)': 'raw seen', 'NEW: filter-MA seen (1 seed)': 'filter-MA seen', 'NEW: raw, city never seen': 'raw unseen', 'ordinary net, v3 inputs, s1': 'net fixed s1', 'ordinary net, v3 inputs, s2': 'net fixed s2', 'ordinary net, v3 inputs, s3': 'net fixed s3', 'ordinary net, v3 inputs, x3': 'net fixed x3', 'ordinary net, early stopping, s1': 'net v3 s1', 'ordinary net, early stopping, x3': 'net v3 x3', 'ordinary net, unseen-city inputs, x3': 'net agn x3', 'trees of the pool, city never seen': 'trees unseen', 'trees, unseen-city inputs': 'agn seen (trees)', 'v3 on absolute error, x3': 'L1 v3 x3', 'trees on abs. error, unseen-city inputs x3': 'L1 agn x3', 'plain mean of seven models': 'mean of models'}
E['placebo'] = y - (.5 * v3 + .5 * (F['mean of models'] + permute_days(np.nan_to_num(F['raw seen'] - F['mean of models']), 7)))
def passes(g, z, n, reps=20000, block=4):
    W = len(z); k = -(-n // block); s = rng.integers(0, W, (reps, k)); x = z[(s[:, :, None] + np.arange(block)) % W].reshape(reps, -1)[:, :n] + g; m = x.mean(1); p = stats.t.sf(m / (x.std(1, ddof=1) / np.sqrt(n)), n - 1); return float(((m >= 1.0) & (p < .01)).mean())
print(f"{'half v3 + half ...':44}{'whole year':>26}{'1 Feb - 21 Sep 2025':>32}   passes there?  P(pass in 33 weeks)")
for t, k in second.items():
    E['b'] = y - .5 * (v3 + F[k]); r, w = gain('v3 x3', 'b'), gain('v3 x3', 'b', mask=window); act = w['z'] != 0; n = int(act.sum()); zz = w['z'][act] * n / 52; se = zz.std(ddof=1) / np.sqrt(n); p = float(stats.t.sf(w['gain'] / se, n - 1)); ok = w['gain'] >= 1 and p < .01; pp = passes(r['gain'], r['z'], 33); b = gain('v3 x3', 'b', BR, mask=window); out[t] = dict(year=r['gain'], window=w['gain'], p=p, passes=bool(ok), prob=pp, brazil_window=b['gain'], weeks=n); print(f"{t:44}{S(r):>26}   {w['gain']:+.2f} % (p {p:.1e}, Brazil {b['gain']:+.2f} %, {n} weeks)   {'PASSES' if ok else 'fails '}   {pp:.3f}")
r = gain('v3 x3', 'placebo'); print(f"placebo of score.py (correction of another day): {S(r)} - it loses by construction and says nothing about the gain of averaging two models"); out['placebo'] = r['gain']
print('\nWeeks needed by the registered rule (gain >= 1.0 % and p < 0.01) when the true gain is:')
z = gain('v3 x3', 'v3 + raw')['z']; zb = gain('v3 x3', 'v3 + raw', BR)['z']
for g in (2.5, 2., 1.5, 1.2, 1.0):
    P = {n: passes(g, z, n, 8000) for n in range(3, 61)}; need = {q: next((n for n in P if all(P[m] >= q for m in range(n, min(n + 3, 61)))), None) for q in (.8, .9, .95)}; print(f'   {g} %: 80/90/95 % power at {need[.8]}/{need[.9]}/{need[.95]} weeks; at 33 weeks {P[33]:.3f}'); out[f'weeks {g}'] = need | {'33': P[33]}
print('   true gain 0 %: P(pass) at 33 weeks', passes(0., z, 33))
print('\nBrazil, one-sided t, true gain found with 80 % power after 33 weeks: 5 % test and Holm of 6, blocks of 4 weeks:', end=' ')
def power(g, z, n, a, reps=8000): W = len(z); k = -(-n // 4); s = rng.integers(0, W, (reps, k)); x = z[(s[:, :, None] + np.arange(4)) % W].reshape(reps, -1)[:, :n] + g; return float((stats.t.sf(x.mean(1) / (x.std(1, ddof=1) / np.sqrt(n)), n - 1) < a).mean())
mde = {(w, a, q): next(g for g in np.arange(.1, 5, .05) if power(g, zz_, 33, a) >= q) for w, zz_ in (('14 cities', z), ('Brazil', zb)) for a in (.05, .05 / 6) for q in (.8, .9)}; print({f'{w} alpha {a:.4f} power {q}': round(float(v), 2) for (w, a, q), v in mde.items()}); out['mde'] = {str(k): float(v) for k, v in mde.items()}
print('\nThe question the primary test does not ask: is the new model better than an ordinary network as the second half?')
for a in ('net fixed s1', 'net fixed s2', 'net fixed s3', 'net v3 s1', 'net v3 x3', 'net agn x3'):
    E['a'] = y - .5 * (v3 + F[a]); r, h, w = gain('a', 'v3 + raw'), gain('a', 'v3 + raw', BR), gain('a', 'v3 + raw', mask=window); r2, h2 = gain('a', 'v3 + raw', loss=np.square, power=.5), gain('a', 'v3 + raw', BR, loss=np.square, power=.5); out['v3 + ' + a + ' -> v3 + raw'] = dict(all=[r['gain'], r['lo'], r['hi']], brazil=[h['gain'], h['lo'], h['hi']], window=w['gain'], rmse=[r2['gain'], r2['lo'], r2['hi']], rmse_br=[h2['gain'], h2['lo'], h2['hi']]); print(f'   half v3 + half {a:14} -> half v3 + half new: MAE {S(r)}  Brazil {S(h)}  | RMSE {S(r2)}  Brazil {S(h2)}')
C.record('confirm_rule', out)

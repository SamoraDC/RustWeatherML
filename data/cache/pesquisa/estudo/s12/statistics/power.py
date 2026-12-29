"""Weeks of the confirmation period needed to detect a true gain of the half-half average (v3 x3 + RAW s1) over v3 at the 14 cities, from the week-to-week noise of the exploration year. Formula (noncentral t) and simulation (blocks of the observed weekly effects, recentred), for the test the study uses (Student t on weekly values)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cities as M, common as C, numpy as np
from cities import F, E, y, gain, BR, ALL, H0
from scipy import stats
net = np.mean([np.load(C.path('l1', 'arr', f'rede_fixo_v3_s{k}.npy'))[:, H0:] for k in (1, 2, 3)], 0); F['v3 + net'] = .5 * (F['v3 x3'] + net); E['v3 + net'] = y - F['v3 + net']; out = {}
def need(sd, delta, alpha, power, side):
    for n in range(3, 400):
        t = stats.t.ppf(1 - alpha / side, n - 1)
        if stats.nct.sf(t, n - 1, delta / sd * np.sqrt(n)) >= power: return n
    return 400
def lrv(z):
    """inflation of the variance of a mean by autocorrelation, Bartlett weights over 4 weeks"""
    e = z - z.mean(); v = (e ** 2).sum(); return max(1., 1 + 2 * sum((1 - l / 5) * (e[l:] * e[:-l]).sum() / v for l in range(1, 5)))
rng = np.random.default_rng(8)
def sim(z, delta, n, alpha, side, reps=4000, block=4):
    """moving blocks of `block` weeks from the recentred series"""
    e = z - z.mean(); W = len(e); k = int(np.ceil(n / block)); s = rng.integers(0, W, (reps, k)); ix = (s[:, :, None] + np.arange(block)[None, None]) % W; x = e[ix].reshape(reps, -1)[:, :n] + delta; t = x.mean(1) / (x.std(1, ddof=1) / np.sqrt(n)); return float((t > stats.t.ppf(1 - alpha / side, n - 1)).mean())
mon = np.repeat(C.month_of_day(), 24)[None, :, None] * np.ones(M.ok.shape, int); season = (mon >= 2) & (mon <= 9)
for name, a, b in (('half v3 + half raw against v3', 'v3 x3', 'v3 + raw'), ('raw alone against v3', 'v3 x3', 'raw seen'), ('half v3 + half raw against half v3 + ordinary network', 'v3 + net', 'v3 + raw')):
    for where, cs in (('14 cities', ALL), ('Brazil', BR)):
        r = gain(a, b, cs)
        f = gain(a, b, cs, mask=season)
        z = r['z']; act = f['z'] != 0; zf = f['z'][act] * act.sum() / 52;  # the influence values are scaled by 52 weeks, only the active ones carry data
        sd, sdf, inf = z.std(ddof=1), zf.std(ddof=1), lrv(z); s = max(sd, sdf) * np.sqrt(inf); print(f"\n{name}, {where}: observed {r['gain']:+.2f} % (Feb-Sep {f['gain']:+.2f} %), weekly sd {sd:.2f} (Feb-Sep {sdf:.2f}), variance inflation by autocorrelation x{inf:.2f}, sd used {s:.2f}")
        o = {}
        for delta in ((2., 1.) if 'against v3' in name else (1., .5)):
            for alpha, side, t in ((.05, 2, 'two-sided 5 %'), (.05 / 6, 1, 'one-sided 5 % / 6 (Holm)')):
                n80, n90, n95 = (need(s, delta, alpha, p, side) for p in (.8, .9, .95)); sm = {n: sim(z, delta, n, alpha, side) for n in (4, 6, 8, 12, 16, 24, 33)}; m = next((n for n in range(3, 120) if sim(z, delta, n, alpha, side, 2000) >= .9), None); o[f'{delta} {t}'] = dict(n80=n80, n90=n90, n95=n95, sim90=m, sim=sm); print(f'   true gain {delta} %, {t:26}: weeks for power 80/90/95 % = {n80}/{n90}/{n95}; by simulation 90 % at {m} weeks; power at 33 weeks {sm[33]:.3f}')
        ci = lambda n: stats.t.ppf(.975, n - 1) * s / np.sqrt(n); mde = lambda n: next(d for d in np.arange(.05, 60, .01) if stats.nct.sf(stats.t.ppf(1 - .05 / 6, n - 1), n - 1, d / s * np.sqrt(n)) >= .9); print(f'   at 33 weeks: half-width of the 95 % interval {ci(33):.2f} %, smallest true gain found with 90 % power (Holm of 6) {mde(33):.2f} %; per part of Amendment 3: 14 weeks {mde(14):.2f} %, 4 weeks {mde(4):.2f} %, 15 weeks {mde(15):.2f} %'); out[f'{name} | {where}'] = dict(gain=r['gain'], febsep=f['gain'], sd=sd, sdf=sdf, inflation=inf, half=ci(33), mde33=mde(33), needs=o)
# false alarms of the same test on recentred series (size under real autocorrelation)
for where, cs in (('14 cities', ALL), ('Brazil', BR)): z = gain('v3 x3', 'v3 + raw', cs)['z']; print(f'\nsize of the weekly t test with the true gain at zero, {where}: ' + ', '.join(f'{n} weeks {sim(z, 0., n, .05, 1, 20000):.3f}' for n in (8, 16, 33)) + ' (nominal 0.050 one-sided)')
C.record('power', out)

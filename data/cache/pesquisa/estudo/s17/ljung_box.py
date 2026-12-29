"""Autocorrelation audit of the errors that are left (Ljung-Box and its version for the size of the errors, McLeod-Li). Saved forecasts only, nothing is trained. usage: ljung_box.py seeds
A forecast made l + 1 days ahead cannot know the errors of the last l + 1 days, and consecutive errors overlap, so the ordinary test (lags 1 to 7) always rejects and says nothing useful. The usable test starts at the first day that is known when the forecast is issued: lags l + 2 to l + 8.
Statistic robust to days of different size of error (each lag is standardised by its own products, Lobato, Nankervis and Savin 2001). Expected number of rejections at 5 % without any pattern: 0.7 of 14 cities.
Written before looking: a pattern counts only if a correction fitted on the past alone lowers the mean absolute error (or the interval score) by 0.3 % or more; otherwise the question is closed."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); import arnes as A, numpy as np, warnings
from scipy.stats import chi2
warnings.simplefilter('ignore'); seeds = sys.argv[1].split(','); C = np.load('s5/cid_cru_temp_live.npz'); s0 = A.hora(2025, 2, 1); y = C['y'][:, s0:]; D = y.shape[1] // 24; cut = lambda a: a[:, s0:][:, :D * 24]
y = y[:, :D * 24]; base = cut(C['an']); v3 = cut(np.load('base/v3_visto.npy')); N = [np.load(f's8/cid_raw_live_s{s}.npz') for s in seeds]; new = cut(np.mean([q['m'] for q in N], 0)); sd = cut(np.sqrt(np.mean([q['dp']**2 for q in N], 0))); mix = (v3 + new) / 2
days = lambda a: a.reshape(14, D, 24, *a.shape[2:])
def daily(e): z = days(e); k = np.isfinite(z).sum(2); return np.where(k >= 18, np.nanmean(z, 2), np.nan)
def test(x, lags):
    x = x - np.nanmean(x, -1, keepdims=True); q = 0; r = []
    for k in lags: p = x[..., k:] * x[..., :-k]; q = q + np.nansum(p, -1)**2 / np.nansum(p**2, -1); r.append(np.nansum(p, -1) / np.nansum(np.where(np.isfinite(p), x[..., k:]**2, np.nan), -1))
    return chi2.sf(q, len(lags)), np.array(r)
g = np.random.default_rng(1); w = g.standard_normal((4000, D)) * np.exp(.5 * np.sin(2 * np.pi * np.arange(D) / 365)); a = w.copy()
for t in range(1, D): a[:, t] += .15 * a[:, t - 1]
print(f'the test itself: rejects {100 * (test(w, range(2, 9))[0] < .05).mean():.1f} % of series without pattern (should be 5), {100 * (test(a, range(1, 8))[0] < .05).mean():.0f} % of series with an autocorrelation of 0.15')
arms = {'mean of the 7 models': y[..., None] - base, 'v3': y[..., None] - v3, 'new model': y[..., None] - new, 'average': y[..., None] - mix}; known = lambda l: range(l + 2, l + 9)
print('\nA. mean error of the day: cities of 14 that still show a pattern (5 %), and the autocorrelation at the first usable day / mean of the seven')
for name, e in arms.items():
    m = daily(e); row = []
    for l in range(3): p, r = test(m[..., l], known(l)); q, _ = test(m[..., l], range(1, 8)); row.append(f'day {l + 1}: {(p < .05).sum():2d} ({r[0].mean():+.2f} / {r.mean():+.2f}; ordinary lags {(q < .05).sum():2d})')
    print(f'   {name:22}', '  '.join(row))
print('B. the same hour on consecutive days: share of the 24 x 14 series with a pattern (should be 5 %)')
for name, e in arms.items(): z = days(e).transpose(0, 2, 3, 1); print(f'   {name:22}', '  '.join(f'day {l + 1}: {100 * (test(z[:, :, l], known(l))[0] < .05).mean():.0f} %' for l in range(3)))
print('C. inside the day, average, one day ahead: autocorrelation of the hourly error at 1, 2, 3, 6, 12, 24 h:', [round(float(test(arms['average'][..., 0], [k])[1].mean()), 2) for k in (1, 2, 3, 6, 12, 24)])
u = np.abs(arms['average']) / sd; m = daily(u); print('D. size of the error divided by the announced spread: cities with a pattern', '  '.join(f'day {l + 1}: {(test(m[..., l], known(l))[0] < .05).sum()} ({test(m[..., l], known(l))[1].mean():+.2f})' for l in range(3)))
def past_mean(x, l, n):   # mean of the last n known days, x is city x day (x hour)
    out = np.full(x.shape, np.nan)
    for d in range(l + 2 + n, D): z = x[:, d - l - 1 - n:d - l - 1]; out[:, d] = np.where(np.isfinite(z).sum(1) >= (n + 1) // 2, np.nanmean(z, 1), np.nan)
    return out
def slope(x, t, l, first=60):   # one number for all cities, fitted on the known past, renewed every day
    ok = np.isfinite(x) & np.isfinite(t); ax = tuple(i for i in range(x.ndim) if i != 1); sxy, sxx = (np.cumsum(np.where(ok, v, 0).sum(ax)) for v in (x * t, x * x)); b = np.zeros(D); b[first:] = (sxy / sxx)[np.arange(first, D) - l - 2]; return b
E = days(arms['average']); fixed = {k: np.full(E.shape, np.nan) for k in ('level', 'hour')}; S = np.full(E.shape, np.nan); slopes = {}
for l in range(3):
    e = E[..., l]; md = daily(arms['average'])[..., l]; x = past_mean(md, l, 7); b = slope(x, md, l); fixed['level'][..., l] = e - (b[None, :, None] * np.nan_to_num(x)[..., None]); xh = past_mean(e, l, 7); bh = slope(xh, e, l); fixed['hour'][..., l] = e - bh[None, :, None] * np.nan_to_num(xh)
    lu = np.log(m[..., l]); xs = past_mean(lu, l, 14); c0 = np.nanmean(lu[:, :60]); bs = slope(xs - c0, lu - c0, l); S[..., l] = np.exp(bs[None, :, None] * np.nan_to_num(xs - c0)[..., None]) * np.ones(24); slopes[l] = [round(float(v[-1]), 3) for v in (b, bh, bs)]
flat = lambda a: a.reshape(14, D * 24, 3); late = (np.arange(D * 24) >= 60 * 24)[None, :, None]; before = np.where(late, np.abs(arms['average']), np.nan)
print('E. what the pattern is worth, correction fitted on the past only, from April 2025 on. last slopes (level, same hour, size):', slopes)
for name, f in fixed.items(): r = A.ganho_t(before, np.where(late, np.abs(flat(f)), np.nan)); q = A.ganho_t(before, np.where(late, np.abs(flat(f)), np.nan), cid=range(4)); print(f"   {name:6} mean absolute error {r['ganho']:+.2f}% [{r['ic'][0]:+.2f}; {r['ic'][1]:+.2f}]  Brazil {q['ganho']:+.2f}% [{q['ic'][0]:+.2f}; {q['ic'][1]:+.2f}]"); A.registra(f's17_ljung_box_{name}', seeds=seeds, all=str(r), brazil=str(q))
h = 1.2816 * sd; iv = lambda w: np.where(late & np.isfinite(before), A.intervalo(y[..., None], mix - w, mix + w), np.nan); r = A.ganho_t(iv(h), iv(h * flat(S))); print(f"   size   interval score {r['ganho']:+.2f}% [{r['ic'][0]:+.2f}; {r['ic'][1]:+.2f}]"); A.registra('s17_ljung_box_size', seeds=seeds, all=str(r))
print('F. shape of the band, best constant shape chosen on the same data (an upper limit):', end=' ')
z = arms['average'] / sd; ok = np.isfinite(z); lo, hi = (np.nanquantile(z, q, axis=(0, 1)) for q in (.1, .9)); k = np.nanquantile(np.abs(z), .8, axis=(0, 1)); sc = lambda a, b: np.where(ok, A.intervalo(y[..., None], mix + a * sd, mix + b * sd), np.nan); s1, s2, s3 = sc(-1.2816, 1.2816), sc(-k, k), sc(lo, hi); print(f"width factor {A.ganho_t(s1, s2)['ganho']:+.2f}%, and unequal sides {A.ganho_t(s1, s3)['ganho']:+.2f}% (sides {lo.round(2)}, {hi.round(2)})")
print('G. a third model as good as the other two: RMSE of the average of three against the average of two, by correlation of its error with theirs')
for l in range(3):
    a, b = arms['v3'][..., l], arms['new model'][..., l]; ok = np.isfinite(a) & np.isfinite(b); r12 = np.corrcoef(a[ok], b[ok])[0, 1]; print(f'   day {l + 1}: v3 and new model {r12:.3f} |', '  '.join(f'{q:.2f}: {100 * (np.sqrt((3 + 2 * r12 + 4 * q) / 9 / ((1 + r12) / 2)) - 1):+.1f} %' for q in (.95, .92, .90, .85, .80)))

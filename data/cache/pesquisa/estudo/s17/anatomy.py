"""Where is the error that is left? Average of v3 and the new model (seed 1), 14 cities, year 2 of the exploration tier. Descriptive: nothing is fitted, nothing is chosen."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); import arnes as A, numpy as np
C = np.load('s5/cid_cru_temp_live.npz'); y = C['y']; names = list(C['nomes']); X = C['X']; n = y.shape[1]; start = A.hora(2025, 2, 1); v3 = np.load('base/v3_visto.npy'); new = np.load('s8/cid_raw_live_s1.npz')['m']; f = (v3 + new) / 2; e = y[..., None] - f; hour = np.arange(n); use = hour >= start
off = np.round(np.asarray(A.LON) / 15).astype(int); D = (n - start) // 24 - 1
E = np.stack([np.stack([e[c, start + 24 - off[c]:start + 24 - off[c] + 24 * (D - 1), l].reshape(-1, 24) for l in range(3)]) for c in range(14)])   # city, lead, day, solar hour
F = np.stack([np.stack([f[c, start + 24 - off[c]:start + 24 - off[c] + 24 * (D - 1), l].reshape(-1, 24) for l in range(3)]) for c in range(14)]); Y = E + F; full = np.isfinite(E).all(-1)
h = 2 * np.pi * np.arange(24) / 24; B = np.stack([np.ones(24), np.cos(h), np.sin(h), np.cos(2 * h), np.sin(2 * h)], 1); B /= np.linalg.norm(B, axis=0); part = lambda Z, k: ((Z @ B[:, k])**2).sum(-1)
print('1. squared error of a day split by shape (level / once a day / twice a day / hour to hour), %')
for l in range(3):
    Z = E[:, l][full[:, l]]; tot = (Z**2).sum(); s = [100 * part(Z, k).sum() / tot for k in ([0], [1, 2], [3, 4])]; print(f'   day {l + 1}: RMSE {np.sqrt((Z**2).mean()):.3f}  ' + '  '.join(f'{v:.0f}' for v in s) + f'  {100 - sum(s):.0f}')
print('2. is the error of the day still predictable from the station\'s last known days? correlation of daily means at the first allowed distance and the next ones')
for l in range(3):
    m = np.where(full[:, l], E[:, l].mean(-1), np.nan); r = []
    for k in range(l + 2, l + 6):
        a, b = m[:, k:], m[:, :-k]; ok = np.isfinite(a) & np.isfinite(b); r.append(np.corrcoef(a[ok], b[ok])[0, 1])
    print(f'   day {l + 1}: ' + ' '.join(f'{v:+.3f}' for v in r))
print('3. timing: MAE if somebody told us the best shift of the day (-3..+3 h), against the same freedom spent on a wrong day (control)')
def best(Yd, Fd):
    err = [np.abs(Yd[:, 3:21] - Fd[:, 3 + s:21 + s]).mean(-1) for s in range(-3, 4)]; return np.min(err, 0).mean(), err[3].mean()
rng = np.random.default_rng(0)
for l in range(3):
    b0, a0 = zip(*[best(Y[c, l][full[c, l]], F[c, l][full[c, l]]) for c in range(14)]); lev = [np.abs((Y[c, l] - F[c, l])[full[c, l]][:, 3:21] - np.median((Y[c, l] - F[c, l])[full[c, l]][:, 3:21], axis=1, keepdims=True)).mean() for c in range(14)]
    fake = []
    for c in range(14):
        ed = E[c, l][full[c, l]]; fd = F[c, l][full[c, l]]; p = rng.permutation(len(ed)); fake.append(best(fd + ed[p], fd))
    b1, a1 = zip(*fake); print(f'   day {l + 1}: as it is {np.mean(a0):.3f}  best shift {np.mean(b0):.3f} ({100 * (1 - np.mean(b0) / np.mean(a0)):.0f} % less; control {100 * (1 - np.mean(b1) / np.mean(a1)):.0f} %)  best level {np.mean(lev):.3f} ({100 * (1 - np.mean(lev) / np.mean(a0)):.0f} % less)')
print('4. tails: share of the total absolute error in the worst 1, 5, 10, 25 % of the hours; kurtosis; skewness')
for l in range(3):
    a = np.abs(e[:, use, l]); a = np.sort(a[np.isfinite(a)])[::-1]; z = e[:, use, l]; z = z[np.isfinite(z)]; z = z - z.mean(); print(f'   day {l + 1}: ' + ' '.join(f'{100 * a[:int(len(a) * q)].sum() / a.sum():.0f}' for q in (.01, .05, .1, .25)) + f'  kurtosis {(z**4).mean() / (z**2).mean()**2:.1f} skewness {(z**3).mean() / (z**2).mean()**1.5:+.2f}')
print('5. noise floor: whole-degree reports. MAE of a perfect forecast of the true value 0.25; jitter of the report against the mean of its two neighbours, MAE per city'); j = np.abs(y[:, 1:-1] - (y[:, :-2] + y[:, 2:]) / 2)[:, use[1:-1]]; print('  ', np.nanmean(j, 1).round(2), 'mean', np.nanmean(j).round(3))
print('6. error against the forecast change around the hour (mean of the seven models, lead of the forecast). Column "after" is not an input today'); base = C['an']
for l in range(3):
    b = base[..., l]; older = base[..., min(l + 1, 2)]; ch = {}
    for k in (1, 3, 6): ch[f'before {k} h'] = b - np.roll(b, k, 1); ch[f'after {k} h (older run)'] = np.roll(older, -k, 1) - older
    row = []
    for name, v in ch.items():
        ok = np.isfinite(v) & np.isfinite(e[..., l]) & use; row.append(f'{name} {np.corrcoef(v[ok], e[..., l][ok])[0, 1]:+.3f}')
    print(f'   day {l + 1}: ' + ' | '.join(row))
print('7. where: MAE by quarter of the spread between models, by rain forecast, by size of the 24 h change')
s = {k: X[..., names.index(k)] for k in ('std', 'dt24') if k in names}; print('   inputs:', names)
for name, v in s.items():
    q = np.nanquantile(np.abs(v[:, use]), [.25, .5, .75, .9]); g = np.digitize(np.abs(v), q); print(f'   {name}: ' + ' '.join(f'{np.nanmean(np.abs(e)[(g == i) & use[None, :, None]]):.2f}' for i in range(5)), '(quarters, last 10 % apart)')
print('8. both systems wrong together: correlation of the errors of v3 and of the new model', np.corrcoef(*[np.where(np.isfinite(e[..., 0]), y - m[..., 0], np.nan)[:, use][np.isfinite(e[..., 0])[:, use]] for m in (v3, new)])[0, 1].round(3))

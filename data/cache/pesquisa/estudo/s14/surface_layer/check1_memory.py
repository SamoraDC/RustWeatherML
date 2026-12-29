"""Check 1. Does the error left by the network with the nine plain history columns still remember its own past, and when?
Year 1 (Feb 2024 - Jan 2025), stations of regions never seen by the network, 0-6 h forecasts, station memory at least 24 h old."""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import common as C, fields, numpy as np
t0 = time.time(); r, sd, M, e, H, U, F, cell = C.leftovers('plain'); cpu = time.process_time(); print(f'{len(U)} stations, {M.sum()} rows, leftovers ready {time.time() - t0:.0f}s, processor {cpu:.0f}s', flush=True)
D = fields.load(U, ('S', 'N', 'P', 'u')); ix = np.arange(len(U)); S, N, P, W, se = (C.at(D[k], ix, H) for k in ('S', 'N', 'P', 'W', 'se')); lon = D['lon']; ok = M.copy(); ok[:, :28] = False
mae = lambda q: f'share of rows {100 * (ok & q).sum() / ok.sum():5.1f} %  MAE mean of models {np.abs(e)[ok & q].mean():.3f}  network {np.abs(r)[ok & q].mean():.3f}  bias left {r[ok & q].mean():+.3f}'
night = se < 0; print('all            ', mae(np.ones_like(M)))
for n, q in (('night clear calm', night & (N < .3) & (W < 2)), ('night clear windy', night & (N < .3) & (W >= 2)), ('night cloudy', night & (N >= .3)), ('day clear', ~night & (N < .3)), ('day cloudy', ~night & (N >= .3)), ('rain > 0.3 mm/h', P > .3), ('first 3 h after sunrise', (se > 0) & (C.at(np.roll(D['se'], 3, 1), ix, H) < 0)), ('first 3 h after sunset', (se < 0) & (C.at(np.roll(D['se'], 3, 1), ix, H) > 0))): print(f'{n:24}', mae(q))
# correlation of the leftover error with itself k hours earlier (rows 3 h apart)
R, Q = np.where(ok, r, 0).reshape(len(U), -1), ok.reshape(len(U), -1); m = (R.sum(1) / Q.sum(1))[:, None]; R = np.where(Q, R - m, 0); v = (R**2).sum() / Q.sum()
print('self-correlation of the leftover error, hours:', {3 * k: round(float((R[:, k:] * R[:, :-k]).sum() / (Q[:, k:] & Q[:, :-k]).sum() / v), 3) for k in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 56, 112)})
# daily projections on three gates and their correlation with themselves on later days; pairs split by the rain in between
rain = np.nan_to_num(D['P']).reshape(len(U), C.ND, 24).sum(2); cr = np.cumsum(rain, 1)
def project(x, g):
    w = np.where(ok, g, 0.); s = (w**2).sum(2); z = np.where(s > .3, (w * np.where(ok, x, 0)).sum(2) / np.maximum(s, 1e-9), np.nan); return z - np.nanmean(z, 1, keepdims=True), s
for name, g in (('sun (S/600)', S / 600), ('clear night', night * (1 - N)), ('all hours', np.ones_like(S) * .5)):
    for label, x in (('raw error', e), ('leftover', r)):
        z, s = project(x, g); part = np.nansum(z**2 * s) / (np.where(ok, x, 0)**2).sum(); out = {}
        for k in (1, 2, 3, 4, 5, 7, 14, 30):
            a, b = z[:, :-k], z[:, k:]; q = np.isfinite(a) & np.isfinite(b); out[k] = round(float((a[q] * b[q]).sum() / np.sqrt((a[q]**2).sum() * (b[q]**2).sum())), 3)
        extra = ''
        if label == 'leftover':
            wet, dry = [], []
            for k in (2, 3, 4, 5):
                a, b = z[:, :-k], z[:, k:]; between = cr[:, k:] - cr[:, :-k]; q = np.isfinite(a) & np.isfinite(b); co = lambda q: (a[q] * b[q]).sum() / np.sqrt((a[q]**2).sum() * (b[q]**2).sum()); wet.append(co(q & (between >= 15))); dry.append(co(q & (between <= 1)))
            extra = f'  lags 2-5: after 15 mm or more {np.mean(wet):.3f}, at most 1 mm {np.mean(dry):.3f}'
        print(f'{name:12} {label:10} share of the variance {100 * part:4.1f} %  day-to-day correlation by lag {out}{extra}', flush=True)
print(f'total {time.time() - t0:.0f}s, processor {time.process_time():.0f}s')

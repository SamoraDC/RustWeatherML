"""City bed: are the inputs rebuilt from the downloads the studied ones? Then the clean reference."""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cities import *
t = time.time(); D = load(); S = Models(); C = np.load('s5/cid_cru_temp_plain.npz'); assert list(C['nomes']) == S.names
for l in range(3): X, m = S.inputs(D, l); X0 = C['X'][:, :, l]; sd = np.nanstd(X0.reshape(-1, X0.shape[-1]), 0) + 1e-6; same = (np.isnan(X) == np.isnan(X0)).all(); d = np.nanmax((np.abs(X - X0) / sd).reshape(-1, X0.shape[-1]), 0); print(f'day {l + 1}: missing pattern equal {bool(same)}, largest difference {np.nanmax(d):.1e} standard deviations ({S.names[int(np.nanargmax(d))]}), base {np.nanmax(np.abs(m - C["an"][:, :, l])):.1e} C; {time.time() - t:.0f}s', flush=True); S.clean[l] = (X.copy(), m.copy())
R = S.run(D, first=DAYS - 1); y = D['y'][:, YEAR2:]; np.savez_compressed(f'{CACHE}/city_clean.npz', y=y, **R); mae = lambda a, c=slice(None), h=slice(None): np.nanmean(np.abs(y[c][:, h, None] - R[a][c][:, h]), (0, 1)).round(4)
for a in ('base', 'v3', 'new', 'blend'): print(f'{a:6} MAE days 1-3 {mae(a)} Brazil {mae(a, slice(0, 4))} | first four months {mae(a, h=slice(0, 2880))}')
loss = lambda a: np.abs(y[..., None] - R[a])
for a, b in (('v3', 'new'), ('v3', 'blend')):
    for h, lab in ((slice(None), 'year'), (slice(0, 2880), 'months 1-4'), (slice(2880, 5808), 'months 5-8'), (slice(5808, None), 'months 9-12')): r = A.ganho_t(loss(a)[:, h], loss(b)[:, h]); print(f'{b} against {a}, {lab}: {r["ganho"]:+.2f} % {r["ic"]}')
import glob
if os.path.exists('s8/cid_raw_plain_s1.npz'): q = np.load('s8/cid_raw_plain_s1.npz')['m'][:, 8784:11664]; print('saved forecasts of the first block reproduced, max difference', np.nanmax(np.abs(q - R['new'][:, :2880])))
print(f'{time.time() - t:.0f}s')

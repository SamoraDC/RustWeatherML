"""Is my row-by-row feature code the same as the study's? Pool (10 stations, one lead) and cities (three leads)."""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
import fast
def compare(a, b, what):
    na, nbb = np.isnan(a), np.isnan(b); s = np.nanstd(b.reshape(-1, 50), 0) + 1e-6; d = np.nanmax((np.abs(a - b) / s).reshape(-1, 50), 0); print(f'{what}: missing pattern equal {bool((na == nbb).all())}, largest difference in standard deviations {np.nanmax(d):.2e} ({NAMES[int(np.nanargmax(d))]})')
    if not (na == nbb).all(): j = np.flatnonzero((na != nbb).reshape(-1, 50).any(0)); print('   pattern differs in', [(NAMES[i], int((na != nbb).reshape(-1, 50)[:, i].sum())) for i in j])
J, U, F, cell, phase = pool_stations(); b = Pool(U[F[1][1][::7][:10]], J, phase); rows = b.pick.reshape(10, -1); t = time.time(); X, m, y = raw_features(b.Z, b.lat, b.lon, b.O); t1 = time.time() - t; fast.features(b.Z, b.O[:, :, 0], b.lat, b.lon, rows[:, :9]); t = time.time(); Xf, mf = fast.features(b.Z, b.O[:, :, 0], b.lat, b.lon, rows); t2 = time.time() - t
compare(Xf, np.stack([X[i][rows[i]] for i in range(10)]), 'pool'); print('base max diff', np.nanmax(np.abs(mf - np.stack([m[i][rows[i]] for i in range(10)]))), f'time study {t1:.2f}s mine {t2:.2f}s')
C = np.load('s5/cid_cru_temp.npz')
for l in range(3): Z, O = M2.cidades(l); rows = np.tile(np.arange(HOURS), (14, 1)); Xf, mf = fast.features(Z, O[..., 0], A.LAT, A.LON, rows, 24 * (l + 1)); compare(Xf, C['X'][:, :, l], f'cities day {l + 1}')

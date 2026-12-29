"""Does my pipeline (raw arrays -> crua.py features -> scaling -> network -> memory) give back the saved forecasts? 10 stations of folds 0 and 3."""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
t = time.time(); sc = scaling(); print('scaling', f'{time.time() - t:.0f}s', 'unit', sc[2], 'dead', [n for n, a in zip(NAMES, sc[0]) if not np.isfinite(a)])
J, U, F, cell, phase = pool_stations(); print('stations', len(U), 'folds', [(len(a), len(b)) for a, b in F])
z = np.load('s8/p_cru_temp_longo_s1.npz'); zb = np.load('s8/p_cru_temp_base_s1.npz'); P, Pb, Ys, Ms = z['P'], zb['P'], z['Y'], z['M']
for k in (0, 3):
    te = F[k][1]; pos = te[np.linspace(0, len(te) - 1, 10).astype(int)]; b = Pool(U[pos], J, phase); t = time.time(); X, m, y = raw_features(b.Z, b.lat, b.lon, b.O); t1 = time.time() - t
    r = y - m; h = np.arange(HOURS); r[:, h < 14 * 24] = np.nan; Xs, rs = b.slots(X), b.slots(r); Mk = np.isfinite(rs).astype(np.float32); Y = np.nan_to_num(rs / sc[2]).astype(np.float32); Zs = scale(Xs, sc) * (Mk[..., None] > 0)
    for name, ref, lab in (('longo', P, 'longo'), ('base', Pb, 'base')):
        t = time.time(); u, s = forward(network(f's8/m_cru_temp_{lab}_s1_k{k}.pt'), Zs, Y, Mk); ok = Ms[pos]; du = np.abs(u[:, DAY2:] - ref[pos][..., 0])[ok]; ds = np.abs(s[:, DAY2:] - ref[pos][..., 1])[ok]
        print(f'fold {k} {name}: rows {ok.sum()} same mask {bool((ok == (Mk[:, DAY2:] > 0)).all())} | mean diff max {du.max() * sc[2]:.5f} C, mean {du.mean() * sc[2]:.6f} C | spread diff max {ds.max() * sc[2]:.5f} C | MAE base {np.abs(rs[:, DAY2:][ok]).mean():.4f} MA {np.abs(rs[:, DAY2:][ok] - u[:, DAY2:][ok] * sc[2]).mean():.4f} | features {t1:.0f}s forward {time.time() - t:.0f}s')

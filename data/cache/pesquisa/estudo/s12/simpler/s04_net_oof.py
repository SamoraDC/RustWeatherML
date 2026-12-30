"""Cross-fitted forecasts and spreads of the no-memory network: every station is predicted by the network that never saw its region, all days."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib import *; from net import Net
m = meta('filt'); Z = arr('Z', 'filt', True); f = np.full((541, 731, 8), np.nan, np.float32); s = f.copy()
for k, (tr, te) in enumerate(m['folds']):
    n = Net('filt', 'sem_aprendiz', k)
    for i in range(0, len(te), 40): _, a, _, b = n.body(np.asarray(Z[te[i:i + 40]])); f[te[i:i + 40]] = a; s[te[i:i + 40]] = b
np.savez(f'{OUT}/net_nomem_oof.npz', f=f, s=s); Y, M = arr('Y', 'filt') / m['ey'], arr('M', 'filt'); r = np.where(M, Y - f, np.nan)
for a, b, n in ((14, LIM, 'year 1 (unseen regions)'), (DAY2, 731, 'year 2 (unseen regions)')): print(n, 'MAE', np.nanmean(np.abs(r[:, a:b])) * m['ey'], 'mean (r/s)^2', np.nanmean((r / s)[:, a:b] ** 2))

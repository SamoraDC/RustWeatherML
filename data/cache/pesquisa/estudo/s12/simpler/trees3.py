"""(c) L1 trees with per-station memory features, raw table, same rows and folds. usage: trees3.py folds set seed [keep one row in n] [trees] [lr]
 set reg : 50 raw inputs + faded mean past error in 7 weather regimes; target = observation - plain mean of the models
 set mem : 50 raw inputs + online ridge forecasts, leverage, number of past rows, what the ridge missed by regime and in similar weather; target = observation - memory forecast, where memory forecast = plain mean + (r60 + r365)/2 + sim"""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib import *; import lightgbm as lgb, memfeat2 as Mf
fo, fs, seed = [int(c) for c in sys.argv[1]], sys.argv[2], int(sys.argv[3]); keep = int(sys.argv[4]) if len(sys.argv) > 4 else 1; nt = int(sys.argv[5]) if len(sys.argv) > 5 else 500; lr = float(sys.argv[6]) if len(sys.argv) > 6 else .05; W = Mf.NAMES.index
m = meta('raw'); X = np.load(f'{A.R}/linhas_pool/cru_temp_p3/X.npy', mmap_mode='r'); r = np.load(f'{C}/rows_raw.npz'); i, d, q, h, y = r['i'], r['d'], r['q'], r['h'], r['y']; E = np.load(f'{C}/memfeat2_raw.npy', mmap_mode='r'); YD = arr('Y', 'raw')
def get(j):
    e = E[i[j], d[j], q[j]]; b = .5 * e[:, 0] + .5 * e[:, 1] + e[:, W('sim')] if fs == 'mem' else np.zeros(len(j), np.float32)
    x = np.concatenate([e[:, :1], e[:, 1:2] - e[:, :1], e[:, 2:4], e[:, 11:20]], 1) if fs == 'mem' else e[:, 3:11]; return np.concatenate([np.asarray(X[j]), x], 1), b
for k in fo:
    t = time.time(); tr, te = (np.isin(np.arange(541), a) for a in m['folds'][k]); j = np.flatnonzero((h < LIM * 24) & (d >= 30) & tr[i]); j = j[(d[j] + i[j]) % keep == 0] if keep > 1 else j; x, b = get(j)
    with A.vaga(): t1 = time.time(); c0 = time.process_time(); f = lgb.train({**A.GBDT, 'objective': 'regression_l1', 'seed': seed, 'num_threads': int(os.environ.get('FIOS', 2)), 'learning_rate': lr}, lgb.Dataset(x, y[j] - b, free_raw_data=True), nt); c1 = time.process_time() - c0
    del x; g = np.flatnonzero(te[i]); x, b = get(g); P = b + f.predict(x, num_threads=2); D = np.full((541, 731, 8), np.nan, np.float32); D[i[g], d[g], q[g]] = P; s = np.flatnonzero(te); name = f'tree3_{fs}_{k}_s{seed}_r{keep}_{nt}_{lr}'; np.savez(f'{OUT}/{name}.npz', st=s, P=D[s]); f.save_model(f'{OUT}/{name}.txt')
    e = np.abs(YD[s] - D[s])[:, DAY2:]; print(f'{name}: rows {len(j)}, waited {t1 - t:.0f}s, fit {c1:.0f} CPU s, total {time.time() - t:.0f}s | year-2 MAE rows {np.nanmean(e):.4f} stations {np.nanmean(np.nanmean(e, (1, 2))):.4f}', flush=True)

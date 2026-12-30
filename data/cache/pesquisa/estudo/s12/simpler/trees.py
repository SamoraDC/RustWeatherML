"""Boosted trees on the raw or filter table, same rows, folds and settings as s8/arvores_tab.py, but forecasts are kept for ALL days (a per-station ridge needs the residuals of year 1) and models are saved.
usage: trees.py raw|filt k[,k2] seed objective trees [name=value ...]     k = outer fold; k,j = both folds left out (inner models for cross-fitting: scored on fold j for outer fold k and the reverse)"""
import os, sys, time, ast; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib import *; import lightgbm as lgb
tag, ks, seed, obj, nt = sys.argv[1], [int(x) for x in sys.argv[2].split(',')], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]); par = {a.split('=')[0]: ast.literal_eval(a.split('=')[1]) for a in sys.argv[6:]}
t = time.time(); m = meta(tag); d = f"{A.R}/linhas_pool/" + ('cru_temp_p3' if tag == 'raw' else 'explora_pool_temp_p3') + '/'; X = np.load(d + 'X.npy', mmap_mode='r'); r = np.load(f'{C}/rows_{tag}.npz'); i, h, y = r['i'], r['h'], r['y']
tr = np.ones(541, bool); te = np.zeros(541, bool)
for k in ks: a = np.zeros(541, bool); a[m['folds'][k][0]] = True; tr &= a; te[m['folds'][k][1]] = True
j = np.flatnonzero((h < LIM * 24) & tr[i]); p = {**A.GBDT, 'objective': obj, 'seed': seed, 'num_threads': int(os.environ.get('FIOS', 2)), **par}
with A.vaga(): t1 = time.time(); f = lgb.train(p, lgb.Dataset(np.asarray(X[j]), y[j], free_raw_data=True), nt); t2 = time.time()
q = np.flatnonzero(te[i]); P = f.predict(np.asarray(X[q]), num_threads=p['num_threads']).astype(np.float32); D = np.full((541, 731, 8), np.nan, np.float32); D[i[q], r['d'][q], r['q'][q]] = P
name = f"tree_{tag}_{'-'.join(map(str, ks))}_s{seed}_{ {'regression_l1': 'l1', 'regression': 'l2'}.get(obj, obj)}_{nt}" + ''.join(f'_{a}{b}' for a, b in par.items()); s = np.flatnonzero(te); np.savez(f'{OUT}/{name}.npz', st=s, P=D[s]); f.save_model(f'{OUT}/{name}.txt')
O, M, _, _ = obs2(); e = np.abs(arr('Y', tag)[s][:, DAY2:] - D[s][:, DAY2:]); print(f"{name}: train rows {len(j)} stations {int(tr.sum())}, wait {t1 - t:.0f}s, fit {t2 - t1:.0f}s, total {time.time() - t:.0f}s | year-2 MAE on left-out stations {np.nanmean(e):.4f}", flush=True)

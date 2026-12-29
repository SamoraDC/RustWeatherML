"""Comparator for the stresses: boosted trees on absolute error, same raw table, same folds, same training period as the raw networks (every 3rd row). usage: p03_trees.py folds"""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
import lightgbm as lgb
J, U, F, cell, phase = pool_stations(); y, s, h = (np.load(RAW + k + '.npy') for k in 'ysh'); X = np.load(RAW + 'X.npy', mmap_mode='r'); pos = np.searchsorted(U, s)
for k in map(int, sys.argv[1]):
    f = f'{CACHE}/trees_raw_k{k}.txt'
    if os.path.exists(f): continue
    t = time.time(); a = np.zeros(len(U), bool); a[F[k][0]] = True; i = np.flatnonzero((h < D.LIM * 24) & a[pos])[k % 3::3]
    p = {**A.GBDT, 'objective': 'regression_l1', 'seed': 1}
    with A.vaga(): t1 = time.time(); m = lgb.train(p, lgb.Dataset(np.asarray(X[i]), y[i], feature_name=NAMES, free_raw_data=True), 500)
    m.save_model(f); b = np.zeros(len(U), bool); b[F[k][1]] = True; j = np.flatnonzero((h >= YEAR2) & b[pos])[::7]; q = m.predict(np.asarray(X[j]), num_threads=2)
    print(f'fold {k}: {len(i)} rows, waited {t1 - t:.0f}s, trained {time.time() - t1:.0f}s | held-out MAE base {np.abs(y[j]).mean():.4f} trees {np.abs(y[j] - q).mean():.4f} ({100 * (1 - np.abs(y[j] - q).mean() / np.abs(y[j]).mean()):.2f}%)', flush=True)

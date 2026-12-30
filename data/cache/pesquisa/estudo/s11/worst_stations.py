"""Which stations make the wind comparison noisy? Mean absolute error per station of trees (absolute error) and new model, worst losses first. usage: worst_stations.py var ..."""
import json, os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); import arnes as A, numpy as np
J = json.load(open(f'{A.R}/explora_pool/pool.json'))
for var in sys.argv[1:]:
    z = np.load(f's8/p_{var}_base_s1.npz'); Y, M, U = z['Y'], z['M'], z['U']; new = z['P'][..., 0] * float(z['ey']); old = np.load(f's8/arvl1_{var}_s1.npy'); ok = M & np.isfinite(new) & np.isfinite(old); e = lambda p: np.where(ok, np.abs(Y - p), np.nan)
    a, b, f = (np.nanmean(q.reshape(len(U), -1), 1) for q in (e(old), e(new), e(0. * new))); g = 100 * (1 - b / a); o = np.argsort(np.nan_to_num(g, nan=99)); print(f'{var}: median gain {np.nanmedian(g):+.2f}%, mean of station gains {np.nanmean(g):+.2f}%, trimmed 1 % {np.nanmean(np.sort(g)[6:-6]):+.2f}%')
    for i in o[:6]: print(f"  {J['nomes'][U[i]]:14} {J['rede'][U[i]]:8} rows {ok[i].sum():5d} filter {f[i]:7.3f} trees {a[i]:7.3f} new {b[i]:7.3f} gain {g[i]:+8.1f}% largest correction {np.nanmax(np.abs(np.where(ok[i], new[i], np.nan))):8.2f} largest error {np.nanmax(np.abs(np.where(ok[i], Y[i], np.nan))):8.2f}")

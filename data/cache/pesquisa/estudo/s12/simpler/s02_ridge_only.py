"""The oldest tool alone: one online ridge per station on (constant + standardised raw inputs), no global model at all. Target: observation minus the plain mean of the models.
Forgetting and shrinkage chosen per fold on the TRAINING stations in year 1 (days 60..357)."""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib import *; import ridge as Rg, itertools
t = time.time(); m = meta('raw'); ey = m['ey']; Z = arr('Z', 'raw', True); Y = arr('Y', 'raw') / ey; M = arr('M', 'raw'); N = m['names']; W = M.astype(np.float32)
feat = lambda st: (lambda j: np.concatenate([np.ones((*Z.shape[1:3], 1), np.float32)[None].repeat(len(j), 0), np.asarray(Z[j])], -1))(st)
sub = np.arange(0, 541, 4); G = [(a, b) for a in (1., 10.) for b in (10., 30., 100., 300.)]; lam = np.array([[a] + [b] * len(N) for a, b in G]); res = {}
for half in (60., 180., 365.):
    P = np.concatenate([Rg.online(feat(sub[i:i + 34]), Y[sub[i:i + 34]][:, :LIM], W[sub[i:i + 34]][:, :LIM], lam, half) if False else Rg._run(np.ascontiguousarray(feat(sub[i:i + 34])[:, :LIM]), Y[sub[i:i + 34]][:, :LIM].astype(np.float32), W[sub[i:i + 34]][:, :LIM], lam, .5 ** (1 / half), 2, 60, False)[0] for i in range(0, len(sub), 34)], 1)
    e = np.where(M[sub][:, 60:LIM], np.abs(Y[sub][:, 60:LIM] - P[:, :, 60:]), 0).sum((2, 3)) / M[sub][:, 60:LIM].sum((1, 2)) * ey   # [setting, station]
    for q, g in enumerate(G): res[(half, *g)] = e[q]
    print('half', half, {g: round(float(np.nanmean(e[q])), 4) for q, g in enumerate(G)}, f'{time.time() - t:.0f}s', flush=True)
pick = {}
for k, (tr, te) in enumerate(m['folds']): a = np.isin(sub, tr); pick[k] = min(res, key=lambda g: np.nanmean(res[g][a]))
print('chosen (half-life, prior precision of the constant, of the inputs):', pick); np.save(f'{OUT}/pick_ridge_only.npy', pick)

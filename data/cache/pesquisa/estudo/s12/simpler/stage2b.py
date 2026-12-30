"""Second stage of every simple recipe in this audit: an online ridge per station on the residual of a global model. One tuning pass for all folds.
resid[s] always comes from the global model that never saw the region of s (cross-fitting over the five regional folds). For outer fold k, forgetting and shrinkage minimise the MAE over the stations of the OTHER folds
(outside the 150 km buffer of fold k) in year 1 only, days 60..357. Scored on fold k in year 2."""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib import *; import ridge as Rg
def linear(tag, cols=None, extra=None):
    Z = arr('Z', tag, True)
    def f(j): z = np.asarray(Z[j]); z = z if cols is None else z[..., cols]; return np.concatenate([np.ones((*z.shape[:3], 1), np.float32), z] + ([extra(j)] if extra is not None else []), -1)
    return f
def diag(resid, sc, folds, F, lams, halves, step=4, clip=None, verbose=True, final=True, shift=0):
    """lams = list of (precision of the constant, of the other inputs) or full vectors; weights 1/sc^2 (sc=1: none). clip: residuals fed to the memory are cut at +-clip (the score never is). Returns correction, leverage, picks, table of tuning scores"""
    t = time.time(); M = np.isfinite(resid); W = np.where(M, 1 / np.broadcast_to(sc, resid.shape) ** 2, 0).astype(np.float32); R = np.nan_to_num(resid).astype(np.float32); R = np.clip(R, -clip, clip) if clip else R; sub = np.arange(shift, len(R), step); p = F(sub[:1]).shape[-1]; L = np.array([l if len(l) == p else [l[0]] + [l[1]] * (p - 1) for l in lams], float); E = {}; q0 = M[sub][:, 60:LIM].sum((1, 2))
    for h in halves:
        P = Rg.online(lambda j: F(sub[j])[:, :LIM], R[sub][:, :LIM], W[sub][:, :LIM], L, h, start=60); P = P[None] if len(L) == 1 else P; e = np.where(M[sub][:, 60:LIM], np.abs(resid[sub][:, 60:LIM] - P[:, :, 60:]), 0).sum((2, 3)) / np.maximum(q0, 1)
        for i in range(len(L)): E[h, i] = np.where(q0 > 500, e[i], np.nan)
        if verbose: print(f'   half-life {h:.0f} d:', {tuple(np.round(L[i][:2], 1).tolist()): round(float(np.nanmean(E[h, i])), 4) for i in range(len(L))}, f'{time.time() - t:.0f}s', flush=True)
    zero = np.where(M[sub][:, 60:LIM], np.abs(resid[sub][:, 60:LIM]), 0).sum((1, 2)) / np.maximum(q0, 1); picks = {k: min(E, key=lambda g: np.nanmean(E[g][np.isin(sub, tr)])) for k, (tr, te) in enumerate(folds)}
    if verbose: print('   before', round(float(np.nanmean(zero)), 4), 'choices', {k: (h, *np.round(L[i][:2], 1).tolist()) for k, (h, i) in picks.items()})
    if not final: return None, None, picks, E
    U = np.full(resid.shape, np.nan, np.float32); V = U.copy()
    for g in set(picks.values()): st = np.concatenate([folds[k][1] for k in picks if picks[k] == g]); u, v = Rg.online(lambda j: F(st[j]), R[st], W[st], L[g[1]], g[0], lev=True); U[st] = u; V[st] = v
    if verbose: print(f'   {time.time() - t:.0f}s', flush=True)
    return U, V, picks, E

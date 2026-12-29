"""Second stage used everywhere in this audit: an online ridge per station on the residual of any global model.
Cross-fitting: resid[s] comes from the global model that never saw the region of s. For outer fold k, forgetting, noise scale and prior are chosen on the stations of the other folds (outside the 150 km buffer), year 1 only (days 60..357); scored on fold k, year 2."""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib import *; import ridge as Rg
def feats_linear(tag, extra=None, cols=None):
    """constant + standardised inputs [+ extra array(station, day, slot, e)]"""
    Z = arr('Z', tag, True); cols = slice(None) if cols is None else cols
    def f(j): L = [np.ones((len(j), *Z.shape[1:3], 1), np.float32), np.asarray(Z[j])[..., cols]] + ([extra(j)] if extra is not None else []); return np.concatenate(L, -1)
    return f
def tune_and_run(resid, sc, folds, feat, mode='diag', kappas=(.05, .1, .2, .4), halves=(60., 120., 270.), lams=((1., 1.), (1., 3.), (3., 3.), (1., 10.), (10., 10.)), step=4, which=range(5), em_step=1, verbose=True, em_it=40):
    """resid [st, day, slot] cross-fitted residual in units of ey (NaN = missing); sc = expected error size (weights 1/sc^2). feat(k) -> function(stations) -> features.
    mode 'diag': prior variances 1/lam[0] for the constant and 1/lam[1] for the rest; mode 'eb': full covariance by EM on the training stations. Returns the correction [st, day, slot] and the choices."""
    t = time.time(); M = np.isfinite(resid); W0 = np.where(M, 1 / sc ** 2, 0).astype(np.float32); R = np.nan_to_num(resid).astype(np.float32); U = np.full(resid.shape, np.nan, np.float32); V = np.full(resid.shape, np.nan, np.float32); picks = {}
    for k in which:
        tr, te = folds[k]; fk = feat(k); sub = tr[::step]; best = None; S1 = {}
        def mae(p): e = np.where(M[sub][:, 60:LIM], np.abs(resid[sub][:, 60:LIM] - p[:, 60:]), 0).sum((1, 2)); return float(np.nanmean(e / np.maximum(M[sub][:, 60:LIM].sum((1, 2)), 1)))
        zero = mae(np.zeros((len(sub), LIM, 8), np.float32))
        if mode == 'eb': G, c, n, rr = Rg.stats(lambda j: fk(tr[::em_step][j])[:, :LIM], R[tr[::em_step]][:, :LIM], W0[tr[::em_step]][:, :LIM], 14, LIM); S0 = None
        for ka in kappas:
            if mode == 'eb':
                S0 = Rg.eb(G, c, ka, it=em_it, S0=S0); T = np.linalg.cholesky(S0 + 1e-9 * np.eye(len(S0))).astype(np.float32); S1[ka] = T; Fs = lambda j, T=T: fk(sub[j])[:, :LIM] @ T; L = np.ones((1, len(T)))
            else: p = fk(sub[:1]).shape[-1]; Fs = lambda j: fk(sub[j])[:, :LIM]; L = np.array([[a] + [b] * (p - 1) for a, b in lams])
            for h in halves:
                P = Rg.online(Fs, R[sub][:, :LIM], ka * W0[sub][:, :LIM], L, h, start=60); P = P[None] if len(L) == 1 else P
                for q in range(len(L)):
                    v = mae(P[q])
                    if best is None or v < best[0]: best = (v, ka, h, q)
        v, ka, h, q = best; Ft = (lambda j, T=S1.get(ka): fk(te[j]) @ T) if mode == 'eb' else (lambda j: fk(te[j])); p, lv = Rg.online(Ft, R[te], ka * W0[te], L[q], h, lev=True); U[te] = p; V[te] = lv; picks[k] = dict(kappa=ka, half=h, lam=tuple(L[q][:2]) if mode != 'eb' else 'EB', tune_mae_before=round(zero, 4), tune_mae_after=round(v, 4))
        if verbose: print('  fold', k, picks[k], f'{time.time() - t:.0f}s', flush=True)
    return U, V, picks

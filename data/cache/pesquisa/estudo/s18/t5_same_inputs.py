"""H-T5: could ANY smooth model on the same inputs still win? If the final error u still depended on the inputs z, then one of the arrays E[u H1(z)], E[u H2(z)], E[u H3(z)] (Hermite polynomials, i.e. mean slope, curvature and third derivative of what is missing) would not be zero,
and its leading directions would be the hidden units of the missing part (method of moments for networks). Directions and coefficients come from 4/5 of the 8-degree cells and are scored on the cells left out."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
rng = np.random.default_rng(18); p = pool(2); ns, D = p['e'].shape[:2]; f = folds(p['cell']); X = columns(ALL, 2); u = np.clip(p['e'] / p['s'], -4, 4); sm = X[::5, ::3].reshape(-1, X.shape[-1])
from scipy.special import ndtri
for j in range(X.shape[-1]):   # each input to a normal law by its ranks
    q = np.sort(sm[:, j][np.isfinite(sm[:, j])]); x = X[..., j]; r = np.searchsorted(q, x) / len(q); X[..., j] = np.where(np.isfinite(x), ndtri(np.clip(r, .002, .998)), 0)
s0 = X[::5, ::3].reshape(-1, X.shape[-1]).astype(np.float64); m = s0.mean(0); w, V = np.linalg.eigh(np.cov(s0.T)); k = w > .02; R = (V[:, k] / np.sqrt(w[k])).astype(np.float32); ok = np.isfinite(u); s, d, q = np.nonzero(ok); y = u[ok].astype(np.float32); Z = ((X[ok] - m.astype(np.float32)) @ R); Z = np.clip(Z, -5, 5); del X, s0; K = Z.shape[1]; print(len(y), 'rows,', K, 'whitened inputs', clock(), flush=True)
day = d // 1
def moments(i):
    z, v = Z[i], y[i] - y[i].mean(); n = len(v); M1 = z.T @ v / n; M2 = z.T @ (z * v[:, None]) / n; return M1, (M2 + M2.T) / 2
def third(i, M1, r, starts=6, it=12):   # leading directions of the symmetric K x K x K array, never written out
    z, v = Z[i], y[i] - y[i].mean(); n = len(v); out = []
    for t in range(r):
        best = (0, None)
        for c in range(starts):
            a = rng.standard_normal(K).astype(np.float32); a /= np.linalg.norm(a)
            for _ in range(it): g = z @ a; b = z.T @ (v * g * g) / n - M1 - 2 * (M1 @ a) * a; b = b - sum(l * (h @ a)**2 * h for l, h in out); a = b / np.linalg.norm(b)
            g = z @ a; l = float((v * g**3).mean() - 3 * (M1 @ a)) - sum(l * (h @ a)**3 for l, h in out)
            if abs(l) > abs(best[0]): best = (l, a)
        out.append(best)
    return out
def design(z, E2, E3): return np.concatenate([np.ones((len(z), 1), np.float32), z, (z @ E2)**2 - 1, (z @ E3)**3 - 3 * (z @ E3)], 1)
def run(name, train_mask, score_mask, orders=(1, 2, 3)):
    P = {o: np.zeros(len(y), np.float32) for o in orders}; top = []
    for c in range(5):
        i = np.flatnonzero(train_mask & (f[s] != c)); j = np.flatnonzero(score_mask & (f[s] == c)); M1, M2 = moments(i); l, V = np.linalg.eigh(M2); o = np.argsort(-abs(l))[:8]; E2 = V[:, o].astype(np.float32); T = third(rng.choice(i, min(len(i), 250000), replace=False), M1, 4); E3 = np.stack([a for _, a in T], 1); top.append((np.linalg.norm(M1), abs(l[o[0]]), abs(T[0][0]))); G = design(Z[i], E2, E3).astype(np.float32); S = G.T @ G; b = G.T @ y[i]; g = design(Z[j], E2, E3)
        for o_, n in ((1, 1 + K), (2, 1 + K + 8), (3, 1 + K + 12)):
            if o_ in orders: B = np.linalg.solve(S[:n, :n] + 300 * np.eye(n), b[:n]); P[o_][j] = g[:, :n] @ B
    e, sd = p['e'], p['s']; res = {}
    for o in orders:
        h = np.zeros(e.shape, np.float32); h[ok] = P[o]; keep = np.zeros(e.shape, bool); keep[ok] = score_mask; r = gain_pool(abs(e), abs(e - sd * h), p['cell'], keep); show(f'H-T5 {name}, order up to {o}', r); note(f'H-T5_{name}_order{o}', r)
    return np.mean(top, 0)
al = np.ones(len(y), bool); t = run('other regions, same year (generous)', al, al); early = day < 243; run('other regions, earlier months only (honest)', early, ~early)
mo = month(366, D); key = {}; zs = np.zeros((ns, D, 8), np.int64) - 1; zs[ok] = np.arange(len(y)); per = zs.copy()
for i in range(ns):
    for a in np.unique(mo): j = np.flatnonzero(mo == a); per[i, j] = zs[i, rng.permutation(j)]
src = per[ok]; Z = Z[np.where(src >= 0, src, np.arange(len(y)))]; q0 = run('placebo, inputs of another day', al, al, (3,)); print('size of the arrays (slope, largest curvature, largest third-order): real', t.round(3), 'placebo', q0.round(3), clock())

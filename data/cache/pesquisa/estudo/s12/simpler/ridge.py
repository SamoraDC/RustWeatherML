"""Per-station online ridge in closed form. On day D the memory holds days <= D - delay (delay 2, the rule of the model under attack). Weights fade by g per day.
Prior: coefficients ~ N(0, diag(1/lam)), or any covariance if the features were rotated first."""
import numpy as np, numba as nb
@nb.njit(parallel=True, fastmath=True, cache=True)
def _run(F, R, W, lam, g, delay, start, lev):
    """F[s,d,h,p], R[s,d,h] target, W[s,d,h] weight (0 = no observation), lam[q,p]. Returns forecast [q,s,d,h] and leverage x'(S+lam)^-1 x of setting 0."""
    S, D, H, p = F.shape; nq = lam.shape[0]; P = np.zeros((nq, S, D, H), np.float32); V = np.zeros((S if lev else 1, D if lev else 1, H), np.float32)
    for s in nb.prange(S):
        G = np.zeros((p, p)); b = np.zeros(p); L = np.zeros((p, p)); c = np.zeros(p); x = np.zeros(p)
        for d in range(D):
            for i in range(p):
                b[i] *= g
                for j in range(i + 1): G[i, j] *= g
            e = d - delay
            if e >= 0:
                for h in range(H):
                    w = W[s, e, h]
                    if w <= 0: continue
                    for i in range(p): x[i] = F[s, e, h, i]
                    for i in range(p):
                        wi = w * x[i]; b[i] += wi * R[s, e, h]
                        for j in range(i + 1): G[i, j] += wi * x[j]
            if d < start: continue
            for q in range(nq):
                for i in range(p):
                    for j in range(i + 1):
                        t = G[i, j]
                        if i == j: t += lam[q, i]
                        for k in range(j): t -= L[i, k] * L[j, k]
                        L[i, j] = np.sqrt(t) if i == j else t / L[j, j]
                for i in range(p):
                    t = b[i]
                    for k in range(i): t -= L[i, k] * c[k]
                    c[i] = t / L[i, i]
                for i in range(p - 1, -1, -1):
                    t = c[i] / L[i, i]; c[i] = t
                    for k in range(i): c[k] -= L[i, k] * t
                for h in range(H):
                    t = 0.
                    for i in range(p): t += F[s, d, h, i] * c[i]
                    P[q, s, d, h] = t
                if lev and q == 0:
                    for h in range(H):
                        t = 0.
                        for i in range(p):
                            u = float(F[s, d, h, i])
                            for k in range(i): u -= L[i, k] * x[k]
                            x[i] = u / L[i, i]; t += x[i] * x[i]
                        V[s, d, h] = t
    return P, V
def online(F, R, W, lam, half, delay=2, start=0, lev=False, chunk=68):
    """F array or function(station indices) -> [n, D, H, p]; lam [p] or [q, p]; returns [s,d,h] or [q,s,d,h] (and the leverage)"""
    lam = np.atleast_2d(np.asarray(lam, np.float64)); g = .5 ** (1 / half); out, V = [], []
    for i in range(0, len(R), chunk):
        j = np.arange(i, min(len(R), i + chunk)); f = np.ascontiguousarray(F(j) if callable(F) else F[j], np.float32); p, v = _run(f, np.nan_to_num(R[j]).astype(np.float32), np.asarray(W[j], np.float32), lam, g, delay, start, lev); out.append(p); V.append(v)
    p = np.concatenate(out, 1); p = p[0] if len(lam) == 1 else p; return (p, np.concatenate(V)) if lev else p
@nb.njit(parallel=True, fastmath=True, cache=True)
def _stats(F, R, W, a, b):
    S, D, H, p = F.shape; G = np.zeros((S, p, p)); c = np.zeros((S, p)); n = np.zeros(S); rr = np.zeros(S)
    for s in nb.prange(S):
        for d in range(a, b):
            for h in range(H):
                w = W[s, d, h]
                if w <= 0: continue
                n[s] += w; rr[s] += w * R[s, d, h] ** 2
                for i in range(p):
                    wi = w * F[s, d, h, i]; c[s, i] += wi * R[s, d, h]
                    for j in range(i + 1): G[s, i, j] += wi * F[s, d, h, j]
        for i in range(p):
            for j in range(i): G[s, j, i] = G[s, i, j]
    return G, c, n, rr
def stats(F, R, W, a, b, chunk=68):
    """per-station sums over days a..b-1: sum w x x', sum w x r, sum w, sum w r^2"""
    L = [_stats(np.ascontiguousarray(F(j) if callable(F) else F[j], np.float32), np.nan_to_num(R[j]).astype(np.float32), np.asarray(W[j], np.float32), a, b) for i in range(0, len(R), chunk) for j in (np.arange(i, min(len(R), i + chunk)),)]; return [np.concatenate(x) for x in zip(*L)]
def eb(G, c, kappa, it=80, S0=None, floor=1e-7, tol=1e-4):
    """empirical-Bayes covariance of the station coefficients by EM, mean zero; kappa scales the weights (neighbouring hours are not independent)"""
    p = G.shape[-1]; I = np.eye(p); S0 = I * 1e-2 if S0 is None else S0
    for k in range(it):
        V = np.linalg.inv(np.linalg.inv(S0 + floor * I) + kappa * G); d = np.einsum('sij,sj->si', V, kappa * c); N = (d.T @ d) / len(d) + V.mean(0); N = (N + N.T) / 2; done = np.abs(N - S0).max() < tol * np.abs(N).max(); S0 = N
        if done: break
    return S0
if __name__ == '__main__':
    rng = np.random.default_rng(0); S, D, H, p = 3, 40, 8, 7; F = rng.normal(size=(S, D, H, p)).astype(np.float32); R = rng.normal(size=(S, D, H)).astype(np.float32); W = (rng.random((S, D, H)) < .8) * rng.random((S, D, H)).astype(np.float32); lam = np.stack([np.full(p, 2.), rng.random(p) + .1]); half = 9.
    P, V = online(F, R, W, lam, half, lev=True); B = np.zeros((2, S, D, H)); U = np.zeros((S, D, H))
    for q in range(2):
        for s in range(S):
            for d in range(D):
                G = np.diag(lam[q]).copy(); b = np.zeros(p)
                for e in range(0, d - 1): w = .5 ** ((d - 2 - e) / half) * W[s, e]; G += (F[s, e] * w[:, None]).T @ F[s, e]; b += (F[s, e] * w[:, None]).T @ R[s, e]
                B[q, s, d] = F[s, d] @ np.linalg.solve(G, b)
                if q == 0: U[s, d] = np.einsum('hi,ij,hj->h', F[s, d], np.linalg.inv(G), F[s, d])
    print('kernel against brute force, largest difference: forecast', np.abs(P - B).max(), 'leverage', np.abs(V - U).max())
    R2 = R.copy(); R2[:, 21:] = 99.; P2 = online(F, R2, W, lam, half); print('future destroyed from day 21 on: forecasts up to day 22 unchanged', np.array_equal(P[:, :, :23], P2[:, :, :23]), '| day 23 changes', not np.array_equal(P[:, :, 23], P2[:, :, 23]))

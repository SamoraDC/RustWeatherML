"""L1 (Amendment 33): more twins and more kinds of twins in the second memory, unseen regions, one station in eight; the flat term and the groups were closed before (strengths zero), only 149 against 64 twins is left. usage: l1_twins.py year"""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); year = int(sys.argv[1]); sys.argv = [sys.argv[0], 'none']; sys.path[:0] = [os.path.join(HERE, '..', 's18')]; import r2_analog as R; from r2_analog import *; import numpy as np, numba as nb
from scipy.optimize import nnls
R.p = p = pool(year); R.ns, R.D = ns, D = p['e'].shape[:2]; u2 = np.clip(p['e'] / p['s'], -3, 3); names = [n for n in WEATHER if 'aifs' not in n]; E, M = errors((year,)); V = load(names, (year,)); part = np.arange(ns) % 8 == 1; keep = np.isfinite(u2); keep[:, :120] = False
GROUPS = dict(wind=['u', 'v', 'ws', 'gust', 'dev_u', 'dev_v', 'dev_ws', 'dev_gust'], sun=['cloud', 'rad', 'rad_6h', 'gfs_cloud', 'sun_24h', 'cloud_24h', 'dev_cloud', 'dev_rad'], moist=['gap', 'cape', 'humidity_24h', 'rain_24h', 'rain_72h', 'dev_gap', 'dp24'], models=[n for n in names if n.startswith('d_')] + ['std'], season=['season_sin', 'season_cos']); G = np.zeros((5, len(names)), np.float32)
for g, L in enumerate(GROUPS.values()): G[g, [names.index(n) for n in L if n in names]] = 1
@nb.njit(fastmath=True, parallel=True)
def answers(E, M, V, G, a, half, t2, lag, window, N):
    """a = strengths: product of everything, flat, one per group"""
    S, D, H, P = V.shape; out = np.zeros((S, D, H), np.float32); Q = len(G)
    for s in nb.prange(S):
        W = np.zeros(window); id_ = np.zeros(window, np.int64); C = np.zeros((window, window)); x = np.zeros(window); z = np.zeros(Q)
        for d in range(100, D):
            for q in range(H):
                if M[s, d, q] <= 0: continue
                n = 0
                for k in range(max(0, d - window + 1), d - lag + 1):
                    if M[s, k, q] <= 0: continue
                    t = 0.
                    for g in range(Q): z[g] = 0.
                    for j in range(P):
                        e = (V[s, k, q, j] - V[s, d, q, j])**2; t += e
                        for g in range(Q): z[g] += G[g, j] * e
                    w = a[0] * np.exp(-.5 * t) + a[1]
                    for g in range(Q): w += a[2 + g] * np.exp(-.5 * z[g])
                    W[n] = w * .5**((d - k) / half); id_[n] = k; n += 1
                if n < 3: continue
                o = np.argsort(-W[:n])[:N]; m = len(o)
                for i in range(m):
                    ki = id_[o[i]]
                    for j in range(i + 1):
                        kj = id_[o[j]]; t = 0.
                        for g in range(Q): z[g] = 0.
                        for l in range(P):
                            e = (V[s, ki, q, l] - V[s, kj, q, l])**2; t += e
                            for g in range(Q): z[g] += G[g, l] * e
                        v = a[0] * np.exp(-.5 * t) + a[1]
                        for g in range(Q): v += a[2 + g] * np.exp(-.5 * z[g])
                        v = v * .5**(abs(ki - kj) / half) + (t2 if i == j else 0.)
                        for l in range(j): v -= C[i, l] * C[j, l]
                        C[i, j] = np.sqrt(v) if i == j else v / C[j, j]
                f = 0.
                for i in range(m):
                    v = W[o[i]]
                    for l in range(i): v -= C[i, l] * x[l]
                    x[i] = v / C[i, i]
                for i in range(m - 1, -1, -1):
                    v = x[i]
                    for l in range(i + 1, m): v -= C[l, i] * x[l]
                    x[i] = v / C[i, i]; f += x[i] * E[s, id_[o[i]], q]
                out[s, d, q] = f
    return out
s, w, g, dz = pairs(E, M, V, 1800000); arms = {}; no = G[:0]
for c in range(5):
    t = f[s] != c; x = fit(dz[t], w[t], g[t], 40); a2, half, r = float(np.exp(x[0])), float(np.exp(x[1])), x[2:].astype(np.float32); K = [np.exp(-.5 * (dz[t] @ (r * r)))] + [np.ones(t.sum(), np.float32)] + [np.exp(-.5 * (dz[t] @ (r * r * g_))) for g_ in G]; F = np.stack(K, 1) * (.5**(g[t] / half))[:, None]; A2 = F.T @ F; b2 = F.T @ w[t]; L = np.linalg.cholesky(A2 + 1e-6 * np.trace(A2) * np.eye(len(A2))); full = nnls(L.T, np.linalg.solve(L, b2))[0]; two_ = np.linalg.cholesky(A2[:2, :2]); flat = nnls(two_.T, np.linalg.solve(two_, b2[:2]))[0]; print('fold', c, 'product', round(a2, 3), 'half', round(half), '| product and flat', flat.round(3), '| product, flat, groups', full.round(3), clock(), flush=True); i = part & (f == c); tot = 1.07; Vr = V[i] * r
    for name, a, G_, N in (('64 twins', np.r_[a2, 0.], no, 64), ('149 twins', np.r_[a2, 0.], no, 149)): arms.setdefault(name, np.zeros((ns, D, 8), np.float32))[i] = answers(E[i], M[i], Vr, G_, a, half, tot - a.sum(), 1, 150, N)
    print('   answers', clock(), flush=True)
k = keep & part[:, None, None]; res = {}
for n, x in arms.items():
    P = np.zeros(x.shape, np.float32)
    for c in range(5): t = k & (f != c)[:, None, None]; P[f == c] = x[f == c] * ((x[t] * u2[t]).sum() / (x[t]**2).sum())
    res[n] = abs(p['e'] - p['s'] * P)
for n in res: r_ = gain_pool(abs(p['e']), res[n], p['cell'], k); show(f'L1 year {year}, {n}, against no second memory', r_); note(f'L1_year{year}_{n}', r_)
for n in list(res)[1:]: r_ = gain_pool(res['64 twins'], res[n], p['cell'], k); show(f'L1 year {year}, {n}, against 64 twins', r_); note(f'L1_year{year}_{n}_vs64', r_)

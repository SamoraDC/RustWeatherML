"""Design study of the second memory (Amendment 30). Frozen networks, unseen regions. The likeness (one weight per input) is learned per fold at the other regions in the same year. usage: d_forms.py year
D1 kernel mean / exact Gaussian process on the 64 most alike past hours; D2 twins from the neighbouring slots too; D3 spread by likeness (normal-gamma)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); year = int(sys.argv[1]); sys.argv = [sys.argv[0], 'none']; import r2_analog as R; from r2_analog import *; import numpy as np, numba as nb
R.p = p = pool(year); R.ns, R.D = ns, D = p['e'].shape[:2]; R.u2 = u2 = np.clip(p['e'] / p['s'], -3, 3); R.ok = np.isfinite(u2); R.keep = keep = R.ok.copy(); keep[:, :120] = False; names = [n for n in WEATHER if 'aifs' not in n]; E, M = errors((year,)); V = load(names, (year,))
@nb.njit(fastmath=True, parallel=True, cache=True)
def answers(E, M, V, lag, half, a2, t2, rho, window, side, N):
    """for every hour: kernel mean and effective number of twins, weighted mean square, and the exact answer on the N most alike hours.
    prior covariance of two past errors: a2 * likeness * fading; noise t2, shared inside a day with correlation rho between neighbouring slots"""
    S, D, H, P = V.shape; out = np.zeros((S, D, H, 5), np.float32)
    for s in nb.prange(S):
        W = np.zeros(window * (2 * side + 1)); id_ = np.zeros((window * (2 * side + 1), 2), np.int64); C = np.zeros((N, N)); x = np.zeros(N); kv = np.zeros(N)
        for d in range(100, D):
            for q in range(H):
                n = 0; a = 0.; b = 0.; c = 0.
                for k in range(max(0, d - window + 1), d - lag + 1):
                    for g in range(-side, side + 1):
                        r = q + g
                        if r < 0 or r >= H: continue
                        if k == d - lag and g > 0: continue
                        if M[s, k, r] <= 0: continue
                        z = 0.
                        for j in range(P): z += (V[s, k, r, j] - V[s, d, q, j])**2
                        w = .5**((d - k) / half) * np.exp(-.5 * z) * (1. if g == 0 else .7); W[n] = w; id_[n, 0] = k; id_[n, 1] = r; n += 1; a += w * E[s, k, r]; b += w; c += w * E[s, k, r]**2
                out[s, d, q, 0] = a; out[s, d, q, 1] = b; out[s, d, q, 2] = c
                if N == 0 or n < 3: continue
                o = np.argsort(-W[:n])[:N]; m = len(o)
                for i in range(m):
                    ki, ri = id_[o[i], 0], id_[o[i], 1]; kv[i] = a2 * W[o[i]]
                    for j in range(i + 1):
                        kj, rj = id_[o[j], 0], id_[o[j], 1]; z = 0.
                        for l in range(P): z += (V[s, ki, ri, l] - V[s, kj, rj, l])**2
                        v = a2 * np.exp(-.5 * z) * .5**(abs(ki - kj) / half)
                        if ki == kj: v += t2 * (1. if ri == rj else rho**abs(ri - rj))
                        for l in range(j): v -= C[i, l] * C[j, l]
                        C[i, j] = np.sqrt(v) if i == j else v / C[j, j]
                f = 0.; g_ = 0.
                for i in range(m):
                    v = kv[i]; y = E[s, id_[o[i], 0], id_[o[i], 1]]
                    for l in range(i): v -= C[i, l] * x[l]; 
                    x[i] = v / C[i, i]
                for i in range(m - 1, -1, -1):
                    v = x[i]
                    for l in range(i + 1, m): v -= C[l, i] * x[l]
                    x[i] = v / C[i, i]; f += x[i] * E[s, id_[o[i], 0], id_[o[i], 1]]; g_ += x[i] * kv[i]
                out[s, d, q, 3] = f; out[s, d, q, 4] = g_
    return out
s, w, g, dz = pairs(E, M, V, 3500000); th = {}
for c in range(5): t = f[s] != c; x = fit(dz[t], w[t], g[t], 40); th[c] = (float(np.exp(x[0])), float(np.exp(x[1])), x[2:].astype(np.float32))
del dz; print('likeness learned', {c: (round(v[0], 3), round(v[1])) for c, v in th.items()}, clock(), flush=True); part = np.arange(ns) % 3 == 0; run = {}
for side in (0, 1):
    O = np.zeros((ns, D, 8, 5), np.float32)
    for c, (a2, half, r) in th.items(): i = (f == c); O[i] = answers(E[i], M[i], V[i] * r, 1, half, a2, 1.17 - a2, .38, 150, side, 64)
    run[side] = O; print(f'answers with side {side}', clock(), flush=True)
def out_of_cell(x, target, mask):   # one coefficient, other cells
    P = np.zeros(target.shape, np.float32)
    for c in range(5): t = mask & (f != c)[:, None, None]; P[f == c] = x[f == c] * ((x[t] * target[t]).sum() / (x[t]**2).sum())
    return P
a2 = np.array([th[c][0] for c in f])[:, None, None]; arms = {}
for side, O in run.items():
    kap = (1.17 - a2) / a2; arms[f'kernel mean, side {side}'] = O[..., 0] / (O[..., 1] + kap); arms[f'exact, side {side}'] = O[..., 3]
base = abs(p['e']); P = {k: out_of_cell(x, u2, keep) for k, x in arms.items()}; res = {k: abs(p['e'] - p['s'] * x) for k, x in P.items()}
for k in res: r = gain_pool(base, res[k], p['cell'], keep); show(f'year {year}, {k}, against no second memory', r); note(f'D_year{year}_{k}', r)
for a, b, n in (('kernel mean, side 0', 'exact, side 0', 'D1 exact against kernel mean'), ('kernel mean, side 0', 'kernel mean, side 1', 'D2 neighbouring slots, kernel mean'), ('exact, side 0', 'exact, side 1', 'D2 neighbouring slots, exact')): r = gain_pool(res[a], res[b], p['cell'], keep); show(f'year {year}, {n}', r); note(f'D_year{year}_{n}', r)
best = 'exact, side 0'; m = P[best]; e1 = p['e'] - p['s'] * m; O = run[0]
@nb.njit(fastmath=True, parallel=True, cache=True)
def size(R2, M, V, lag, half, kap, window, like):
    S, D, H, Q = V.shape; out = np.ones((S, D, H), np.float32)
    for s in nb.prange(S):
        for d in range(100, D):
            for q in range(H):
                a = 0.; b = 0.
                for k in range(max(0, d - window + 1), d - lag + 1):
                    for r in range(H):
                        if like and r != q: continue
                        if M[s, k, r] <= 0: continue
                        z = 0.
                        if like:
                            for j in range(Q): z += (V[s, k, r, j] - V[s, d, q, j])**2
                        w = .5**((d - k) / half) * np.exp(-.5 * z); a += w * R2[s, k, r]; b += w
                out[s, d, q] = (a + kap) / (b + kap)
    return out
R2 = np.nan_to_num(np.minimum((e1 / p['s'])**2, 9)) / float(np.nanmean(np.minimum((e1 / p['s'])**2, 9))); M2 = M.copy(); M2[:, :100] = 0; c0 = crps(e1, p['s']); lk = np.zeros((ns, D, 8), np.float32); [lk.__setitem__(f == c, size(R2[f == c], M2[f == c], V[f == c] * th[c][2], 1, th[c][1], 20., 150, True)) for c in th]; st = size(R2, M2, V[..., :1], 1, 60., 200., 150, False)
for n, v in (('D3 size of the station (60 days)', st), ('D3 size by likeness', lk), ('D3 both', st * lk)):
    for pw in (.5, 1.): r = gain_pool(c0, crps(e1, p['s'] * v**(pw / 2)), p['cell'], keep); show(f'year {year}, {n}, power {pw}, CRPS', r); note(f'D_year{year}_{n}_{pw}', r)

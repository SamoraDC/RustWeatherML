"""(c) Memory features by weather regime for the boosted trees, raw table. Everything is computed online per station from errors of days <= D - delay (delay 2 at the pool); nothing is trained.
 r60, r365   forecast of an online ridge per station on (constant + 50 standardised raw inputs), half-lives 60 and 365 days (no global model involved)
 lev         leverage of today's inputs under the first ridge (how new is this weather for this station); nobs = faded number of past rows
 m_*         faded mean past error of the plain model mean in seven regimes, shrunk to 0 (half-life 120 d, 20 pseudo-rows)
 sim         mean of what the ridge missed at past hours with similar weather (kernel on clock, cloud, wind, radiation, dryness, anomaly, model spread; half-life 180 d); simw = its weight"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, numba as nb, ridge as Rg
NAMES = ['r60', 'r365', 'lev', 'nobs', 'm_clear_calm_night', 'm_windy', 'm_overcast', 'm_sunny_day', 'm_spread', 'm_warm', 'm_cold', 'sim', 'simw']
KEY = ['hour_sin', 'hour_cos', 'cloud', 'ws', 'rad', 'gap', 'dev_b', 'std']
def regimes(X, N):
    """boolean [.., 7] from inputs in physical units"""
    g = lambda k: X[..., N.index(k)]; night, clear, calm = g('rad') < 5, g('cloud') < 30, g('ws') < 2.5
    return np.stack([night & clear & calm, g('ws') > 6, g('cloud') > 85, (g('rad') > 300) & clear, g('std') > 1.5, g('dev_b') > 3, g('dev_b') < -3], -1)
@nb.njit(parallel=True, fastmath=True, cache=True)
def _reg(Q, R, M, g, delay, k0):
    S, D, H, K = Q.shape; O = np.zeros((S, D, K), np.float32); NO = np.zeros((S, D), np.float32)
    for s in nb.prange(S):
        a = np.zeros(K); n = np.zeros(K); t = 0.
        for d in range(D):
            a *= g; n *= g; t *= g; e = d - delay
            if e >= 0:
                for h in range(H):
                    if M[s, e, h]:
                        t += 1
                        for k in range(K):
                            if Q[s, e, h, k]: a[k] += R[s, e, h]; n[k] += 1
            for k in range(K): O[s, d, k] = a[k] / (n[k] + k0)
            NO[s, d] = t
    return O, NO
@nb.njit(parallel=True, fastmath=True, cache=True)
def _sim(Z, R, M, g, delay, k0, w):
    """Z[s,d,h,j] scaled kernel inputs; R = residual to remember; only slots within one step of the clock"""
    S, D, H, J = Z.shape; O = np.zeros((S, D, H), np.float32); V = np.zeros((S, D, H), np.float32); pw = np.array([g ** i for i in range(D + 1)], np.float32)
    for s in nb.prange(S):
        for h in range(H):
            # past rows of the three neighbouring slots, in day order
            sl = np.array([(h - 1) % H, h, (h + 1) % H]); n = 0; z = np.empty((3 * D, J), np.float32); r = np.empty(3 * D, np.float32); dd = np.empty(3 * D, np.int32)
            for d in range(D):
                for q in sl:
                    if M[s, d, q]: z[n] = Z[s, d, q]; r[n] = R[s, d, q]; dd[n] = d; n += 1
            m = 0
            for d in range(D):
                while m < n and dd[m] <= d - delay: m += 1
                num = 0.; den = 0.
                for i in range(m):
                    u = 0.
                    for j in range(J): t = Z[s, d, h, j] - z[i, j]; u += w[j] * t * t
                    k = pw[d - dd[i]] / (1 + u) ** 3; num += k * r[i]; den += k
                O[s, d, h] = num / (den + k0); V[s, d, h] = den
    return O, V
def build(Z, X, N, Y, M, delay=2, weight=1., ey=1.):
    """Z[s,d,h,50] standardised inputs, X the same in physical units, Y error of the plain mean in C, M mask, weight = weight of one row (1/3 if rows are hourly). Returns [s,d,h,len(NAMES)] in C"""
    S, D, H, p = Z.shape; F = np.concatenate([np.ones((S, D, H, 1), np.float32), Z], -1); W = M.astype(np.float32) * weight; R = np.where(M, Y, 0).astype(np.float32) / ey; O = np.zeros((S, D, H, len(NAMES)), np.float32)
    a, v = Rg._run(F, R, W, np.array([[10.] + [100.] * p]), .5 ** (1 / 60), delay, 0, True); O[..., 0] = a[0] * ey; O[..., 2] = v; O[..., 1] = Rg._run(F, R, W, np.array([[10.] + [30.] * p]), .5 ** (1 / 365), delay, 0, False)[0][0] * ey
    a, n = _reg(regimes(X, N), np.where(M, Y, 0).astype(np.float32), M, .5 ** (1 / 120), delay, 20. / weight); O[..., 3] = n[:, :, None] * weight; O[..., 4:11] = a[:, :, None, :]
    c = [N.index(k) for k in KEY]; w = np.array([1., 1., .7, .7, .7, .7, .5, .5], np.float32); O[..., 11], O[..., 12] = _sim(Z[..., c], np.where(M, Y - O[..., 0], 0).astype(np.float32), M, .5 ** (1 / 180), delay, 3. / weight, w); O[..., 12] *= weight; return O
if __name__ == '__main__':
    from lib import *; import time
    t = time.time(); m = meta('raw'); N = m['names']; q = np.load(f'{C}/meta_raw.npz'); me, dp = q['me'], q['dp']; Z = arr('Z', 'raw', True); Y, M = arr('Y', 'raw'), arr('M', 'raw'); O = np.lib.format.open_memmap(f'{C}/memfeat_raw.npy', 'w+', np.float32, (541, 731, 8, len(NAMES)))
    if len(sys.argv) > 1:   # causality check: destroy the errors from day 400 on, features up to day 401 must not move
        j = np.arange(0, 541, 90); z = np.asarray(Z[j]); a = build(z, z * dp + me, N, Y[j], M[j], ey=m['ey']); Y2 = Y[j].copy(); Y2[:, 400:] = 77.; b = build(z, z * dp + me, N, Y2, M[j], ey=m['ey']); print('features up to day 401 unchanged when errors from day 400 on are destroyed:', np.array_equal(a[:, :402], b[:, :402]), '| day 402 changes:', not np.array_equal(a[:, 402], b[:, 402]), f'{time.time() - t:.0f}s'); sys.exit()
    for i in range(0, 541, 34): j = slice(i, i + 34); z = np.asarray(Z[j]); O[j] = build(z, z * dp + me, N, Y[j], M[j], ey=m['ey']); print(i, f'{time.time() - t:.0f}s', flush=True)
    O.flush(); e = lambda p: np.abs(np.where(M, Y - p, np.nan))[:, DAY2:]; print('year-2 MAE over rows: plain mean', np.nanmean(e(0)), 'r60', np.nanmean(e(O[..., 0])), 'r365', np.nanmean(e(O[..., 1])), 'r60 + sim', np.nanmean(e(O[..., 0] + O[..., 11])))

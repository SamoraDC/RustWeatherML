"""(c) online memory features per station (raw table), final version. Same kernels as memfeat.py (errors of days <= D - delay only; nothing trained). Columns, in C:
 0 r60, 1 r365: online ridge on (constant + 50 raw inputs) alone, half-lives 60 and 365 d | 2 leverage of today's inputs | 3 faded number of past rows
 4-10 faded mean past error of the plain model mean in seven weather regimes | 11-17 the same for what the ridge r60 missed | 18 what the ridge missed at past hours with similar weather, 19 its weight"""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, ridge as Rg, memfeat as Mf
REG = ['clear_calm_night', 'windy', 'overcast', 'sunny_day', 'spread', 'warm', 'cold']; NAMES = ['r60', 'r365', 'lev', 'nobs'] + ['m_' + k for k in REG] + ['q_' + k for k in REG] + ['sim', 'simw']
def build(Z, X, N, Y, M, delay=2, weight=1., ey=1.):
    S, D, H, p = Z.shape; F = np.concatenate([np.ones((S, D, H, 1), np.float32), Z], -1); W = M.astype(np.float32) * np.float32(weight); Y0 = np.where(M, Y, 0).astype(np.float32); O = np.zeros((S, D, H, len(NAMES)), np.float32); Q = Mf.regimes(X, N)
    a, v = Rg._run(F, Y0 / np.float32(ey), W, np.array([[10.] + [100.] * p]), .5 ** (1 / 60), delay, 0, True); O[..., 0] = a[0] * ey; O[..., 2] = v; O[..., 1] = Rg._run(F, Y0 / np.float32(ey), W, np.array([[10.] + [30.] * p]), .5 ** (1 / 365), delay, 0, False)[0][0] * ey; miss = np.where(M, Y0 - O[..., 0], 0).astype(np.float32)
    a, n = Mf._reg(Q, Y0, M, .5 ** (1 / 120), delay, 20. / weight); O[..., 3] = n[:, :, None] * weight; O[..., 4:11] = a[:, :, None]; O[..., 11:18] = Mf._reg(Q, miss, M, .5 ** (1 / 120), delay, 20. / weight)[0][:, :, None]
    c = [N.index(k) for k in Mf.KEY]; O[..., 18], O[..., 19] = Mf._sim(Z[..., c], miss, M, .5 ** (1 / 180), delay, 3. / weight, np.array([1., 1., .7, .7, .7, .7, .5, .5], np.float32)); O[..., 19] *= weight; return O
if __name__ == '__main__':
    from lib import *
    t = time.time(); m = meta('raw'); N = m['names']; q = np.load(f'{C}/meta_raw.npz'); me, dp = q['me'], q['dp']; Z = arr('Z', 'raw', True); Y, M = arr('Y', 'raw'), arr('M', 'raw')
    j = np.arange(5, 541, 180); z = np.asarray(Z[j]); a = build(z, z * dp + me, N, Y[j], M[j], ey=m['ey']); Y2 = Y[j].copy(); Y2[:, 400:] = 77.; b = build(z, z * dp + me, N, Y2, M[j], ey=m['ey']); assert np.array_equal(a[:, :402], b[:, :402]) and not np.array_equal(a[:, 402], b[:, 402]); print('causal: errors from day 400 on destroyed, features up to day 401 identical', f'{time.time() - t:.0f}s', flush=True)
    O = np.lib.format.open_memmap(f'{C}/memfeat2_raw.npy', 'w+', np.float32, (541, 731, 8, len(NAMES)))
    for i in range(0, 541, 34): j = slice(i, i + 34); z = np.asarray(Z[j]); O[j] = build(z, z * dp + me, N, Y[j], M[j], ey=m['ey']); (print(i, f'{time.time() - t:.0f}s', flush=True) if i % 136 == 0 else None)
    O.flush(); e = lambda p, a, b: float(np.nanmean(np.abs(np.where(M, Y - p, np.nan))[:, a:b]))
    for n, p in (('plain mean', 0 * Y), ('r60', O[..., 0]), ('r365', O[..., 1]), ('mean of both', .5 * O[..., 0] + .5 * O[..., 1]), ('r60 + sim', O[..., 0] + O[..., 18]), ('mean of both + sim', .5 * O[..., 0] + .5 * O[..., 1] + O[..., 18])): print(f'{n:20s} MAE rows year 1 (days 60-357) {e(p, 60, LIM):.4f}   year 2 {e(p, DAY2, 731):.4f}')

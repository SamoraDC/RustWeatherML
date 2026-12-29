"""H-T2: does the error of the same season (or of the same kind of weather) of LAST YEAR help? The memory of the model forgets in two months, so this is information it no longer has.
Array station x slot x month (or x weather class) of the mean standardised error of year 1; scored in year 2 with one coefficient fitted on other 8-degree cells."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
p1, p2 = pool(1), pool(2); ns = len(p1['cell']); u1, u2 = (np.clip(p['e'] / p['s'], -4, 4) for p in (p1, p2)); m1, m2 = month(0, 366) - 1, month(366, 365) - 1; f = folds(p1['cell']); rng = np.random.default_rng(18)
def array(u, cls, k, days=None):
    """sums and counts [station, slot, class]; cls [station, day, slot]"""
    ok = np.isfinite(u) & (cls >= 0); ok = ok if days is None else ok & days[None, :, None]; s, d, q = np.nonzero(ok); i = (s * 8 + q) * k + cls[ok]; return np.bincount(i, u[ok], ns * 8 * k).reshape(ns, 8, k), np.bincount(i, minlength=ns * 8 * k).reshape(ns, 8, k)
def tucker(B, r):   # truncated higher-order SVD
    for n, q in enumerate(r):
        if q < B.shape[n]: F = np.moveaxis(B, n, 0).reshape(B.shape[n], -1); V = np.linalg.eigh(F @ F.T)[1][:, ::-1][:, :q]; B = np.moveaxis(np.tensordot(V @ V.T, B, (1, n)), 0, n)
    return B
def score(B, cls2, name):
    x = np.take_along_axis(B[:, None], np.maximum(cls2, 0)[..., None], 3)[..., 0]; x = np.where(cls2 >= 0, x, 0); ok = np.isfinite(u2); c = np.zeros(ns)
    for k in range(5): t = ok & (f != k)[:, None, None]; c[f == k] = (x[t] * u2[t]).sum() / (x[t]**2).sum()
    g = gain_pool(abs(p2['e']), abs(p2['e'] - p2['s'] * c[:, None, None] * x), p2['cell']); show(name, g, f'coefficient {c.mean():.2f}'); note('H-T2_' + name, g, coefficient=float(c.mean())); return x, g
def study(cls1, cls2, k, what):
    odd = np.arange(366) % 2 == 1; So, No = array(u1, cls1, k, odd); Se, Ne = array(u1, cls1, k, ~odd); S, N = array(u1, cls1, k); mean = np.where(Ne > 0, Se / np.maximum(Ne, 1), 0); miss = lambda B: (Ne * (mean - B)**2).sum() / (Ne * mean**2).sum()
    kap = min((10, 30, 100, 300, 1000, 3000), key=lambda q: miss(So / (No + q))); shr = So / (No + kap); ranks = [(a, b, c) for a in (2, 5, 10, 20, 50, 100, ns) for b in (1, 2, 3, 8) for c in (1, 2, 3, 5, k) if c <= k]; best = min(ranks, key=lambda r: miss(tucker(shr, r))); print(f"{what}: caution {kap} hours; explained on the other days: cells {100 * (1 - miss(shr)):.1f} %, low rank {best} {100 * (1 - miss(tucker(shr, best))):.1f} %", clock())
    B = S / (N + kap); score(B, cls2, f'{what}, cells'); score(tucker(B, best), cls2, f'{what}, low rank {best}'); Sq, Nq = S.sum(2, keepdims=True), N.sum(2, keepdims=True); score(np.repeat(Sq / (Nq + kap), k, 2), cls2, f'{what}, placebo: station x hour without the season'); score(B[rng.permutation(ns)], cls2, f'{what}, placebo: array of another station'); return B
mo = lambda m, D: np.broadcast_to(m[None, :, None], (ns, D, 8)).copy(); study(mo(m1, 366), mo(m2, 365), 12, 'same month of last year')
from scipy.cluster.vq import kmeans2
names = ['cloud', 'gap', 'u', 'v', 'dev_b', 'rad_6h', 'std']; X1, X2 = columns(names, 1), columns(names, 2); me, sd = np.nanmean(X1, (0, 1, 2)), np.nanstd(X1, (0, 1, 2)); Z1, Z2 = (np.clip((X - me) / sd, -4, 4) for X in (X1, X2)); del X1, X2; z = Z1[np.isfinite(Z1).all(-1)]; C, _ = kmeans2(z[rng.integers(0, len(z), 60000)].astype(np.float64), 8, seed=1, minit='++')
def classes(Z): out = np.full(Z.shape[:3], -1); ok = np.isfinite(Z).all(-1); z = Z[ok]; out[ok] = np.concatenate([((q[:, None] - C)**2).sum(-1).argmin(1) for q in np.array_split(z, 30)]); return out
study(classes(Z1), classes(Z2), 8, 'same kind of weather last year'); print('done', clock())

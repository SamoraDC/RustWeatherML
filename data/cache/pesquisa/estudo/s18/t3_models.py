"""H-T3: the weather models have signatures. Array model x station x slot x season of the mean error (forecast minus observation), years 1 and 2, 541 stations, forecasts 0-6 h old. AIFS is left out: its archive starts in March 2025.
Reproducible variance = product of the two years (noise of one year does not repeat in the other). Then: do weights by station, slot and season from year 1 still help the final forecast in year 2?"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
p = pool(2); U, cell = p['U'], p['cell']; ns = len(U); f = folds(cell); rng = np.random.default_rng(18); names = ['ECMWF', 'GFS', 'ICON', 'GEM', 'JMA', 'ARPEGE']; m = len(names); Tm, ob = np.load(f'{A.R}/explora_pool/Z_T.npy', mmap_mode='r'), np.load(f'{A.R}/explora_pool/obs.npy', mmap_mode='r'); ph = phase(ns); H = 731 * 24
T = np.stack([np.asarray(Tm[U[i], ph[i]:H:3, :m]) for i in range(ns)]).reshape(ns, 731, 8, m); Y = np.stack([np.asarray(ob[U[i], ph[i]:H:3, 0]) for i in range(ns)]).reshape(ns, 731, 8); E = T - Y[..., None]; E[~np.isfinite(E).all(-1)] = np.nan; E[abs(E).max(-1) > 25] = np.nan; season = (np.array([month(0, 731)]) % 12 // 3)[0]; print('errors', E.shape, np.isfinite(E[..., 0]).mean().round(3), 'MAE by model', dict(zip(names, np.nanmean(abs(E), (0, 1, 2)).round(3))), clock())
def mean_array(days): B = np.full((m, ns, 8, 4), np.nan); [B.__setitem__((slice(None), slice(None), slice(None), k), np.nanmean(E[:, days & (season == k)], 1).transpose(2, 0, 1)) for k in range(4)]; return B
y1 = np.arange(731) < 366; B1, B2 = mean_array(y1), mean_array(~y1); good = np.isfinite(B1).all((0, 2, 3)) & np.isfinite(B2).all((0, 2, 3)); B1, B2 = B1[:, good], B2[:, good]; print(good.sum(), 'stations with every season in both years')
for what, a, b in (('common to the six models', B1.mean(0, keepdims=True), B2.mean(0, keepdims=True)), ('what is proper of each model', B1 - B1.mean(0), B2 - B2.mean(0))):
    print(f"{what}: typical size {np.sqrt((a**2).mean()):.2f} C, correlation between the years {np.corrcoef(a.ravel(), b.ravel())[0, 1]:.2f}")
    for n, mode in enumerate(('model', 'station', 'hour', 'season')):
        F, G = (np.moveaxis(q, n, 0).reshape(q.shape[n], -1) for q in (a, b)); w = np.sort(np.linalg.eigvalsh((F @ G.T + G @ F.T) / 2))[::-1]; w = np.maximum(w, 0); s = np.cumsum(w) / w.sum(); print(f"   {mode:8} size {len(w):3d}: components for 80/90/95 % of what repeats: {[int((s < q).sum()) + 1 for q in (.8, .9, .95)]}")
D1, D2 = B1 - B1.mean(0), B2 - B2.mean(0)
def tucker(B, r):
    for n, q in enumerate(r):
        if q < B.shape[n]: F = np.moveaxis(B, n, 0).reshape(B.shape[n], -1); V = np.linalg.eigh(F @ F.T)[1][:, ::-1][:, :q]; B = np.moveaxis(np.tensordot(V @ V.T, B, (1, n)), 0, n)
    return B
ex = lambda P: 100 * (1 - ((D2 - P)**2).sum() / (D2**2).sum()); print('year 2 explained by the array of year 1:', f'full {ex(D1):.1f} %, station x model only {ex(np.broadcast_to(D1.mean((2, 3), keepdims=True), D1.shape)):.1f} %, without season {ex(np.broadcast_to(D1.mean(3, keepdims=True), D1.shape)):.1f} %,', 'low rank', {r: round(float(ex(tucker(D1, r))), 1) for r in ((5, 10, 2, 1), (5, 20, 3, 2), (5, 50, 3, 2), (5, 100, 4, 3), (5, 200, 5, 4))}, clock())
def cp(B, R, seed, it=300):
    """alternating least squares; the other three factors have unit columns before each solve, so the scale lives in the factor just solved"""
    g = np.random.default_rng(seed); F = [g.standard_normal((n, R)) for n in B.shape]; al = 'abcd'
    for _ in range(it):
        for n in range(4):
            o = [q for q in range(4) if q != n]
            for q in o: F[q] = F[q] / np.linalg.norm(F[q], axis=0)
            K = np.prod([F[q].T @ F[q] for q in o], 0); M = np.einsum(f"abcd,{','.join(al[q] + 'r' for q in o)}->{al[n]}r", B, *[F[q] for q in o], optimize=True); F[n] = np.linalg.solve(K + 1e-9 * np.trace(K) * np.eye(R), M.T).T
    L = np.linalg.norm(F[3], axis=0); F[3] = F[3] / L; return L, F, 1 - ((B - np.einsum('r,ar,br,cr,dr->abcd', L, *F, optimize=True))**2).sum() / (B**2).sum()
from scipy.optimize import linear_sum_assignment
def match(F, G): C = np.prod([abs(a.T @ b) for a, b in zip(F, G)], 0); i, j = linear_sum_assignment(-C); return np.sort(C[i, j])[::-1]
print('sum of R simple components (CP): share explained, agreement between two starts, agreement between the years (1 = the same component)')
for R in (1, 2, 3, 4, 6, 8):
    a = sorted((cp(D1, R, s) for s in range(4)), key=lambda q: -q[2]); b = max((cp(D2, R, s) for s in range(4)), key=lambda q: q[2]); P = np.einsum('r,ar,br,cr,dr->abcd', a[0][0], *a[0][1], optimize=True); print(f"   R={R}: year 1 {100 * a[0][2]:.1f} %, year 2 from year 1 {ex(P):.1f} % | starts {match(a[0][1], a[1][1]).round(2)} | years {match(a[0][1], b[1]).round(2)}", clock(), flush=True)
    if R == 3: [print('        size', round(float(a[0][0][r]), 1), {n: round(float(v), 2) for n, v in zip(names, a[0][1][0][:, r])}, 'hour', a[0][1][2][:, r].round(2), 'season', a[0][1][3][:, r].round(2)) for r in range(3)]
# value: error covariance of the six models per station, slot and season (year 1), shrunk to the one of the slot; weights that sum to 1
S = np.zeros((ns, 8, 4, m, m)); N = np.zeros((ns, 8, 4)); mu = np.zeros((ns, 8, 4, m))
for k in range(4): X = E[:, y1 & (season == k)]; ok = np.isfinite(X[..., 0]); Z = np.nan_to_num(X); N[:, :, k] = ok.sum(1); mu[:, :, k] = Z.sum(1) / np.maximum(N[:, :, k], 1)[..., None]; S[:, :, k] = np.einsum('sdqa,sdqb->sqab', Z, Z)
one = np.ones(m); dev = T[:, 366:731] - np.nanmean(T[:, 366:731], -1, keepdims=True); se2 = season[366:731]; e2, s2 = p['e'], p['s']; ok2 = np.isfinite(e2) & np.isfinite(dev).all(-1)
def column(prior, n0):   # weights minus 1/6, applied to the deviations of year 2, plus the weighted bias
    C = (S + n0 * prior) / (N[..., None, None] + n0); C = C + .02 * np.eye(m); w = np.linalg.solve(C, np.broadcast_to(one[:, None], (*C.shape[:-1], 1)))[..., 0]; w = w / w.sum(-1, keepdims=True); x = np.zeros(e2.shape); [x.__setitem__((slice(None), se2 == k), np.einsum('sdqm,sqm->sdq', np.nan_to_num(dev[:, se2 == k]), w[:, :, k])) for k in range(4)]; return x
prior = (S.sum((0, 2)) / N.sum((0, 2))[:, None, None])[None, :, None]; cols = {'weights per station, hour and season': column(prior, 60.), 'weights per station': column((S.sum((1, 2)) / np.maximum(N.sum((1, 2)), 1)[:, None, None])[:, None, None], 1e9), 'weights per hour, the same everywhere': column(prior, 1e9), 'placebo: weights of another station': None}; perm = rng.permutation(ns); S, N = S[perm], N[perm]; cols['placebo: weights of another station'] = column(prior, 60.)
def value(name, x):
    x = [x] if isinstance(x, np.ndarray) else x; X = np.stack(x, -1); c = np.zeros((ns, X.shape[-1])); u, z = e2 / s2, X / s2[..., None]
    for k in range(5): t = ok2 & (f != k)[:, None, None]; c[f == k] = np.linalg.lstsq(z[t], u[t], rcond=None)[0]
    g = gain_pool(np.where(ok2, abs(e2), np.nan), abs(e2 - np.einsum('sdqj,sj->sdq', X, c)), cell); show('H-T3 ' + name, g, f'coefficients {c.mean(0).round(3)}'); note('H-T3_' + name, g)
for k, x in cols.items(): value(k, x)
value('low-rank-free control: the deviations themselves', [dev[..., q] for q in range(m - 1)])

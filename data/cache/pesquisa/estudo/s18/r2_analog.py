"""H-R2 at the pool: memory by likeness of the weather on top of the newest network (year 2, days 120 on). New forecast = m + s * (coefficients . kernel means of the station's own past standardised errors at the same slot).
Coefficients fitted on other 8-degree cells. Placebos: weather of the days shuffled inside 30 days; no weather. Learned likeness: one weight per input, fitted on pairs of the other cells only. usage: r2_analog.py fixed|learned|archive"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
import numba as nb
nb.set_num_threads(int(os.environ.get('FIOS', 2))); part = sys.argv[1]; rng = np.random.default_rng(18); p = pool(2); ns, D = p['e'].shape[:2]; f = folds(p['cell']); start = 120
@nb.njit(fastmath=True, parallel=True, cache=True)
def kernel(E, M, V, lag, half, inv2, kap, window, off):
    """kernel mean of past errors; V already scaled so that likeness = exp(-|dV|^2 / 2); off = first scored day inside E"""
    S, D, H = E.shape; out = np.zeros((S, D - off, H), np.float32); P = V.shape[3]
    for s in nb.prange(S):
        for d in range(off, D):
            for q in range(H):
                a = 0.; b = 0.
                for k in range(max(0, d - window), d - lag + 1):
                    if M[s, k, q] <= 0: continue
                    z = 0.
                    for j in range(P): z += (V[s, k, q, j] - V[s, d, q, j])**2
                    w = .5**((d - k) / half) * np.exp(-.5 * z * inv2); a += w * E[s, k, q]; b += w
                out[s, d - off, q] = a / (b + kap)
    return out
def load(names, years=(2,)):
    X = np.concatenate([columns(names, y) for y in years], 1); me, sd = np.nanmean(X, (0, 1, 2)), np.nanstd(X, (0, 1, 2)); return np.nan_to_num(np.clip((X - me) / sd, -5, 5)).astype(np.float32)
def errors(years=(2,)): L = [pool(y) for y in years]; u = np.concatenate([q['e'] / q['s'] for q in L], 1); m = np.isfinite(u); return np.where(m, np.clip(u, -3, 3), 0).astype(np.float32), m.astype(np.float32)
u2 = np.clip(p['e'] / p['s'], -3, 3); ok = np.isfinite(u2); keep = ok.copy(); keep[:, :start] = False; f8 = f[:, None, None]
def score(name, cols, say=True):
    """cols: list of [station, day of year 2, slot]"""
    X = np.stack(cols, -1); P = np.zeros(X.shape[:3], np.float32); co = []
    for k in range(5): t = keep & (f8 != k); b = np.linalg.lstsq(X[t].astype(np.float64), u2[t].astype(np.float64), rcond=None)[0]; P[f == k] = X[f == k] @ b; co.append(b)
    a = p['e'] - p['s'] * P; r = gain_pool(abs(p['e']), abs(a), p['cell'], keep)
    if say: q = gain_pool(crps(p['e'], p['s']), crps(a, p['s']), p['cell'], keep); show('H-R2 pool, ' + name, r, f"CRPS {q['ganho']:+.2f} better at {100 * r['melhoram']:.0f} % coefficients {np.mean(co, 0).round(2)}"); note('H-R2_pool_' + name, r, crps=q['ganho'])
    return r, P
SEVEN = ['cloud', 'gap', 'u', 'v', 'temp', 'dev_b', 'rad_6h']; two = lambda E, M, V, lag, half=45., window=150, off=0: [kernel(E, M, V, lag, half, 1 / 1.2**2, 1.5, window, off), kernel(E, M, V, lag, half, 1 / 2.5**2, 3., window, off)]
def shuffled(V): W = V.copy(); [W.__setitem__((s, j), V[s, rng.permutation(j)]) for s in range(len(V)) for j in (np.arange(k, min(k + 30, V.shape[1])) for k in range(0, V.shape[1], 30))]; return W
if part == 'fixed':
    V = load(SEVEN); E, M = errors(); [score(f'fixed likeness, errors {24 * g} h old', two(E, M, V, g)) for g in (1, 2, 3)]; Vs = shuffled(V); [score(f'placebo, weather of the days shuffled, {24 * g} h', two(E, M, Vs, g)) for g in (1, 3)]; score('no weather, same slot only', [kernel(E, M, V, 1, 45., 0., 1.5, 150, 0)])
if part == 'archive':
    V = load(SEVEN, (1, 2)); E, M = errors((1, 2)); [score(f'archive of up to {w} days, half-life {h:.0f} d', two(E, M, V, 1, h, w, 366)) for w, h in ((150, 45.), (365, 90.), (700, 200.), (700, 1000.))]
def table(names, year): return load(names, (year,))
WEATHER = [n for n in ALL if not n.startswith(('mem_', 'err_')) and n not in ('range', 'solar_hour', 'hour_sin', 'hour_cos', 'hour_sin2', 'hour_cos2')]
from scipy.optimize import minimize
def pairs(E, M, V, n=5000000, reach=150):
    ns, D, _ = E.shape; s, q, d, g = rng.integers(0, ns, n), rng.integers(0, 8, n), rng.integers(0, D, n), rng.integers(1, reach + 1, n); t = d + g; k = t < D; s, q, d, t, g = s[k], q[k], d[k], t[k], g[k]; k = (M[s, d, q] > 0) & (M[s, t, q] > 0); s, q, d, t, g = s[k], q[k], d[k], t[k], g[k]; dz = np.empty((len(s), V.shape[-1]), np.float32)
    for i in np.array_split(np.arange(len(s)), 20): dz[i] = np.minimum((V[s[i], d[i], q[i]] - V[s[i], t[i], q[i]])**2, 16)
    return s, E[s, d, q] * E[s, t, q], g, dz
def fit(z, w, g, it=60):
    """least squares of the product of two errors on amplitude x likeness: log amplitude, log half-life, square roots of the weights"""
    K, y, a, N = z.shape[1], w - w.mean(), g.astype(np.float32), len(w)
    def loss(x):
        A_, h, r = np.exp(x[0]), np.exp(x[1]), x[2:]; l = np.exp(-.5 * (z @ (r * r).astype(np.float32))) * .5**(a / h); m = l.mean(); res = y - A_ * (l - m); o = -2 * res / N; gl = o * A_ * l; return float((res**2).mean()), np.concatenate([[(o * A_ * (l - m)).sum(), (gl * a * np.log(2) / h).sum()], -(gl @ z) * r])
    return minimize(loss, np.r_[np.log(.03), np.log(60.), np.full(K, .15)], jac=True, method='L-BFGS-B', bounds=[(-6, 0), (np.log(10), np.log(2000))] + [(0, 3)] * K, options=dict(maxiter=it)).x
def learned(names, year, label):
    """out-of-region gain of the learned likeness; year 1 uses the errors of the year-1 networks"""
    global p, u2, ok, keep, ns, D
    p = pool(year); ns, D = p['e'].shape[:2]; u2 = np.clip(p['e'] / p['s'], -3, 3); ok = np.isfinite(u2); keep = ok.copy(); keep[:, :start] = False; V = table(names, year); E, M = errors((year,)); s, w, g, dz = pairs(E, M, V); out = [np.zeros((ns, D, 8), np.float32) for _ in range(2)]; W = []
    for c in range(5): t = f[s] != c; x = fit(dz[t], w[t], g[t]); W.append(np.r_[np.exp(x[:2]), x[2:]**2]); i = f == c; Vc = V[i] * x[2:].astype(np.float32); out[0][i] = kernel(E[i], M[i], Vc, 1, W[-1][1], 1., 1.5, 150, 0); out[1][i] = kernel(E[i], M[i], Vc, 1, W[-1][1], .25, 3., 150, 0)
    W = np.array(W); o = np.argsort(-W[:, 2:].mean(0)); print(f'{label}: amplitude', W[:, 0].round(3), 'half-life', W[:, 1].round(0), 'weights', {names[j]: round(float(W[:, 2 + j].mean()), 3) for j in o[:12]}, clock(), flush=True); score(f'{label}: learned likeness', out); base = two(E, M, V[..., [names.index(a) for a in SEVEN]], 1); score(f'{label}: fixed likeness', base); score(f'{label}: both', base + out); W_ = shuffled(V) * np.sqrt(W[:, 2:].mean(0)).astype(np.float32); score(f'{label}: placebo, learned likeness with shuffled weather', [kernel(E, M, W_, 1, W[:, 1].mean(), 1., 1.5, 150, 0), kernel(E, M, W_, 1, W[:, 1].mean(), .25, 3., 150, 0)])
if part == 'learned': learned(WEATHER, 2, 'year 2')
if part == 'year1': learned([n for n in WEATHER if 'aifs' not in n], 1, 'year 1, no AIFS for anybody')
if part == 'no_aifs': learned([n for n in WEATHER if 'aifs' not in n], 2, 'year 2 without the AIFS column')

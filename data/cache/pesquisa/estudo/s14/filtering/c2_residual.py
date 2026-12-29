"""Ceiling check 2 (read-only): what is left in the error after the network and its station memory?
Rows: year 1 only, 541 stations, each forecast by the frozen network that never saw its region (innov.npz of check 1); scored on days 120-364.

A  anatomy of the leftover error: correlation in time and in space, slow against fast parts, heavy tails
B  own past errors of the FINAL forecast (known 24 h back) and those of neighbours: linear, fitted on other 8-degree cells
C  trees fitted to the leftover error, two halves of the cells: z alone, then z plus one set of new columns.
   z alone against nothing = what any other scaling or bending of the present inputs could give; z + new against z alone = information the network lacks.
   'plain sums' is the calibration line: the queue measured +0.41 % for it in the real network; 'noise' is the zero line.
usage: c2_residual.py [divisor of the number of rows for the trees, default 6]"""
import json, os, sys, time, warnings
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); os.environ['NUMBA_CACHE_DIR'] = HERE + '/cache'
sys.path[:0] = [os.path.join(HERE, '..', '..'), os.path.join(HERE, '..', '..', 's11')]
import numpy as np, numba as nb, lightgbm as lgb
from scipy import stats
import arnes as A, piscina as Q, motor as MO, agn, history
warnings.simplefilter('ignore'); t0 = time.time(); DIV = int(sys.argv[1]) if len(sys.argv) > 1 else 6
clock = lambda: f'{time.time() - t0:.0f}s (cpu {time.process_time():.0f})'
I = np.load(HERE + '/innov.npz'); M, U, cell, ey = I['M'], I['U'], I['cell'], float(I['ey']); NS, ND, _ = M.shape; N = ND * 8
sd = I['SG'] * np.sqrt(1 + I['v']) * ey; e = np.where(M, (I['R'] - np.nan_to_num(I['m'])) * ey, np.nan); u = e / sd  # leftover error in C, and in units of its forecast spread
J = Q.info(); la, lo = J['lat'][U], J['lon'][U]; brazil = np.array([str(n)[0] == 'A' and str(n)[1:].isdigit() for n in J['nomes']])[U]; D = Q.km(la[:, None], lo[:, None], la[None], lo[None])

# ---- A
T = u[:, 60:].reshape(NS, -1); ok = np.isfinite(T); T0 = np.where(ok, T, 0); var = (T0**2).sum() / ok.sum()
acf = lambda k: (T0[:, :-k] * T0[:, k:]).sum() / (ok[:, :-k] & ok[:, k:]).sum() / var
print('A. correlation of the leftover error', {f'{3 * k} h' if k < 16 else f'{k // 8} d': round(float(acf(k)), 3) for k in (1, 2, 3, 4, 6, 8, 16, 24, 40, 80, 160, 240)})
r = np.array([1.] + [acf(k) for k in range(1, 8)])
def blocks(n):
    W = T.shape[1] // n; k = ok[:, :W * n].reshape(NS, W, n).sum(2); w = T0[:, :W * n].reshape(NS, W, n).sum(2) / np.maximum(k, 1); return np.where(k >= .7 * n, w, np.nan)
for n, name in ((8, 'one day'), (40, '5 days'), (80, '10 days'), (240, '30 days')):
    real = np.nanmean(blocks(n)**2) / var; pure = (1 + 2 * sum((1 - k / n) * r[k] for k in range(1, min(n, 8)))) / n
    print(f'   variance of the mean over {name}: {real:.4f} of one report; {pure:.4f} from the correlation below 24 h; slow part {real - pure:+.4f}')
for name, w in (('INMET', brazil), ('airports', ~brazil)):
    x = T[w][ok[w]]; x = x[::max(1, len(x) // 40000)]; nu, _, sc = stats.t.fit(x, floc=0)
    print(f'   {name}: sd {x.std():.3f}, Student t degrees {nu:.1f} scale {sc:.3f}, beyond 3 sd {100 * (abs(x) > 3).mean():.2f} %, beyond 5 sd {100 * (abs(x) > 5).mean():.3f} %')
print('   station variance of the standardised error, percentiles 5 25 50 75 95', np.percentile((T0**2).sum(1) / ok.sum(1), [5, 25, 50, 75, 95]).round(2))
for n, name in ((8, 'daily'), (80, '10-day')):
    w = blocks(n); g = np.isfinite(w); w = np.where(g, w, 0); w /= np.sqrt((w**2).sum(1, keepdims=True) / np.maximum(g.sum(1, keepdims=True), 1)); C = (w @ w.T) / np.maximum(g.astype(float) @ g.T, 1)
    print(f'   correlation of {name} means between stations, km:', {b: round(float(C[(D > a) & (D <= b)].mean()), 3) for a, b in ((1, 100), (100, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 20000))})
print('A done', clock(), flush=True)

# ---- B: only errors known 24 h before the target (neighbours 27 h, their clocks differ by up to 2 h)
F = u.reshape(NS, -1); g = np.isfinite(F); cs = np.cumsum(np.pad(np.where(g, F, 0), ((0, 0), (1, 0))), 1); cn = np.cumsum(np.pad(g, ((0, 0), (1, 0))), 1); i = np.arange(N)
def past(n, back=8, shrink=4.):
    b = np.clip(i - back + 1, 0, N); a = np.clip(i - back + 1 - n, 0, N); return (cs[:, b] - cs[:, a]) / (cn[:, b] - cn[:, a] + shrink)
own = [np.pad(np.where(g, F, 0), ((0, 0), (8, 0)))[:, :N], past(8), past(24), past(80), past(240)]
K = np.where((D > 1) & (D < 800), np.exp(-D / 250), 0); K /= np.maximum(K.sum(1, keepdims=True), .05); near = [K @ past(n, 9) for n in (8, 24, 80)]
d0 = 120; wk = (ND - d0) // 7; sel = np.zeros_like(g); sel[:, d0 * 8:(d0 + 7 * wk) * 8] = True; sel &= g; week = np.broadcast_to((i // 8 - d0) // 7, F.shape); E_, S_ = e.reshape(NS, -1), np.nan_to_num(sd.reshape(NS, -1))
uc, ci = np.unique(cell, return_inverse=True); fifth = np.random.default_rng(3).permutation(len(uc))[ci] % 5
def score(name, corr, base=0., keep=sel):
    ix = np.nonzero(keep)[0] * wk + week[keep]; f = lambda x: np.bincount(ix, np.abs(x[keep]), NS * wk).reshape(NS, wk); q = A.ganho_pool(f(E_ - base), f(E_ - corr), cell)
    print(f"{name:76s} MAE {q['ganho']:+.3f} % [{q['ic'][0]:+.3f}; {q['ic'][1]:+.3f}] better at {100 * q['melhoram']:.0f} % | {clock()}", flush=True)
def linear(cols):
    X = np.stack(cols, -1); P = np.zeros_like(F)
    for k in range(5): tr = fifth != k; m = sel & tr[:, None]; b = np.linalg.lstsq(X[m], np.clip(F[m], -4, 4), rcond=None)[0]; P[~tr] = X[~tr] @ b
    return P * S_, b.round(3).tolist()
for name, cols in (('own past errors of the final forecast', own), ('neighbours within 800 km', near), ('both', own + near)): P, b = linear(cols); score('B. linear: ' + name, P); print('     coefficients', b)

# ---- C
z_ = lambda k: np.asarray(np.load(f'{A.R}/explora_pool/{k}.npy', mmap_mode='r')[U, :ND * 24], np.float32); O = z_('obs'); at = A.atras
Z = dict(T=z_('Z_T'), RH=z_('Z_RH'), U=z_('Z_U'), V=z_('Z_V')); c_ = z_('Z_C'); Z.update(C=c_[..., 2], CG=c_[..., 1], SR=z_('Z_SR')[..., 0]); del c_; rain = z_('Z_P'); pr = z_('Z_PR')[..., 2]
Tm = np.nanmean(Z['T'], -1); sp = np.nanstd(Z['T'], -1); Td = MO.orvalho(Z['T'], Z['RH']); Tdm = np.nanmean(Td, -1); ws = np.nanmean(np.hypot(Z['U'], Z['V']), -1); cl, rad, uw, vw, gap = Z['C'], Z['SR'], Z['U'][..., 2], Z['V'][..., 2], Z['T'][..., 2] - Td[..., 2]; rm = history.mean_models(np.clip(rain, 0, 60)); print('fields ready', clock(), flush=True)
S = {'plain sums of the last 24-72 h (calibration, +0.41 % in the network)': list(np.moveaxis(history.plain(Z, rain, None, la, lo, J['elev'][U] if 'elev' in J else la * 0, None), -1, 0))}; del rain, Td
def clim(x, n=30):
    """mean and spread of the same hour over the n days before"""
    y = x.reshape(NS, ND, 24).astype(np.float64); f = np.isfinite(y); y0 = np.where(f, y, 0); c, q, k = (np.cumsum(np.pad(v, ((0, 0), (1, 0), (0, 0))), 1) for v in (y0, y0**2, f)); d = np.arange(ND); b = np.maximum(d - n, 0); m = np.maximum(k[:, d] - k[:, b], 1)
    mu = (c[:, d] - c[:, b]) / m; s = np.sqrt(np.maximum((q[:, d] - q[:, b]) / m - mu**2, 0)); mu[m < 10] = np.nan; s[m < 10] = np.nan; return mu.reshape(NS, -1), s.reshape(NS, -1)
def scaled(x, floor): mu, s = clim(x); return (x - mu) / (s + floor)
mT, sT = clim(Tm); S['inputs scaled by the station spread of the last 30 days, same hour'] = [sT, (Tm - mT) / (sT + .3), scaled(gap, .3), scaled(ws, .2), scaled(cl, 5.), scaled(rad, 10.), scaled(pr, .5), sp / (clim(sp)[0] + .1)]
def wave(x):
    """last 24 h split into mean, 24 h and 12 h waves (phase counted from now) and the fast rest"""
    a = [np.zeros_like(x) for _ in range(5)]
    for k in range(24):
        y = at(x, k) / 24; a[0] += y
        for n in (1, 2): w = 2 * np.pi * n * k / 24; a[2 * n - 1] += 2 * np.float32(np.cos(w)) * y; a[2 * n] += 2 * np.float32(np.sin(w)) * y
    return a
m24, a1, b1, a2, b2 = wave(Tm); S['last 24 h of the temperature forecast as mean + 24 h + 12 h waves + rest'] = [Tm - m24, a1, b1, np.hypot(a1, b1), np.hypot(a2, b2), Tm - m24 - a1 - a2, m24 - at(m24, 24), m24 - at(m24, 240)]
S['3 h changes of wind, cloud, dryness, sun and pressure'] = [uw - at(uw, 3), vw - at(vw, 3), cl - at(cl, 3), gap - at(gap, 3), rad - at(rad, 3), pr - at(pr, 3), at(Tm, 3) - at(Tm, 6)]
fwd = lambda x, k: np.pad(x[:, k:], ((0, 0), (0, k)), constant_values=np.nan); S['next 1 and 3 h of the forecast'] = [fwd(Tm, 1) - Tm, fwd(Tm, 3) - Tm, fwd(uw, 3) - uw, fwd(vw, 3) - vw, fwd(cl, 3) - cl, fwd(gap, 3) - gap, fwd(rad, 3) - rad, fwd(pr, 3) - pr]
mem = lambda x, hl: np.stack([agn.memoria(x[j].astype(np.float64), 24, hl)[0] for j in range(NS)]); day = lambda x: A.media_nan([at(x, 24 + j) for j in range(24)], 8)
S['station errors of dew point, wind, pressure and rain, 24 h back and older'] = [f(x) for x in (O[..., 1] - Tdm, O[..., 2] - ws, O[..., 5] - pr) for f in (day, lambda x: mem(x, 3.), lambda x: mem(x, 12.))] + [day(O[..., 8] - rm), day(O[..., 8]), day(at(O[..., 8], 24))]
S['weather now minus the same hour yesterday'] = [x - at(x, 24) for x in (cl, gap, uw, vw, ws, rad, sp)]
@nb.njit(cache=True)
def analog(E, V, half, kap):
    """mean of the station's errors at the same hour of past days; weight = recency x likeness of the forecast weather. E[s,d,q], V[s,d,q,k] in units of its width"""
    S1, D1, H1 = E.shape; out = np.zeros((S1, D1, H1), np.float32); n = np.zeros((S1, D1, H1), np.float32)
    for s in range(S1):
        for d in range(D1):
            for q in range(H1):
                a = b = 0.
                for k in range(max(0, d - 90), d):
                    x = E[s, k, q]
                    if not np.isfinite(x): continue
                    z = 0.
                    for j in range(V.shape[3]): z += (V[s, k, q, j] - V[s, d, q, j])**2
                    w = .5**((d - k) / half) * np.exp(-.5 * z); a += w * x; b += w
                out[s, d, q] = a / (b + kap); n[s, d, q] = b
    return out, n
ph = np.arange(NS) % 20 % 3; slot = lambda x: np.stack([x[j, ph[j]::3][:N] for j in range(NS)]).reshape(NS, ND, 8); raw = np.where(M, (I['R'] + I['F']) * ey, np.nan).astype(np.float32); LIKE = np.nan_to_num(np.stack([slot(x) / c for x, c in ((cl, 40.), (gap, 5.), (uw, 4.), (vw, 4.), (Tm, 6.))], -1))
an1, n1 = analog(raw, LIKE, 30., 2.); an2, _ = analog(e.astype(np.float32), LIKE, 30., 2.); S['errors of past days with similar weather (raw and final forecast)'] = [an1.reshape(NS, -1), n1.reshape(NS, -1), an2.reshape(NS, -1)]
def quantile(x, q): s = np.sort(x, 0); n = np.isfinite(x).sum(0); return np.where(n > 0, np.take_along_axis(s, np.maximum(np.round(q * (n - 1)), 0).astype(int)[None], 0)[0], np.nan).reshape(NS, -1)
back = np.stack([np.concatenate([np.full((NS, k, 8), np.nan, np.float32), raw[:, :ND - k]], 1) for k in range(1, 16)]); S['medians and spread of the recent errors, same hour (robust averages)'] = [quantile(back[:5], .5), quantile(back, .5), quantile(back, .75) - quantile(back, .25)]; del back
S['own past errors of the FINAL forecast'] = own; S['neighbours within 800 km'] = near; rng = np.random.default_rng(0); S['noise (zero line)'] = [rng.standard_normal((NS, ND * 24)).astype(np.float32) for _ in range(8)]; print('columns ready', clock(), flush=True)

d = f'{A.R}/linhas_pool/cru_temp_p3/'; s, h = np.load(d + 's.npy'), np.load(d + 'h.npy'); pos = np.full(s.max() + 1, -1); pos[U] = np.arange(NS); rows = np.flatnonzero((h < ND * 24) & (h >= 60 * 24)); rows = np.sort(rng.choice(rows, len(rows) // DIV, replace=False)); a, hh = pos[s[rows]], h[rows]; assert (hh % 3 == ph[a]).all()
t = hh // 24 * 8 + hh % 24 // 3; y = np.clip(F[a, t], -4, 4); assert np.isfinite(y).all(); X = np.asarray(np.load(d + 'X.npy', mmap_mode='r')[rows]); keep = np.zeros_like(sel); keep[a, t] = True; keep &= sel; print(f'{len(rows)} rows', clock(), flush=True)
half = (np.random.default_rng(4).permutation(len(uc)) % 2)[ci][a]; par = dict(objective='regression', learning_rate=.08, num_leaves=31, min_data_in_leaf=200, lambda_l2=5., feature_fraction=.5, bagging_fraction=.6, bagging_freq=1, max_bin=63, verbosity=-1, num_threads=int(os.environ.get('FIOS', '2')), seed=1, force_row_wise=True)
def trees(E):
    P = np.zeros_like(F); G = X if E is None else np.concatenate([X, E], 1)
    for k in (0, 1): tr = half == k; m = lgb.train(par, lgb.Dataset(G[tr], y[tr]), 80); P[a[~tr], t[~tr]] = m.predict(G[~tr], num_threads=par['num_threads'])
    return P * S_
pick = lambda c: np.stack([x[a, hh] if x.shape[1] == ND * 24 else x[a, t] for x in c], -1).astype(np.float32); B0 = trees(None); score('C. trees on z alone, against no correction', B0, keep=keep); ALL = []
for name, c in S.items():
    E = pick(c); P = trees(E); score('C. z + ' + name, P, base=B0, keep=keep)
    if name.startswith('next'):
        same = np.zeros_like(keep); q = hh % 6 < 3; same[a[q], t[q]] = True; score('      same, only hours whose next 3 h come from the same run (honest)', P, base=B0, keep=keep & same); score('      same, the other hours (looks ahead)', P, base=B0, keep=keep & ~same)
    elif not name.startswith('noise'): ALL.append(E)
score('C. z + every set above together (without next hours and noise)', trees(np.concatenate(ALL, 1)), base=B0, keep=keep); print('total', clock())

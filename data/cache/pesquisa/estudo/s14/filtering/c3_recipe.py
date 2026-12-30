"""Ceiling check 3 (read-only): the closed-form pieces together, without any new training, and a better noise model. Same rows and frozen networks as check 1.
1  memory with Student-t hour weights at three half-lives, averaged with weights from their own recent errors
2  second pass: feedback of the FINAL forecast's own past errors. Five averages (that hour, 1, 3, 10, 30 days) and a kernel mean over past days with similar
   weather at the same hour (station function in weather space). Few shared coefficients, fitted on other 8-degree cells; errors known 24, 48 or 72 h back
3  spread: one shared factor; a factor per station from its own standardised errors (inverse-gamma mean); a factor for the last days; Student-t shape
The memory and the spread factors use whole days <= D-2; the feedback uses reports up to exactly 24 (48, 72) h before the target."""
import sys, os
sys.dont_write_bytecode = True
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'c1_memory.py')).read(); src = src[:src.index('def crps(')]
NAMES = ('cloud', 'gap', 'u', 'v', 'temp', 'dev_b', 'rad_6h'); src = src.replace('del Zr;', "nz = json.load(open(d + 'nomes.json')); LK = np.zeros((NS, ND, 8, len(NAMES)), np.float32); LK[a, dd, q] = Zr[:, [nz.index(n) for n in NAMES]]; del Zr;"); assert 'LK[a, dd, q]' in src; exec(compile(src, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'c1_memory.py'), 'exec'))
from scipy import stats, special, optimize
clock = lambda: f'{time.time() - t0:.0f}s (cpu {time.process_time():.0f})'; I = np.load(HERE + '/innov.npz'); m0, v0 = np.nan_to_num(I['m']), I['v']; ok = M > 0; assert np.allclose(I['R'], R)
D0 = 120; W = (ND - D0) // 7; sel = ok.copy(); sel[:, :D0] = False; sel[:, D0 + 7 * W:] = False; ix = np.nonzero(sel)[0] * W + (np.nonzero(sel)[1] - D0) // 7; cel_ = cell[keep]; uc, ci = np.unique(cel_, return_inverse=True); fifth = np.random.default_rng(3).permutation(len(uc))[ci] % 5
f = lambda x: np.bincount(ix, x[sel], NS * W).reshape(NS, W); I8 = np.eye(8)
def crps_t(y, s, nu):
    z = y / s; B = special.beta; return s * (z * (2 * stats.t.cdf(z, nu) - 1) + 2 * stats.t.pdf(z, nu) * (nu + z**2) / (nu - 1) - 2 * np.sqrt(nu) / (nu - 1) * B(.5, nu - .5) / B(.5, nu / 2)**2)
x_ = np.linspace(-60, 60, 400001); print('check of the Student-t score, formula and integral', crps_t(np.array([1.3]), np.array([.7]), 7.5).round(5), (np.sum((stats.t.cdf(x_ / .7, 7.5) - (x_ >= 1.3))**2) * (x_[1] - x_[0])).round(5))
S0 = SG * np.sqrt(1 + v0); LA0, LC0 = f(np.abs(R - m0)), f(A.crps_normal(R - m0, 0 * R, S0)); print(f'MAE {ey * LA0.sum() / sel.sum():.4f} C, CRPS {ey * LC0.sum() / sel.sum():.4f} C', clock(), flush=True)
def show(name, m, s=None, nu=None):
    r = R - m; s = S0 if s is None else s; c = A.crps_normal(r, 0 * r, s) if nu is None else crps_t(r, s, nu); x, y_ = A.ganho_pool(LA0, f(np.abs(r)), cel_), A.ganho_pool(LC0, f(c), cel_); k = stats.norm.ppf([.9, .975]) if nu is None else stats.t.ppf([.9, .975], nu); cov = [100 * (np.abs(r) < q * s)[sel].mean() for q in k]
    print(f"{name:70s} MAE {x['ganho']:+.3f} % [{x['ic'][0]:+.3f}; {x['ic'][1]:+.3f}] better at {100 * x['melhoram']:.0f} % | CRPS {y_['ganho']:+.3f} % [{y_['ic'][0]:+.3f}; {y_['ic'][1]:+.3f}] | in the 80 and 95 % bands {cov[0]:.1f} {cov[1]:.1f} | {clock()}", flush=True)
# 1
run = lambda K, g, nu, sg=SG: tuple(np.nan_to_num(x) for x in memory(PH[..., :p], R, sg, M, gam if g is None else np.full(NS, .5**(1 / g)), kap * K, nu, 0., I8, False, 2, False)[:2])
rob = [run(2., g, 8.) for g in (18., None, 165.)]; show('1. Student-t 8 weights x2, half-life as trained', rob[1][0], SG * np.sqrt(1 + rob[1][1]))
E3 = np.stack([np.where(ok, np.abs(R - x[0]), 0).sum(2) for x in rob], -1); acc = np.zeros((NS, 3)); wt = np.full((NS, ND, 3), 1 / 3)
for t in range(2, ND): acc = acc * .5**(1 / 30) + E3[:, t - 2]; z = -.3 * acc; z -= z.max(1, keepdims=True); wt[:, t] = np.exp(z) / np.exp(z).sum(1, keepdims=True)
m1, v1 = (sum(wt[:, :, None, i] * x[j] for i, x in enumerate(rob)).astype(np.float32) for j in (0, 1)); S1 = SG * np.sqrt(1 + v1); show('1. the same at 18, 55 and 165 days, weighed by recent errors', m1, S1)
# 2
@nb.njit(fastmath=True, cache=True)
def similar(E, M, V, lag, half, wid, kap):
    """kernel mean of the station's standardised errors at the same hour, days <= D-lag; weight = recency x likeness of the forecast weather; shrunk to 0 by kap pseudo-days"""
    S, D, H = E.shape; out = np.zeros((S, D, H), np.float32)
    for s in range(S):
        for d in range(D):
            for q in range(H):
                if M[s, d, q] <= 0: continue
                a = b = 0.
                for k in range(max(0, d - 150), d - lag + 1):
                    if M[s, k, q] <= 0: continue
                    z = 0.
                    for j in range(V.shape[3]): z += (V[s, k, q, j] - V[s, d, q, j])**2
                    w = .5**((d - k) / half) * np.exp(-.5 * z / wid**2); a += w * E[s, k, q]; b += w
                out[s, d, q] = a / (b + kap)
    return out
def feedback(m, s, lag, sets):
    u = np.where(ok, np.clip((R - m) / s, -3, 3), 0).astype(np.float32); x = u.reshape(NS, -1); n_ = ok.reshape(NS, -1); N = x.shape[1]; i = np.arange(N); back = 8 * lag; cs, cn = (np.cumsum(np.pad(y_.astype(np.float64), ((0, 0), (1, 0))), 1) for y_ in (x, n_))
    def past(n): b = np.clip(i - back + 1, 0, N); a_ = np.clip(i - back + 1 - n, 0, N); return (cs[:, b] - cs[:, a_]) / (cn[:, b] - cn[:, a_] + 4.)
    C = [np.pad(x, ((0, 0), (back, 0)))[:, :N], past(8), past(24), past(80), past(240)] if 'recent' in sets else []
    if 'similar' in sets: C += [similar(u, M, LK, lag, 45., 1.2, 1.5).reshape(NS, -1), similar(u, M, LK, lag, 45., 2.5, 3.).reshape(NS, -1)]
    X = np.stack(C, -1); P = np.zeros_like(x); g = sel.reshape(NS, -1); B = []
    for k in range(5): tr = fifth != k; q = g & tr[:, None]; b = np.linalg.lstsq(X[q], x[q], rcond=None)[0]; P[~tr] = X[~tr] @ b; B.append(b)
    return P.reshape(NS, ND, 8).astype(np.float32) * s, np.mean(B, 0)
co = {}
for tag, m, s in (('memory as trained', m0, S0), ('memory of 1', m1, S1)):
    for sets in (('recent',), ('similar',), ('recent', 'similar')) if tag.endswith('trained') else (('recent', 'similar'),):
        for lag in (1, 2, 3) if len(sets) == 2 else (1,): P, b = feedback(m, s, lag, sets); co[f'{tag}|{lag}|{len(sets)}'] = b; show(f"2. {tag} + own past errors ({' + '.join(sets)}), {24 * lag} h back", m + P, s); print('      coefficients', b.round(3).tolist()); mf = m + P if lag == 1 else mf
np.savez(HERE + '/feedback.npz', **{k.replace(' ', '_').replace('|', '__'): v for k, v in co.items()})
# 3: spread around the mean of 1 + 2; every factor fitted on other cells
u2 = np.where(ok, ((R - mf) / S1)**2, 0); a2 = np.minimum(u2, 9).sum(2); n2 = ok.sum(2)
def scale(hl, n0):
    s_, n_ = np.zeros(NS), np.zeros(NS); out = np.ones((NS, ND), np.float32); g = .5**(1 / hl)
    for t in range(2, ND): s_ = g * s_ + a2[:, t - 2]; n_ = g * n_ + n2[:, t - 2]; out[:, t] = np.sqrt((n0 + s_) / (n0 + n_))
    return out
long, short = scale(60, 60.), scale(1.5, 8.); r = R - mf; rows = np.flatnonzero(sel.ravel()); sub = np.random.default_rng(0).choice(rows, 120000, replace=False); cell_of = fifth[sub // (ND * 8)]
def fitted(cols, nu=None):
    L = [np.repeat(np.log(c)[:, :, None], 8, 2) for c in cols]; s = np.zeros_like(S1); par = []
    for k in range(5):
        q = sub[cell_of != k]; Lq = np.stack([np.ones(len(q))] + [x.ravel()[q] for x in L], -1); rq, sq = r.ravel()[q], S1.ravel()[q]; loss = lambda b: (A.crps_normal(rq, 0 * rq, sq * np.exp(Lq @ b)) if nu is None else crps_t(rq, sq * np.exp(Lq @ b), nu)).mean(); b = optimize.minimize(loss, np.zeros(Lq.shape[1]), method='Nelder-Mead', options=dict(xatol=3e-3, fatol=1e-7, maxiter=80)).x; par.append(b); w = fifth == k; s[w] = S1[w] * np.exp(b[0] + sum(c * x[w] for c, x in zip(b[1:], L)))
    return s, np.mean(par, 0).round(3).tolist()
for name, cols, nu in (('one shared factor', (), None), ('one shared factor, Student t 8', (), 8.), ('factor of the station (60 days)', (long,), None), ('factor of the station and of the last days', (long, short), None), ('the same, Student t 8', (long, short), 8.)): s, b = fitted(cols, nu); show('3. spread: ' + name, mf, s, nu); print('      coefficients', b)
# the station factor inside the memory: a noisy station learns more slowly
rho_ = long[:, :, None]; q = run(2., None, 8., SG * rho_); show('4. station factor also inside the memory (compare with line 1)', q[0], SG * rho_ * np.sqrt(1 + q[1])); print('total', clock())

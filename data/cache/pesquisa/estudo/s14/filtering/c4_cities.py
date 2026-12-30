"""Ceiling check 4 (read-only): days 1-3, year 1 only (before 2025-02-01), frozen network that never saw the 14 cities (s8/mc_cru_temp_base_s1_8784.pt).
1  the site error is nearly the same at every lead, the weather noise is smallest at 0-6 h: is it better to learn the station from its 0-6 h or day-1 errors?
2  second pass of check 3 (feedback of the final forecast's own errors, similar-weather days) with the coefficients fitted on the pool, never on the cities
3  new columns at days 1-3, small linear correction fitted on other 8-degree cells (71 stations + 14 cities, Oct 2024 - Jan 2025):
   deviation of each model averaged over the last 24 h (slow part) next to its deviation now (fast part), tendency of the next 3 h from the run one day older
0  control of the similar-weather kernel at the 541 pool stations (0-6 h): the same kernel without weather, and with the weather of the days shuffled
Issue rule everywhere: for lead index l only reports up to 24(l+1) h before the target hour (whole days <= D-(l+2) in the memory)."""
import json, os, sys, time, warnings
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); os.environ['NUMBA_CACHE_DIR'] = HERE + '/cache'; sys.path[:0] = [os.path.join(HERE, '..', '..'), os.path.join(HERE, '..', '..', 's8')]
import numpy as np, numba as nb, torch
import arnes as A, crua, agn, piscina as Q
warnings.simplefilter('ignore'); torch.set_num_threads(int(os.environ.get('FIOS', '2'))); t0 = time.time(); clock = lambda: f'{time.time() - t0:.0f}s (cpu {time.process_time():.0f})'
NH = A.hora(2025, 2, 1); ND = NH // 24; n0 = np.nan_to_num
@nb.njit(fastmath=True, cache=True)
def similar(E, M, V, Vt, lag, half, wid, kap):
    """kernel mean over past days (<= D-lag) with similar weather at the same hour; V: weather of the past errors, Vt: forecast weather of the target"""
    S, D, H = E.shape; out = np.zeros((S, D, H), np.float32)
    for s in range(S):
        for d in range(D):
            for q in range(H):
                a = b = 0.
                for k in range(max(0, d - 150), d - lag + 1):
                    if M[s, k, q] <= 0: continue
                    z = 0.
                    for j in range(V.shape[3]): z += (V[s, k, q, j] - Vt[s, d, q, j])**2
                    w = .5**((d - k) / half) * np.exp(-.5 * z / wid**2); a += w * E[s, k, q]; b += w
                out[s, d, q] = a / (b + kap)
    return out
# ---- 0
I = np.load(HERE + '/innov.npz'); M0 = I['M']; NS = len(M0); s0 = I['SG'] * np.sqrt(1 + I['v']); e0_ = np.where(M0, I['R'] - n0(I['m']), 0); u0_ = np.clip(e0_ / s0, -3, 3).astype(np.float32); dd_ = f'{A.R}/linhas_pool/cru_temp_p3/'; s_i, h_i = np.load(dd_ + 's.npy'), np.load(dd_ + 'h.npy'); nm = json.load(open(dd_ + 'nomes.json')); r_i = np.flatnonzero(h_i < ND * 24); ps = np.full(s_i.max() + 1, -1); ps[I['U']] = np.arange(NS)
jp = [nm.index(n) for n in ('cloud', 'gap', 'u', 'v', 'temp', 'dev_b', 'rad_6h')]; xx = np.asarray(np.load(dd_ + 'X.npy', mmap_mode='r')[r_i[0]:r_i[-1] + 1])[r_i - r_i[0]][:, jp]; V0 = np.zeros((NS, ND, 8, 7), np.float32); V0[ps[s_i[r_i]], h_i[r_i] // 24, h_i[r_i] % 24 // 3] = n0(np.clip((xx - np.nanmean(xx, 0)) / np.nanstd(xx, 0), -5, 5)); del xx
rs = np.random.default_rng(7); Vs = V0.copy()
for s in range(NS):
    for k in range(0, ND, 30): j = np.arange(k, min(k + 30, ND)); Vs[s, j] = V0[s, rs.permutation(j)]
uc0, ci0 = np.unique(I['cell'], return_inverse=True); f5 = np.random.default_rng(3).permutation(len(uc0))[ci0] % 5; W0 = (ND - 120) // 7; k0 = M0.copy(); k0[:, :120] = False; k0[:, 120 + 7 * W0:] = False; sm = lambda x, k: np.bincount(np.nonzero(k)[0] * W0 + (np.nonzero(k)[1] - 120) // 7, np.abs(x)[k], NS * W0).reshape(NS, W0); Mf = M0.astype(np.float32); clean = k0.copy(); clean[np.arange(NS) % 20 % 3 != 0] = False; clean[:, :, 1::2] = False  # hours 00/06/12/18 UTC: no model value comes from a run started after the target
for name, C_ in (('real weather', lambda: [similar(u0_, Mf, V0, V0, 1, 45., 1.2, 1.5), similar(u0_, Mf, V0, V0, 1, 45., 2.5, 3.)]), ('weather of the days shuffled', lambda: [similar(u0_, Mf, Vs, Vs, 1, 45., 1.2, 1.5), similar(u0_, Mf, Vs, Vs, 1, 45., 2.5, 3.)]), ('no weather, same-hour mean only', lambda: [similar(u0_, Mf, V0, V0, 1, 45., 1e6, 1.5)])):
    X_ = np.stack(C_(), -1); P_ = np.zeros_like(u0_)
    for k in range(5): q = k0 & (f5 != k)[:, None, None]; b_ = np.linalg.lstsq(X_[q], u0_[q], rcond=None)[0]; P_[f5 == k] = X_[f5 == k] @ b_
    r, q = (A.ganho_pool(sm(e0_, k), sm(e0_ - s0 * P_, k), I['cell']) for k in (k0, clean)); print(f"0. pool, 0-6 h, similar-day kernel, {name:32s} {r['ganho']:+.3f} % [{r['ic'][0]:+.3f}; {r['ic'][1]:+.3f}] better at {100 * r['melhoram']:.0f} % | only 00/06/12/18 UTC, {q['estacoes']} stations {q['ganho']:+.3f} % [{q['ic'][0]:+.3f}; {q['ic'][1]:+.3f}] | {clock()}", flush=True)
del V0, Vs, I
ck = torch.load('s8/mc_cru_temp_base_s1_8784.pt', map_location='cpu', weights_only=False); E, me, dp, ey = ck['est'], np.asarray(ck['me']), np.asarray(ck['dp']), float(ck['ey']); g, kap = float(np.exp(-np.exp(E['ltx'].item()))), float(np.exp(E['lka'].item()))
def net(x):
    z = torch.from_numpy(n0(np.clip((x - me) / dp, -5, 5)).astype(np.float32)).reshape(-1, x.shape[-1]); si = torch.nn.functional.silu; S = x.shape[0]
    with torch.no_grad(): w = si(z @ E['c1.weight'].T + E['c1.bias']); w = w + si(w @ E['c2.weight'].T + E['c2.bias']); o = w @ E['sai.weight'].T + E['sai.bias']; l = z @ E['lin.weight'].T + E['lin.bias']; return (o[:, 0] + l[:, 0]).numpy().reshape(S, ND, 24), (o[:, 2:] + l[:, 1:]).numpy().reshape(S, ND, 24, -1), (torch.nn.functional.softplus(o[:, 1] + .5413) + .05).numpy().reshape(S, ND, 24)
@nb.njit(fastmath=True, cache=True)
def solve(Fs, Rs, Ws, Ft, g, delay):
    """memory from the source rows (weights Ws, 0 = missing) of days <= D-delay, applied to the target rows of day D"""
    S, D, H, p = Fs.shape; H2 = Ft.shape[2]; m = np.zeros((S, D, H2), np.float32); v = np.zeros((S, D, H2), np.float32)
    for s in range(S):
        A_ = np.zeros((p, p)); b = np.zeros(p); L = np.zeros((p, p)); c = np.zeros(p); x = np.zeros(p)
        for t in range(D):
            for i in range(p):
                b[i] *= g
                for j in range(i + 1): A_[i, j] *= g
            e = t - delay
            if e >= 0:
                for h in range(H):
                    w = Ws[s, e, h]
                    if w <= 0: continue
                    for i in range(p):
                        wi = w * Fs[s, e, h, i]; b[i] += wi * Rs[s, e, h]
                        for j in range(i + 1): A_[i, j] += wi * Fs[s, e, h, j]
            for i in range(p):
                for j in range(i + 1):
                    z = A_[i, j] + (1. if i == j else 0.)
                    for k in range(j): z -= L[i, k] * L[j, k]
                    L[i, j] = np.sqrt(z) if i == j else z / L[j, j]
            for i in range(p):
                z = b[i]
                for k in range(i): z -= L[i, k] * c[k]
                c[i] = z / L[i, i]
            for h in range(H2):
                a = 0.; q = 0.
                for i in range(p):
                    z = Ft[s, t, h, i]
                    for k in range(i): z -= L[i, k] * x[k]
                    x[i] = z / L[i, i]; a += x[i] * c[i]; q += x[i]**2
                m[s, t, h] = a; v[s, t, h] = q
    return m, v
class Places:
    """network outputs, errors and same-lead memory of a set of stations at days 1-3"""
    def __init__(s, X, an, y):
        s.S = len(y); s.X = X; s.an = an.reshape(s.S, ND, 24, 3); s.Y = y.reshape(s.S, ND, 24); s.B = [net(X[:, :, l]) for l in range(3)]; s.R = [(s.Y - s.an[..., l]) / ey - s.B[l][0] for l in range(3)]
        q = [s.mem(l, [s.src(l)]) for l in range(3)]; s.m = [x[0] for x in q]; s.s = [s.B[l][2] * np.sqrt(1 + q[l][1]) for l in range(3)]; s.base = s.out(s.m)
    def src(s, l, K=1., rob=0.): r = s.R[l]; w = np.where(np.isfinite(r), kap * K / 3 / s.B[l][2]**2, 0.); w = w * n0((rob + 1) / (rob + ((r - s.m[l]) / s.s[l])**2)) if rob else w; return s.B[l][1], r, w
    def mem(s, l, src, gg=g, B=None): F_, R_, W_ = (np.concatenate([q[i] for q in src], 2) for i in (0, 1, 2)); return solve(F_.astype(np.float32), n0(R_).astype(np.float32), W_.astype(np.float32), (B or s.B)[l][1].astype(np.float32), gg, l + 2)
    def out(s, m, B=None): return np.stack([s.an[..., l] + ey * ((B or s.B)[l][0] + m[l]) for l in range(3)], -1)
C = np.load('s5/cid_cru_temp.npz'); names = list(C['nomes']); N = list(ck['N']); assert names == N; c = Places(C['X'][:, :NH], C['an'][:, :NH], C['y'][:, :NH]); err = lambda P, Y=None: np.abs((c.Y if Y is None else Y)[..., None] - P)
d0 = 60; print('kappa', round(kap, 2), 'half-life', round(np.log(2) / -np.log(g)), 'd | MAE at days 1-3: plain mean', np.nanmean(err(c.an)[:, d0:], (0, 1, 2)).round(3), 'network', np.nanmean(err(c.out([0, 0, 0]))[:, d0:], (0, 1, 2)).round(3), 'with memory', np.nanmean(err(c.base)[:, d0:], (0, 1, 2)).round(3), clock(), flush=True)
def show(name, P):
    a, b = (err(q)[:, d0:].reshape(14, -1, 3) for q in (c.base, P)); r = A.ganho_t(a, b); br = A.ganho_t(a, b, cid=list(range(4))); ld = [A.ganho_t(a[..., l:l + 1], b[..., l:l + 1])['ganho'] for l in range(3)]; print(f"{name:72s} all {r['ganho']:+.2f} % {r['ic']} | days 1, 2, 3 {ld} | Brazil {br['ganho']:+.2f} % {br['ic']} | {clock()}", flush=True); return P
# ---- 1: the 0-6 h table of the same cities, same function as the pool
p_ = f'{A.R}/explora/'; ld_ = lambda k: np.asarray(np.load(p_ + k + '.npy', mmap_mode='r')[:14, :NH]); ex = json.load(open(p_ + 'pontos.json'))['extras']; zx = np.load(p_ + 'Z_X.npy', mmap_mode='r')[:14, :NH]; q_ = lambda n: np.asarray(zx[..., ex.index(n)], np.float32); zc = ld_('Z_C'); obs = np.load(f'{A.R}/explora_ms/obs.npy')[:, :NH]
Z0 = dict(T=ld_('Z_T'), RH=ld_('Z_RH'), U=ld_('Z_U'), V=ld_('Z_V'), G=ld_('Z_G'), PR=ld_('Z_PR'), C=zc[..., 2], CG=zc[..., 1], SR=q_('dwd_icon/direct_radiation') + q_('dwd_icon/diffuse_radiation'), CAPE=q_('ncep_gfs025/cape'))
X0, N0, a0, _, y0 = crua.atributos_crus('temp', Z0, A.LAT, A.LON, obs, 24); assert N0 == names and np.allclose(n0(y0), n0(c.Y.reshape(14, -1))); f0 = net(X0); r0 = (c.Y - a0.reshape(14, ND, 24)) / ey - f0[0]
m00, v00 = solve(f0[1].astype(np.float32), n0(r0).astype(np.float32), np.where(np.isfinite(r0), kap / 3 / f0[2]**2, 0).astype(np.float32), f0[1].astype(np.float32), g, 2); s00 = f0[2] * np.sqrt(1 + v00); print('0-6 h: MAE of the plain mean, network with memory', np.nanmean(np.abs(c.Y.reshape(14, -1) - a0)[:, d0 * 24:]).round(3), (ey * np.nanmean(np.abs(r0 - m00)[:, d0:])).round(3), clock(), flush=True)
near = lambda K=1.: (f0[1], r0, np.where(np.isfinite(r0), kap * K / 3 / f0[2]**2, 0.)); L3 = range(3)
show('1. memory learns from day-1 errors at every lead', c.out([c.mem(l, [c.src(0)])[0] for l in L3])); show('1. memory learns from 0-6 h errors at every lead', c.out([c.mem(l, [near()])[0] for l in L3]))
show('1. memory learns from both, 0-6 h and same lead, half weight each', c.out([c.mem(l, [near(.5), c.src(l, .5)])[0] for l in L3])); show('1. the same, full weight each', c.out([c.mem(l, [near(1.), c.src(l, 1.)])[0] for l in L3]))
def swap(l, src):
    """the error inputs of the network recomputed from the errors of another forecast, same cut-off"""
    r = c.Y.reshape(14, -1) - src; L = 24 * (l + 1); x = c.X[:, :, l].copy(); put = lambda k, v: x.__setitem__((..., names.index(k)), v)
    for hl in (3, 12, 40): z = [agn.memoria(r[i], L, float(hl)) for i in range(14)]; put(f'mem_h{hl}', np.stack([a for a, _, _ in z])); put(f'mem_all{hl}', np.stack([b for _, _, b in z]))
    put('err_size', np.stack([agn.memoria(np.abs(r[i]), L, 20.)[0] for i in range(14)])); put('err_day', A.media_nan([A.atras(r, L + j) for j in range(24)], 8)); return x
print('   check of the recomputed inputs, largest difference', float(np.nanmax(np.abs(swap(1, C['an'][:, :NH, 1]) - c.X[:, :, 1])[:, 1440:])))
for tag, src in (('day-1', C['an'][:, :NH, 0]), ('0-6 h', a0)):
    B = [net(swap(l, src)) for l in L3]; rq = [(c.Y - c.an[..., l]) / ey - B[l][0] for l in L3]; own = lambda l, K=1.: (B[l][1], rq[l], np.where(np.isfinite(rq[l]), kap * K / 3 / B[l][2]**2, 0.))
    show(f'1. error INPUTS from {tag} errors, memory from the same lead', c.out([c.mem(l, [own(l)], B=B)[0] for l in L3], B)); show(f'1. error INPUTS from {tag} errors, memory from 0-6 h and same lead', c.out([c.mem(l, [near(.75), own(l, .75)], B=B)[0] for l in L3], B))
# ---- 2: second pass with the coefficients of the pool
W = {k: np.load(HERE + '/feedback.npz')[f'memory_as_trained__{k}__2'] for k in (1, 2, 3)}; jj = [names.index(n) for n in ('cloud', 'gap', 'u', 'v', 'temp', 'dev_b', 'rad_6h')]; like = lambda x: n0(np.clip((x[..., jj] - me[jj]) / dp[jj], -5, 5)).astype(np.float32).reshape(-1, ND, 24, len(jj))
def second(u, V, l):
    ok = np.isfinite(u); u = np.where(ok, np.clip(u, -3, 3), 0).astype(np.float32); x, n_ = u.reshape(14, -1), ok.reshape(14, -1); i = np.arange(x.shape[1]); back = 24 * (l + 1); cs, cn = (np.cumsum(np.pad(y_.astype(np.float64), ((0, 0), (1, 0))), 1) for y_ in (x, n_))
    def past(n): b = np.clip(i - back + 1, 0, len(i)); a_ = np.clip(i - back + 1 - 24 * n, 0, len(i)); return (cs[:, b] - cs[:, a_]) / (cn[:, b] - cn[:, a_] + 12.)
    Vt = like(c.X[:, :, l]); F_ = [np.pad(x, ((0, 0), (back, 0)))[:, :len(i)], past(1), past(3), past(10), past(30), similar(u, ok.astype(np.float32), V, Vt, l + 1, 45., 1.2, 1.5).reshape(14, -1), similar(u, ok.astype(np.float32), V, Vt, l + 1, 45., 2.5, 3.).reshape(14, -1)]
    return (np.stack(F_, -1) @ W[l + 1]).reshape(14, ND, 24)
U = [(c.R[l] - c.m[l]) / c.s[l] for l in L3]; u00 = (r0 - m00) / s00
show('2. second pass from the errors of the same lead', c.out([c.m[l] + c.s[l] * second(U[l], like(c.X[:, :, l]), l) for l in L3])); show('2. second pass from day-1 errors', c.out([c.m[l] + c.s[l] * second(U[0], like(c.X[:, :, 0]), l) for l in L3])); P2 = show('2. second pass from 0-6 h errors', c.out([c.m[l] + c.s[l] * second(u00, like(X0), l) for l in L3]))
show('2. Student-t 8 weights x2 in the memory', c.out([c.mem(l, [c.src(l, 2., 8.)])[0] for l in L3])); M3 = [[c.mem(l, [c.src(l, 2., 8.)], gg=.5**(1 / hl))[0] for hl in (18, 55, 165)] for l in L3]; show('2. the same at 18, 55 and 165 days, plain mean of the three', c.out([sum(q) / 3 for q in M3]))
# ---- 3
e_ = np.load('s5/extra_cru_temp.npz'); st = e_['station']; a_ = e_['an'][:, :NH].copy(); x = Places(e_['X'][:, :NH], a_, e_['y'][:, :NH]); J = Q.info(); la, lo = np.r_[A.LAT, J['lat'][st]], np.r_[A.LON, J['lon'][st]]; cel = np.floor((la + 90) / 8).astype(int) * 100 + np.floor((lo + 180) / 8).astype(int); uc, ci = np.unique(cel, return_inverse=True); fold = np.random.default_rng(5).permutation(len(uc))[ci] % 5; d1 = A.hora(2024, 10, 1) // 24; print(f'{x.S} extra stations, {len(uc)} cells', clock(), flush=True)
def columns(pl):
    """[station, hour, lead, column]: new information at days 1-3"""
    X = pl.X; dev = X[..., :6]; cs = np.cumsum(np.pad(n0(dev).astype(np.float64), ((0, 0), (1, 0), (0, 0), (0, 0))), 1); i = np.arange(NH); slow = ((cs[:, i + 1] - cs[:, np.maximum(i - 23, 0)]) / 24).astype(np.float32); j3, jb = names.index('db3'), names.index('base'); nxt = np.full(X.shape[:3], np.nan, np.float32); nxt[:, :-3, :2] = X[:, 3:, 1:, j3]
    b = X[..., jb]; cb = np.cumsum(np.pad(n0(b).astype(np.float64), ((0, 0), (1, 0), (0, 0))), 1); m24 = ((cb[:, i + 1] - cb[:, np.maximum(i - 23, 0)]) / 24).astype(np.float32); h = 2 * np.pi * X[..., names.index('solar_hour')] / 24; one = np.ones_like(h)
    return dict(slow=slow, fast=dev - slow, dev=dev, nxt=np.stack([nxt, nxt - X[..., j3]], -1) / 3, day=np.stack([b - m24, m24 - A.atras(m24, 24)], -1) / 5), np.stack([one, np.cos(h), np.sin(h)], -1)
K = [columns(q) for q in (c, x)]; both = lambda f: np.concatenate([f(i) for i in (0, 1)]); T = both(lambda i: K[i][1]); G = {k: both(lambda i: K[i][0][k]) for k in K[0][0]}; pls = (c, x); u = both(lambda i: np.stack([((pls[i].R[l] - pls[i].m[l]) / pls[i].s[l]).reshape(pls[i].S, -1) for l in L3], -1)); s_ = both(lambda i: np.stack([pls[i].s[l].reshape(pls[i].S, -1) for l in L3], -1)) * ey; Yb = both(lambda i: pls[i].Y.reshape(pls[i].S, -1)); Bb = both(lambda i: pls[i].base.reshape(pls[i].S, -1, 3))
wk = (ND - d1) // 7; sel = np.isfinite(u) & np.isfinite(G['nxt'][..., 0] if False else u); sel[:, :d1 * 24] = False; sel[:, (d1 + 7 * wk) * 24:] = False; hrs = np.broadcast_to(np.arange(NH)[None, :, None], u.shape); thin = sel & (hrs % 3 == 0); rng = np.random.default_rng(2); G['noise'] = rng.standard_normal((*u.shape, 6)).astype(np.float32)
def ridge(name, keys, leads=(0, 1, 2), lam=300.):
    F_ = np.concatenate([(n0(G[k])[..., None] * T[..., None, :]).reshape(*u.shape, -1) for k in keys], -1); P = np.zeros_like(u); ls = np.zeros(u.shape, bool); ls[..., list(leads)] = True
    for k in range(5): q = thin & ls & (fold != k)[:, None, None]; M_ = F_[q]; b = np.linalg.solve(M_.T @ M_ + lam * np.eye(M_.shape[1]), M_.T @ np.clip(u[q], -4, 4)); w = fold == k; P[w] = F_[w] @ b
    ev = sel & ls; ix = np.nonzero(ev)[0] * wk + (hrs[ev] // 24 - d1) // 7; f = lambda e: np.bincount(ix, np.abs(e[ev]), len(la) * wk).reshape(len(la), wk); e0 = Yb[..., None] - Bb; r = A.ganho_pool(f(e0), f(e0 - s_ * P), cel); z = A.ganho_pool(f(e0)[:14], f(e0 - s_ * P)[:14], cel[:14]); print(f"{name:72s} 85 places {r['ganho']:+.3f} % [{r['ic'][0]:+.3f}; {r['ic'][1]:+.3f}] better at {100 * r['melhoram']:.0f} % | 14 cities {z['ganho']:+.3f} % [{z['ic'][0]:+.3f}; {z['ic'][1]:+.3f}] | {clock()}", flush=True)
ridge('3. zero line: six columns of noise', ['noise']); ridge('3. deviations now again (what a linear refit gives)', ['dev']); ridge('3. slow and fast part of every model deviation', ['slow', 'fast']); ridge('3. forecast now against its last-24 h mean, and the change of that mean', ['day']); ridge('3. next 3 h and curvature from the run one day older (days 1-2)', ['nxt'], (0, 1)); ridge('3. noise, days 1-2 only', ['noise'], (0, 1)); print('total', clock())

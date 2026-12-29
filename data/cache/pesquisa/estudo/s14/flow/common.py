"""Shared code of the flow lens (fluid dynamics and wind). Read-only on the study data; only hours before 2025-02-01 (year 1) are ever used.

leftover(var)   what the saved network (s8/m_*_s1_k*.pt) still gets wrong at the stations of its held-out region: residual, spread, mask, hours
addon(...)      what extra columns could still take out of it: one coefficient per column fitted on the OTHER regions, plus a station part learned from the
                station's own past only (two days late, half-life 160 days), as the network's own memory would do. Rows may be scalars or wind vectors.
Wind is written as a complex number u + i*v', v' = v*sign(latitude): positive = towards the pole. In this mirrored frame both hemispheres obey the same equations.
"""
import json, os, sys, time, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); EST = os.path.join(HERE, '..', '..'); sys.path[:0] = [EST, os.path.join(EST, 's8')]
import numpy as np, torch
import arnes as A, piscina as Q
warnings.simplefilter('ignore'); torch.set_num_threads(int(os.environ.get('FIOS', '2'))); torch.set_grad_enabled(False)
N1 = A.hora(2025, 2, 1); ND = N1 // 24; LIM = (N1 - A.EMBARGO) // 24; T0 = time.time()
NET = dict(temp=('cru_temp_p3', 'cru_temp_longo'), u=('explora_pool_u_p3', 'u_base'), v=('explora_pool_v_p3', 'v_base'), ws=('explora_pool_ws_p3', 'ws_base'), gust=('explora_pool_gust_p3', 'gust_base'))
say = lambda *a: print(*a, f'| {time.time() - T0:.0f}s wall {time.process_time():.0f}s cpu', flush=True)


def geography():
    J = Q.info(); lat, lon, elev = (np.asarray(J[k], float) for k in ('lat', 'lon', 'elev')); cell = np.floor((lat + 90) / 8).astype(int) * 100 + np.floor((lon + 180) / 8).astype(int)
    u, inv = np.unique(cell, return_inverse=True); fold = (np.random.default_rng(20261225).permutation(len(u)) % 5)[inv]; return J, lat, lon, elev, cell, fold


def leftover(var, few=0, only=None):
    """r, sd [station, day, 8] in the scaled units of the study, mask, hour of every row, scale (m/s or C per unit), stations"""
    table, net = NET[var]; d = f'{A.R}/linhas_pool/{table}/'; names = json.load(open(d + 'nomes.json')); y, s, h, esc = (np.load(d + k + '.npy') for k in ('y', 's', 'h', 'esc')); X = np.load(d + 'X.npy', mmap_mode='r'); ix = [i for i, n in enumerate(names) if n not in ('lead', 'models')]
    tr = h < LIM * 24; am = np.asarray(X[np.flatnonzero(tr)[::9]])[:, ix]; me, dp = np.nanmean(am, 0), np.nanstd(am, 0) + 1e-6; del am; ey = float(y[tr].std()); U = np.unique(s); fold = geography()[5]
    if few: U = U[::len(U) // few]
    if only is not None: U = np.intersect1d(U, only)
    pos = np.full(int(s.max()) + 1, -1); pos[U] = np.arange(len(U)); i = np.flatnonzero((h < N1) & (pos[s] >= 0)); a, day, q = pos[s[i]], h[i] // 24, (h[i] % 24) // 3
    Z = np.zeros((len(U), ND, 8, len(ix)), np.float32); Z[a, day, q] = np.nan_to_num(np.clip((np.asarray(X[i])[:, ix] - me) / dp, -5, 5)); Y, M, E = (np.zeros(Z.shape[:3], np.float32) for _ in range(3)); Y[a, day, q] = y[i] / ey; M[a, day, q] = 1; E[a, day, q] = esc[i]
    phase = np.zeros(len(U), int); phase[a] = h[i] % 3; H = np.arange(ND)[None, :, None] * 24 + np.arange(8)[None, None] * 3 + phase[:, None, None]; m, sd = np.zeros_like(Y), np.ones_like(Y)
    for k in range(5):
        w = torch.load(f'{EST}/s8/m_{net}_s1_k{k}.pt', map_location='cpu', weights_only=False)['est']; F = torch.nn.functional; g = float(torch.exp(-torch.exp(w['ltx']))); kappa = torch.exp(w['lka'])
        for j in np.array_split(np.flatnonzero(fold[U] == k), 4):
            if not len(j): continue
            z, yy, mm = (torch.from_numpy(x[j]) for x in (Z, Y, M)); t = F.silu(F.linear(z, w['c1.weight'], w['c1.bias'])); t = t + F.silu(F.linear(t, w['c2.weight'], w['c2.bias'])); o, l = F.linear(t, w['sai.weight'], w['sai.bias']), F.linear(z, w['lin.weight'], w['lin.bias']); f, ph, sg = o[..., 0] + l[..., 0], o[..., 2:] + l[..., 1:], F.softplus(o[..., 1] + .5413) + .05
            p = ph.shape[-1]; pw = ph * (kappa * mm / sg**2)[..., None]; G = pw.mT @ ph; c = (pw.mT @ ((yy - f) * mm)[..., None])[..., 0]; S, b, I = torch.zeros(len(j), p, p), torch.zeros(len(j), p), torch.eye(p); mu, sh = torch.zeros_like(f), torch.zeros_like(f)
            for D in range(ND):
                S, b = S * g, b * g
                if D >= 2: S, b = S + G[:, D - 2], b + c[:, D - 2]
                L = torch.linalg.cholesky(I + S); x = torch.cholesky_solve(torch.cat([b[..., None], ph[:, D].mT], -1), L); mu[:, D] = f[:, D] + (ph[:, D] @ x[..., :1])[..., 0]; sh[:, D] = (ph[:, D] * x[..., 1:].mT).sum(-1)
            m[j], sd[j] = mu.numpy(), (sg * torch.sqrt(1 + sh)).numpy()
    return dict(r=((Y - m) * ey * M).astype(np.float32), sd=(sd * ey).astype(np.float32), M=M > 0, H=H, esc=E, U=U)


def scaling(var):
    """names of the inputs used, their mean and spread and the scale of the target, exactly as in training"""
    table, _ = NET[var]; d = f'{A.R}/linhas_pool/{table}/'; names = json.load(open(d + 'nomes.json')); y, h = np.load(d + 'y.npy'), np.load(d + 'h.npy'); X = np.load(d + 'X.npy', mmap_mode='r'); ix = [i for i, n in enumerate(names) if n not in ('lead', 'models')]; tr = h < LIM * 24; am = np.asarray(X[np.flatnonzero(tr)[::27]])[:, ix]; return names, ix, np.nanmean(am, 0), np.nanstd(am, 0) + 1e-6, float(y[tr].std())


def network(var, k, Z, Y, M, delay=2, teach=None):
    """saved network of held-out region k on [station, day, slot, input]; memory uses days up to D - delay. Returns mean and spread.
    teach=(Z, Y, M, factor): the memory learns from these rows (any number per day, weight x factor) instead of the forecast rows"""
    w = torch.load(f'{EST}/s8/m_{NET[var][1]}_s1_k{k}.pt', map_location='cpu', weights_only=False)['est']; F = torch.nn.functional; g = float(torch.exp(-torch.exp(w['ltx'])))
    def trunk(z): t = F.silu(F.linear(z, w['c1.weight'], w['c1.bias'])); t = t + F.silu(F.linear(t, w['c2.weight'], w['c2.bias'])); o, l = F.linear(t, w['sai.weight'], w['sai.bias']), F.linear(z, w['lin.weight'], w['lin.bias']); return o[..., 0] + l[..., 0], o[..., 2:] + l[..., 1:], F.softplus(o[..., 1] + .5413) + .05
    zt, yy, mm, share = (*(torch.from_numpy(x) for x in teach[:3]), teach[3]) if teach else (*(torch.from_numpy(x) for x in (Z, Y, M)), 1.); z = torch.from_numpy(Z); f, ph, sg = trunk(zt); p = ph.shape[-1]; pw = ph * (share * torch.exp(w['lka']) * mm / sg**2)[..., None]; G = pw.mT @ ph; c = (pw.mT @ ((yy - f) * mm)[..., None])[..., 0]; f, ph, sg = trunk(z) if teach else (f, ph, sg); S, b, I = torch.zeros(len(z), p, p), torch.zeros(len(z), p), torch.eye(p); mu, sh = torch.zeros_like(f), torch.zeros_like(f)
    for D in range(z.shape[1]):
        S, b = S * g, b * g
        if D >= delay: S, b = S + G[:, D - delay], b + c[:, D - delay]
        x = torch.linalg.solve(I + S, torch.cat([b[..., None], ph[:, D].mT], -1)); mu[:, D] = f[:, D] + (ph[:, D] @ x[..., :1])[..., 0]; sh[:, D] = (ph[:, D] * x[..., 1:].mT).sum(-1)
    return mu.numpy(), (sg * torch.sqrt(1 + sh)).numpy()


def crps(r, sd):
    from scipy.special import ndtr
    x = r / sd; return sd * (x * (2 * ndtr(x) - 1) + 2 * np.exp(-x * x / 2) / np.sqrt(2 * np.pi) - 1 / np.sqrt(np.pi))


def spread(C, r, sd, M, fold, cell, first=28, turns=12):
    """does something tell where the error is larger? sd' = sd exp(a0 + C a), a fitted on the OTHER regions by Gaussian likelihood (errors beyond 4 sd count as 4 sd); compared with a0 alone. Gain in CRPS (%), C standardised"""
    k = M.copy(); k[:, :first] = False; new, base = np.zeros_like(r), np.zeros_like(r); al = []
    for f in range(5):
        tr, te = (fold != f), (fold == f)
        if not te.any(): continue
        x = np.clip(r[tr][k[tr]] / sd[tr][k[tr]], -4, 4)**2; c = np.concatenate([np.ones((len(x), 1)), C[tr][k[tr]]], 1); a = np.zeros(c.shape[1]); a0 = .5 * np.log(x.mean()); I = np.linalg.inv(c.T @ c + 1e-3 * np.eye(len(a))) / 2
        for _ in range(turns): a = a + I @ (c.T @ (x * np.exp(-2 * np.clip(c @ a, -2, 2)) - 1))
        new[te] = crps(r[te], sd[te] * np.exp(np.clip(a[0] + C[te] @ a[1:], -2, 2))); base[te] = crps(r[te], sd[te] * np.exp(a0)); al.append(a[1:])
    W = lambda e: np.where(k, e, 0.)[:, first:first + (r.shape[1] - first) // 7 * 7].reshape(len(r), (r.shape[1] - first) // 7, -1).sum(2); x, y = W(base), W(new); return dict(v=A.ganho_pool(x, y, cell), pooled=100 * (1 - y.sum() / x.sum()), alpha=np.mean(al, 0))


def say_spread(name, o): v = o['v']; print(f"  {name:38} spread only: CRPS {v['ganho']:+.2f} [{v['ic'][0]:+.2f};{v['ic'][1]:+.2f}] better at {100 * v['melhoram']:.0f}% of {v['estacoes']}, pooled {o['pooled']:+.2f}%  a {np.round(o['alpha'], 3)}", flush=True)


def at(x, U, H):
    """hourly [pool station, hour] -> rows [station, day, 8]"""
    return x[U[:, None, None], H]


def shift(x, k):
    """value k hours later (k < 0: earlier); missing at the edges"""
    y = np.full_like(x, np.nan)
    if k > 0: y[:, :-k] = x[:, k:]
    elif k < 0: y[:, -k:] = x[:, :k]
    else: y[:] = x
    return y


def planes(lat, lon, reach=600., soft=300., least=5, spread=60.):
    """weights [station, station] whose product with a field gives d/dx and d/dy' (per 100 km, y' towards the pole) of the plane through the stations within `reach` km; ok = enough neighbours, well spread"""
    n = len(lat); W = np.zeros((2, n, n), np.float32); ok = np.zeros(n, bool)
    for i in range(n):
        d = Q.km(lat[i], lon[i], lat, lon); j = np.flatnonzero(d < reach)
        if len(j) < least: continue
        dx = ((lon[j] - lon[i] + 180) % 360 - 180) * np.cos(np.radians(lat[i])) * 111.19; dy = (lat[j] - lat[i]) * (-1 if lat[i] < 0 else 1) * 111.19; w = np.exp(-(d[j] / soft)**2); B = np.stack([np.ones(len(j)), dx, dy], 1); N = B.T @ (B * w[:, None]); c = N[1:, 1:] / N[0, 0] - np.outer(N[0, 1:], N[0, 1:]) / N[0, 0]**2
        if np.linalg.eigvalsh(c)[0] < spread**2: continue
        W[:, i, j] = 100 * np.linalg.solve(N, (B * w[:, None]).T)[1:]; ok[i] = True
    return W, ok


def gradient(field, W):
    """complex gradient d/dx + i d/dy' of [station, hour]; stations with missing values are filled with their own mean anomaly 0"""
    m = np.nanmean(field, 1, keepdims=True); f = np.nan_to_num(np.where(np.isfinite(field), field, m)).astype(np.float32); return (W[0] @ f + 1j * (W[1] @ f)).astype(np.complex64)


def rows(cols, esc, rms=None):
    """complex columns [station, day, 8] (each m/s) -> real rows [station, day, 16, K]: first the 8 values along x, then the 8 along y'. kind 'c': two coefficients (x and i*x), kind 'r': one"""
    L = []
    for kind, x in cols:
        x = np.nan_to_num(x) / np.maximum(esc, .3); L.append(np.concatenate([x.real, x.imag], 2))
        if kind == 'c': L.append(np.concatenate([-x.imag, x.real], 2))
    return np.stack(L, -1).astype(np.float32)


def addon(C, r, sd, M, fold, cell, vector=False, keep=None, delay=2, half=160., kappa=.15, taus=(.05, .15), least=100., first=28):
    """gain (%) of the common coefficients alone and of common + station coefficients. C[station, day, rows, K]"""
    from scipy.signal import lfilter
    C = C / (np.sqrt((C[M]**2).mean(0)) + 1e-9); C = np.clip(C, -6, 6).astype(np.float32); K = C.shape[-1]; wt = torch.from_numpy((M / sd**2).astype(np.float32)); Ct, rt = torch.from_numpy(C), torch.from_numpy(r); pw = Ct * wt[..., None]; G = pw.mT @ Ct; g = (pw.mT @ rt[..., None])[..., 0]; Gu, gu = G.sum(1).double(), g.sum(1).double(); q = float(np.exp(-np.log(2) / half))
    late = lambda x: torch.from_numpy(lfilter([kappa], [1, -q], np.concatenate([np.zeros_like(x[:, :delay]), x[:, :-delay]], 1), axis=1).astype(np.float32)); S, b = late(G.numpy()), late(g.numpy()); pg, pb = np.zeros_like(r), np.zeros_like(r); best = {}
    err = lambda p: np.hypot(*np.split(r - p, 2, 2)) if vector else np.abs(r - p); m1 = M[:, :, :8]; al = {k: torch.linalg.solve(Gu[fold != k].sum(0) + least * torch.eye(K).double(), gu[fold != k].sum(0)).float() for k in range(5) if (fold == k).any()}
    for tau in taus:
        X = torch.linalg.solve(S + torch.eye(K) / tau**2, torch.cat([b[..., None], S], -1))
        for k, a in al.items():
            p = ((Ct @ (a + X[..., 0] - X[..., 1:] @ a)[..., None])[..., 0]).numpy(); e = err(p)[fold != k][m1[fold != k]].mean()
            if k not in best or e < best[k][0]: best[k] = (e, tau); pb[fold == k] = p[fold == k]
    for k, a in al.items(): pg[fold == k] = (Ct[torch.from_numpy(fold == k)] @ a).numpy()
    m = m1 if keep is None else m1 & (keep[:, None, None] if keep.ndim == 1 else keep); nw = (r.shape[1] - first) // 7; W = lambda p: np.where(m, err(p), 0.)[:, first:first + nw * 7].reshape(len(r), nw, -1).sum(2); base = W(np.zeros_like(r)); n = m[:, first:first + nw * 7].sum()
    return dict(glob=A.ganho_pool(base, W(pg), cell), both=A.ganho_pool(base, W(pb), cell), alpha=torch.stack(list(al.values())).mean(0).numpy(), tau=[v[1] for v in best.values()], p=pb, base=float(base.sum() / n), new=float(W(pb).sum() / n))


def line(name, o):
    g, b = o['glob'], o['both']; print(f"  {name:30} common {g['ganho']:+.2f} [{g['ic'][0]:+.2f};{g['ic'][1]:+.2f}]  common+station {b['ganho']:+.2f} [{b['ic'][0]:+.2f};{b['ic'][1]:+.2f}] p={b['p']:.1g} better at {100 * b['melhoram']:.0f}% of {b['estacoes']}  pooled {o['base']:.4f}->{o['new']:.4f} ({100 * (1 - o['new'] / o['base']):+.2f}%)", flush=True)

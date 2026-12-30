"""Shared code of the surface-layer checks. Read-only on the study data; only hours before 2025-02-01 (year 1) are ever used.

leftovers()  errors that the saved raw network with the nine plain history columns (s11/net_cru_temp_plain_s1_k*.pt) leaves at the stations of its held-out region
addon(...)   what extra columns could still take out of that error: one global coefficient per column, fitted on the OTHER regions, plus a station
             coefficient learned from the station's own past only (two days late, half-life 160 days), as the network itself would do.
             The prior spread of the station coefficients is estimated at the other regions (method of moments), nothing is tuned.
"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); EST = os.path.join(HERE, '..', '..'); sys.path[:0] = [EST, os.path.join(EST, 's8'), os.path.join(EST, 's11')]
import numba as nb, numpy as np
import arnes as A, piscina as Q
R = os.path.join(EST, '..', 'dados'); N1 = A.hora(2025, 2, 1); ND = N1 // 24; LIM = (N1 - A.EMBARGO) // 24


@nb.njit(cache=True, fastmath=True)
def apprentice(P, W, R, q, delay, prior, spread):
    """P[n,D,H,p], weights W, targets R -> mean and variance share of the ridge that knows only days <= D - delay, forgetting q per day"""
    n, D, H, p = P.shape; m = np.zeros((n, D, H), np.float32); v = np.zeros((n, D, H), np.float32); L = np.zeros((p, p)); d = np.zeros(p); x = np.zeros(p); a = np.zeros(p)
    for s in range(n):
        S = np.zeros((p, p)); b = np.zeros(p)
        for t in range(D):
            S *= q; b *= q
            if t >= delay:
                for h in range(H):
                    w = W[s, t - delay, h]
                    if w > 0:
                        for i in range(p): a[i] = P[s, t - delay, h, i]
                        for i in range(p):
                            c = w * a[i]; b[i] += c * R[s, t - delay, h]
                            for j in range(i + 1): S[i, j] += c * a[j]
            for i in range(p):
                for j in range(i + 1):
                    c = S[i, j] + (prior[i] if i == j else 0.)
                    for k in range(j): c -= L[i, k] * L[j, k]
                    if i == j: L[i, i] = np.sqrt(c)
                    else: L[i, j] = c / L[j, j]
            for i in range(p):
                c = b[i]
                for k in range(i): c -= L[i, k] * d[k]
                d[i] = c / L[i, i]
            for i in range(p - 1, -1, -1):
                c = d[i]
                for k in range(i + 1, p): c -= L[k, i] * d[k]
                d[i] = c / L[i, i]
            for h in range(H):
                c = 0.
                for i in range(p): c += P[s, t, h, i] * d[i]
                m[s, t, h] = c
                if spread:
                    c = 0.
                    for i in range(p):
                        y = float(P[s, t, h, i])
                        for k in range(i): y -= L[i, k] * x[k]
                        x[i] = y / L[i, i]; c += x[i] * x[i]
                    v[s, t, h] = c
    return m, v


def table(name, some=None):
    """standardised inputs of year 1 exactly as in training: Z[u,day,8,k], Y, M, ey, names, U, H[u,day,8] = hour of every row"""
    d = f'{R}/linhas_pool/{name}/'; names = json.load(open(d + 'nomes.json')); h, s, y = (np.load(d + f + '.npy') for f in ('h', 's', 'y')); X = np.load(d + 'X.npy', mmap_mode='r')
    tr = h < LIM * 24; am = np.asarray(X[np.flatnonzero(tr)[::9]]); me, dp = np.nanmean(am, 0), np.nanstd(am, 0) + 1e-6; ey = float(y[tr].std()); U = np.unique(s); del am
    if some is not None: U = U[some]
    i = np.flatnonzero((h < N1) & np.isin(s, U)); Z = np.nan_to_num(np.clip((np.asarray(X[i]) - me) / dp, -5, 5), copy=False).astype(np.float32); s, h, y = s[i], h[i], y[i]
    ix = np.full(int(U.max()) + 1, -1); ix[U] = np.arange(len(U)); a, day, q = ix[s], h // 24, (h % 24) // 3; k = Z.shape[1]
    out = np.zeros((len(U), ND, 8, k), np.float32); Y = np.zeros((len(U), ND, 8), np.float32); M = np.zeros_like(Y); out[a, day, q] = Z; Y[a, day, q] = y / ey; M[a, day, q] = 1
    phase = np.zeros(len(U), int); phase[a] = h % 3; H = np.arange(ND)[None, :, None] * 24 + np.arange(8)[None, None] * 3 + phase[:, None, None]
    return out, Y, M, ey, names, U, H


def forward(state, Z, Y, M, delay=2):
    """same mathematics as s11/apprentice_net.py without per-direction rates"""
    g = {k: np.asarray(v, np.float32) for k, v in state.items()}; lin = lambda n, x: x @ g[n + '.weight'].T + g[n + '.bias']; act = lambda x: x / (1 + np.exp(-x))
    h = act(lin('c1', Z)); h = h + act(lin('c2', h)); o, l = lin('out', h), lin('lin', Z); f, phi, sg = o[..., 0] + l[..., 0], o[..., 2:] + l[..., 1:], np.logaddexp(0, o[..., 1] + 0.5413) + 0.05
    m, v = apprentice(np.ascontiguousarray(phi), (np.exp(g['log_kappa']) * M / sg**2).astype(np.float32), (Y - f).astype(np.float32), float(np.exp(-np.exp(g['log_slow']))), delay, np.ones(phi.shape[-1]), True)
    return f + m, np.sqrt(sg**2 + v)


def folds(U):
    """the five held-out regions of s8/dados_ma.py (8-degree cells, 150 km buffer)"""
    J = Q.info(); cel = np.floor((J['lat'] + 90) / 8).astype(int) * 100 + np.floor((J['lon'] + 180) / 8).astype(int); u, inv = np.unique(cel, return_inverse=True); f = (np.random.default_rng(20261225).permutation(len(u)) % 5)[inv]; L = []
    for k in range(5):
        out = f == k; near = np.zeros(len(out), bool)
        for i in np.flatnonzero(out & J['usa']): near |= Q.km(J['lat'][i], J['lon'][i], J['lat'], J['lon']) < 150
        L.append((np.flatnonzero(~(out | near)[U]), np.flatnonzero(out[U])))
    return L, cel[U]


def leftovers(kind='plain'):
    """leftover error r (C), spread sd (C), mask M, raw error e of the mean of the models (C), hours H, stations U, folds F, cells; cached in this folder"""
    f = f'{HERE}/leftovers_{kind}.npz'
    if not os.path.exists(f):
        import torch
        Z, Y, M, ey, _, U, H = table(f'cru_temp_{kind}_p3'); F = folds(U)[0]; m, s = np.zeros_like(Y), np.ones_like(Y)
        for k in range(5):
            st = {a: b.numpy() for a, b in torch.load(f'{EST}/s11/net_cru_temp_{kind}_s1_k{k}.pt', map_location='cpu', weights_only=False)['state'].items()}
            for i in np.array_split(F[k][1], 4): m[i], s[i] = forward(st, Z[i], Y[i], M[i])
        np.savez(f, r=((Y - m) * ey * M).astype(np.float32), sd=(s * ey).astype(np.float32), M=M.astype(bool), e=(Y * ey).astype(np.float32), H=H.astype(np.int32), U=U)
    z = np.load(f); F, cell = folds(z['U']); return *(z[a] for a in ('r', 'sd', 'M', 'e', 'H', 'U')), F, cell


def at(C, U, H):
    """hourly column [pool station, hour] -> rows [u, day, 8]"""
    return C[U[:, None, None], H].astype(np.float32)


def weeks(x, M):
    """[u, day, 8] -> [u, week] sums over scored rows; the first 4 weeks are left out (no memory yet)"""
    x = np.where(M, x, 0.)[:, 28:28 + 48 * 7]; return x.reshape(len(x), 48, -1).sum(2)


def standard(C, M):
    """pool mean 0, sd 1, clipped at 5; missing = average"""
    out = np.empty_like(C)
    for j in range(C.shape[-1]): c = C[..., j]; x = c[M][::7]; m, s = np.nanmean(x), np.nanstd(x) + 1e-9; out[..., j] = np.nan_to_num(np.clip((c - m) / s, -5, 5))
    return out


def addon(cols, r, sd, M, F, cell, delay=2, half=160., kappa=.15, keep=None, station=True):
    """cols: list of [u,day,8] arrays. Gains in MAE (%) of the global part and of global + station part"""
    C = standard(np.stack(cols, -1).astype(np.float32), M); K = C.shape[-1]; w = (M / sd**2).astype(np.float32); n = len(C); X = (C * np.sqrt(w)[..., None]).reshape(n, -1, K); y = (r * np.sqrt(w)).reshape(n, -1, 1)
    G = (X.transpose(0, 2, 1) @ X).astype(np.float64); g = (X.transpose(0, 2, 1) @ y)[..., 0].astype(np.float64); del X; pg, pb = np.zeros_like(r), np.zeros_like(r); al = []; ts = []
    for tr, te in F:
        a = np.linalg.solve(G[tr].sum(0) + 100 * np.eye(K), g[tr].sum(0)); al.append(a); pg[te] = C[te] @ a.astype(np.float32)
        if station:  # spread of the station coefficients at the other regions: variance of the estimates minus their noise
            P = np.linalg.inv(G[tr] * kappa + np.eye(K) * .5); b = (P @ (kappa * (g[tr] - G[tr] @ a))[..., None])[..., 0]; keepvar = 1 - .5 * np.diagonal(P, axis1=1, axis2=2); t2 = np.maximum((b**2 - np.diagonal(P @ (G[tr] * kappa) @ P, axis1=1, axis2=2)).mean(0) / (keepvar**2).mean(0), 1e-5); ts.append(np.sqrt(t2))
            pb[te] = pg[te] + apprentice(np.ascontiguousarray(C[te]), kappa * w[te], (r - pg)[te], float(np.exp(-np.log(2) / half)), delay, 1 / t2, False)[0]
    m = M if keep is None else M & keep; W = lambda p: weeks(np.abs(r - p), m); base = W(0.); out = dict(glob=A.ganho_pool(base, W(pg), cell), alpha=np.mean(al, 0), K=K)
    if station: out.update(both=A.ganho_pool(base, W(pb), cell), tau=np.mean(ts, 0), p=pb)
    return out


def say(name, o, t0=None):
    f = lambda q: f"{q['ganho']:+.3f} [{q['ic'][0]:+.2f};{q['ic'][1]:+.2f}]"; print(f"  {name:30} global {f(o['glob'])}" + (f"  global+station {f(o['both'])} better at {100 * o['both']['melhoram']:.0f}%" if 'both' in o else '') + (f"  alpha {np.round(o['alpha'], 2).tolist()} tau {np.round(o['tau'], 2).tolist()}" if 'both' in o and o['K'] <= 6 else '') + (f' {time.time() - t0:.0f}s' if t0 else ''), flush=True)

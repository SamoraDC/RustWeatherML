"""Hierarchical ridge (linear mixed model): y = x'(b0 + d_s) + noise, d_s ~ N(0, S0). b0 and S0 in closed-form EM steps from the year-1 sums of the TRAINING stations; d_s online per station (days <= D-2, fading weights).
Directions x are fixed by hand, no network: 'lin' = constant + 50 raw inputs; 'int' = the same + products of the clock with weather and of the models' deviations with cloud and clock.
usage: hier.py lin|int [clip]      writes out/hier_<mode>.npz: forecast of every station with the prior of the folds that never saw its region"""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib import *; import ridge as Rg, memfeat2 as Mf
def basis(z, N, mode):
    """z [.., 50] standardised raw inputs -> [.., p]"""
    L = [np.ones((*z.shape[:-1], 1), np.float32), z]
    if mode == 'int':
        g = lambda k: z[..., [N.index(k)]]; clock = np.concatenate([g(k) for k in ('hour_sin', 'hour_cos', 'hour_sin2', 'hour_cos2')], -1); L += [clock * g(k) for k in ('cloud', 'ws', 'gap', 'dev_b', 'std', 'season_sin', 'season_cos', 'temp')]; dm = z[..., :7]; L += [dm * g(k) for k in ('cloud', 'hour_sin', 'hour_cos')]; L += [g('ws') * g('cloud'), g('gap') * g('cloud'), g('dev_b') * g('cloud'), g('ws') ** 2 - 1, g('dev_b') ** 2 - 1, g('gap') ** 2 - 1]
    return np.concatenate(L, -1)
def em(G, c, kappa, it=40, b0=None, S0=None):
    """ECME: b0 by generalised least squares given S0, S0 by EM"""
    p = G.shape[-1]; I = np.eye(p); C, B = kappa * G, kappa * c; S0 = I * 2e-2 if S0 is None else S0; CS = C.sum(0)
    for k in range(it):
        V = np.linalg.inv(np.linalg.inv(S0 + 1e-7 * I) + C); CV = C @ V; A_ = CS - np.einsum('sij,sjk->ik', CV, C); a = (B - np.einsum('sij,sj->si', CV, B)).sum(0); b0 = np.linalg.solve(A_ + 1e-6 * np.trace(A_) / p * I, a); d = np.einsum('sij,sj->si', V, B - C @ b0); S0 = d.T @ d / len(d) + V.mean(0); S0 = (S0 + S0.T) / 2
    return b0, S0
def noise(miss, M, half=60., k0=60., delay=2):
    """causal error size per station-day from what the online ridge missed: sqrt of a faded mean square, shrunk to 1/2 of an ey unit"""
    q = np.where(M, miss ** 2, 0).sum(2); n = M.sum(2); g = .5 ** (1 / half); a = np.zeros(len(q)); w = np.zeros(len(q)); O = np.zeros(q.shape, np.float32)
    for d in range(q.shape[1]):
        a *= g; w *= g
        if d >= delay: a += q[:, d - delay]; w += n[:, d - delay]
        O[:, d] = np.sqrt((a + k0 * .45) / (w + k0))
    return O
if __name__ == '__main__':
    mode = sys.argv[1]; rob = 'clip' in sys.argv; t = time.time(); m = meta('raw'); N = m['names']; ey = m['ey']; Z = arr('Z', 'raw', True); Y, M = arr('Y', 'raw') / ey, arr('M', 'raw'); r60 = np.load(f'{C}/memfeat2_raw.npy', mmap_mode='r')[..., 0] / ey; miss = np.where(M, Y - r60, 0); sg = noise(miss, M); W = (M / sg[..., None] ** 2).astype(np.float32); print('error size: mean', sg[:, 60:].mean().round(3), 'range', np.percentile(sg[:, 60:], [1, 50, 99]).round(2))
    R = np.where(M, r60 + np.clip(miss, -3 * sg[..., None], 3 * sg[..., None]) if rob else Y, 0).astype(np.float32); F = lambda j, e=None: basis(np.asarray(Z[j][:, :e]), N, mode); G, c, n, rr = Rg.stats(lambda j: F(j, LIM), R[:, :LIM], W[:, :LIM], 14, LIM, chunk=40); print('directions', G.shape[-1], 'sums', f'{time.time() - t:.0f}s', flush=True)
    U = np.full(Y.shape, np.nan, np.float32); GL = U.copy(); q0 = M[:, 60:LIM].sum((1, 2))
    for k, (tr, te) in enumerate(m['folds']):
        sub = tr[::7]; best = None; b0 = S0 = None
        for ka in (.2, .1):
            b0, S0 = em(G[tr], c[tr], ka, 30 if S0 is None else 15, b0, S0); T = np.linalg.cholesky(S0 + 1e-9 * np.eye(len(S0))).astype(np.float32); b = b0.astype(np.float32); fs = np.concatenate([F(sub[i:i + 20], LIM) @ b for i in range(0, len(sub), 20)])
            for h in (120., 270.):
                P = Rg.online(lambda j: F(sub[j], LIM) @ T, R[sub][:, :LIM] - fs, ka * W[sub][:, :LIM], np.ones(len(T)), h, start=60, chunk=20) + fs; v = float(np.mean(np.where(M[sub][:, 60:LIM], np.abs(Y[sub][:, 60:LIM] - P[:, 60:]), 0).sum((1, 2)) / q0[sub]))
                if best is None or v < best[0]: best = (v, ka, h, T, b)
        v, ka, h, T, b = best; f = np.concatenate([F(te[i:i + 20]) @ b for i in range(0, len(te), 20)]); GL[te] = f; U[te] = Rg.online(lambda j: F(te[j]) @ T, R[te] - f, ka * W[te], np.ones(len(T)), h, chunk=20) + f; e = np.abs(np.where(M, Y - U, np.nan))[te][:, DAY2:]; print(f'fold {k} {mode}{" clip" if rob else ""}: kappa {ka} half-life {h:.0f} year-1 MAE {v * ey:.4f} | year-2 MAE stations {np.nanmean(np.nanmean(e, (1, 2))) * ey:.4f} {time.time() - t:.0f}s', flush=True)
    np.savez(f'{OUT}/hier_{mode}{"_clip" if rob else ""}.npz', U=U * ey, GL=GL * ey); new = arr('B', 'raw')[:, DAY2:] + U[:, DAY2:] * ey; name = f'hierarchical ridge {mode}{" clip" if rob else ""}'
    for n_, a, b_ in ((f'ridge alone -> {name}', np.load(f'{OUT}/abs_ridge_only.npy'), new), (f'memory only -> {name}', np.load(f'{OUT}/abs_memory_only.npy'), new), (f'filter -> {name}', arr('B', 'filt')[:, DAY2:], new), (f'trees L1 filter (3) -> {name}', trees_filter(), new), (f'{name} -> MA raw, 1800 steps', new, saved('longo', 'raw')), (f'{name} -> MA filter, 3 seeds', new, saved('base', 'filt', (1, 2, 3)))): log(script='hier', name=n_, **cmp(a, b_, n_))

"""H-R6: does the whole forecast day, seen at once, foresee the five waves of the error of the average? Inputs per city and day: five waves of the deviation of each of the seven models from their mean, of the mean itself (against its last 14 days) and of cloud, radiation, wind, humidity gap and pressure: an array 13 x 5.
Everything comes from the archive one day older, so nothing was issued after the forecast; days 1 and 2 only. Target: 5 waves of (error / spread). Coefficient array 13 x 5 x 5: ridge, ridge cut to matrix rank 1, 2, 3, and a sum of R products a(input) b(wave in) c(wave out) (multilinear rank R).
Walk forward by two-month blocks. Placebo: inputs of another day of the same city and month."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
rng = np.random.default_rng(18); c = cities(); D = c['days']; h = 2 * np.pi * np.arange(24.) / 24; W = np.stack([np.ones(24), np.sqrt(2) * np.cos(h), np.sqrt(2) * np.sin(h), np.sqrt(2) * np.cos(2 * h), np.sqrt(2) * np.sin(2 * h)], -1) / np.sqrt(24); X, names = inputs_cities(); C = np.load('s5/cid_cru_temp_live.npz'); an = C['an']; take = [n for n in names if n.startswith('d_')]; extra = ['dev_cloud', 'dev_rad', 'dev_ws', 'dev_gap', 'dev_pres']; cols = [names.index(n) for n in take + ['dev_b'] + extra]
def tensor(l):   # [city, day, 13, 5] from lead l + 1 (one day older)
    x = X[:, S0:, l + 1][..., cols]; x = np.nan_to_num((x - np.nanmean(x, 1, keepdims=True)) / np.nanstd(x, (0, 1))); return np.einsum('cdhk,hw->cdkw', x.reshape(14, D, 24, -1), W) / np.sqrt(24)
def parafac(x, y, R, lam, it=30, seed=0):   # y[n, 5] ~ sum_r (a_r' x b_r) c_r, ridge by alternating least squares
    g = np.random.default_rng(seed); n, p, q = x.shape; a, b, c_ = g.standard_normal((p, R)), g.standard_normal((q, R)), g.standard_normal((5, R)); unit = lambda m: m / (np.linalg.norm(m, axis=0) + 1e-12); sxy = np.einsum('npq,nw->pqw', x, y)
    for _ in range(it):
        b, c_ = unit(b), unit(c_); G = np.einsum('npq,qr->nrp', x, b).reshape(n, -1); K = (G.T @ G).reshape(R, p, R, p) * (c_.T @ c_)[:, None, :, None]; t = np.einsum('pqw,qr,wr->rp', sxy, b, c_); a = np.linalg.solve(K.reshape(R * p, -1) + lam * np.eye(R * p), t.ravel()).reshape(R, p).T
        a = unit(a); G = np.einsum('npq,pr->nrq', x, a).reshape(n, -1); K = (G.T @ G).reshape(R, q, R, q) * (c_.T @ c_)[:, None, :, None]; t = np.einsum('pqw,pr,wr->rq', sxy, a, c_); b = np.linalg.solve(K.reshape(R * q, -1) + lam * np.eye(R * q), t.ravel()).reshape(R, q).T
        b = unit(b); G = np.einsum('npq,pr,qr->nr', x, a, b); c_ = np.linalg.solve(G.T @ G + lam * np.eye(R), G.T @ y).T
    return np.einsum('pr,qr,wr->pqw', a, b, c_)
def ridge(x, y, lam, rank=None):
    z = x.reshape(len(x), -1); B = np.linalg.solve(z.T @ z + lam * np.eye(z.shape[1]), z.T @ y)
    if rank: V = np.linalg.svd(z @ B, full_matrices=False)[2][:rank]; B = B @ V.T @ V
    return B.reshape(*x.shape[1:], 5)
B = [(a - S0, b - S0) for a, b in A.blocos()]; per = lambda: np.stack([np.concatenate([rng.permutation(np.flatnonzero(month(366, D) == m)) for m in dict.fromkeys(month(366, D))]) for _ in range(14)])
for l in range(2):
    err = c['y'] - c['mix'][..., l]; s_ = c['sd'][..., l]; u = np.clip(err / s_, -4, 4).reshape(14, D, 24); k = np.isfinite(u); ok = k.sum(2) >= 18; Y = np.where(ok[..., None], np.nan_to_num(u) @ W * 24 / np.maximum(k.sum(2), 1)[..., None], 0); Z = tensor(l); late = np.arange(D * 24)[None] >= B[1][0]; before = np.where(late, abs(err), np.nan)
    def walk(x, how, lam):
        P = np.zeros(Y.shape)
        for a, b in B[1:]: tr = ok.copy(); tr[:, a // 24 - 7:] = False; th = how(x[tr], Y[tr], lam); P[:, a // 24:b // 24] = np.einsum('cdpq,pqw->cdw', x[:, a // 24:b // 24], th)
        return P
    methods = {'ridge': ridge, 'matrix rank 1': lambda x, y, g: ridge(x, y, g, 1), 'matrix rank 3': lambda x, y, g: ridge(x, y, g, 3), 'one product (tensor rank 1)': lambda x, y, g: parafac(x, y, 1, g), 'two products (tensor rank 2)': lambda x, y, g: parafac(x, y, 2, g)}
    def score(P): m = ok & (np.arange(D) >= B[1][0] // 24)[None]; r2 = 100 * (1 - ((Y - P)[m]**2).sum() / (Y[m]**2).sum()); return r2, A.ganho_t(before, np.where(late, abs(err - (P @ W.T).reshape(14, -1) * s_), np.nan))
    for name, how in methods.items():
        for lam in ((1000., 10000.) if 'rank 3' in name or name == 'ridge' else (1000.,)): r2, r = score(walk(Z, how, lam)); show(f'H-R6 day {l + 1}, {name}, ridge {lam:.0f}', r, f'squared error of the five numbers {r2:+.2f} %'); note(f'H-R6_day{l + 1}_{name}_{lam:.0f}', r, five=float(r2))
    q = [score(walk(np.take_along_axis(Z, per()[..., None, None], 1), methods['two products (tensor rank 2)'], 1000.))[0] for _ in range(20)]; print(f'   placebo, 20 draws, squared error of the five numbers: best {max(q):+.2f} %, mean {np.mean(q):+.2f} %', clock(), flush=True)

"""Shared helpers of the symmetry lens. Year 1 only: no row at or after 2025-02-01 00 UTC is ever read into a score.

table(var)      standardised inputs of a pool table, exactly as s8/dados_ma.py builds them, cut at 2025-02-01
Net             the saved master-apprentice network evaluated on the processor (daily recursion of the memory, same numbers as s8/ma2.py)
score(...)      paired gain with the study's two-way clustered interval (8-degree cells x weeks)
"""
import json, os, sys, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); STUDY = os.path.join(HERE, '..', '..')
sys.path[:0] = [STUDY, os.path.join(STUDY, 's8')]
import arnes as A, piscina as Q, numpy as np, torch
warnings.simplefilter('ignore'); torch.set_num_threads(int(os.environ.get('FIOS', '2'))); torch.set_grad_enabled(False)
A0 = A.hora(2025, 2, 1); LIM = (A0 - A.EMBARGO) // 24; DAYS = A0 // 24

def folds(U):
    import importlib.util  # dados_ma imports the GPU model only for its dense(); the fold rule is repeated here word for word
    J = Q.info(); cell = np.floor((J['lat'] + 90) / 8).astype(int) * 100 + np.floor((J['lon'] + 180) / 8).astype(int); u, inv = np.unique(cell, return_inverse=True)
    f = (np.random.default_rng(20261225).permutation(len(u)) % 5)[inv]; return f[U], cell[U], J

def table(name, drop=('lead', 'models')):
    d = f'{A.R}/linhas_pool/{name}/'; N = json.load(open(d + 'nomes.json')); y, s, h = (np.load(d + k + '.npy') for k in ('y', 's', 'h')); X = np.load(d + 'X.npy', mmap_mode='r')
    ix = [i for i, n in enumerate(N) if n not in drop]; tr = h < LIM * 24; am = np.asarray(X[np.flatnonzero(tr)[::9]])[:, ix]; me, dp = np.nanmean(am, 0), np.nanstd(am, 0) + 1e-6; ey = float(y[tr].std()); U = np.unique(s)
    k = h < A0; pos = np.full(int(s.max()) + 1, -1); pos[U] = np.arange(len(U)); a, b, c = pos[s[k]], h[k] // 24, (h[k] % 24) // 3
    Z = np.zeros((len(U), DAYS, 8, len(ix)), np.float32); Y = np.zeros(Z.shape[:3], np.float32); M = np.zeros_like(Y); H = np.zeros(Z.shape[:3], np.int32)
    Z[a, b, c] = np.nan_to_num(np.clip((np.asarray(X[k])[:, ix] - me) / dp, -5, 5)).astype(np.float32); Y[a, b, c] = y[k] / ey; M[a, b, c] = 1; H[a, b, c] = h[k]
    return Z, Y, M, H, U, ey, [N[i] for i in ix], me, dp

class Net:
    def __init__(s, file):
        e = torch.load(file, map_location='cpu', weights_only=False); s.w = e.get('est', e.get('state')); s.p = s.w['sai.weight'].shape[0] - 2
    def trunk(s, z):
        w = s.w; F = torch.nn.functional; h = F.silu(F.linear(z, w['c1.weight'], w['c1.bias'])); h = h + F.silu(F.linear(h, w['c2.weight'], w['c2.bias'])); o = F.linear(h, w['sai.weight'], w['sai.bias']); l = F.linear(z, w['lin.weight'], w['lin.bias'])
        return o[..., 0] + l[..., 0], o[..., 2:] + l[..., 1:], F.softplus(o[..., 1] + .5413) + .05
    def __call__(s, Z, Y, M, delay=2, spread=False):
        f, ph, sg = s.trunk(Z); w = torch.exp(s.w['lka']) * M / sg**2; g = float(torch.exp(-torch.exp(s.w['ltx']))); return apprentice(f, ph, w, Y, M, g, sg, delay, spread)

def apprentice(f, ph, w, Y, M, g, sg=None, delay=2, spread=False):
    """closed-form station memory: S_D = g S_{D-1} + G_{D-delay}; answer f + phi'(I + S)^-1 b"""
    B, D, H, p = ph.shape; pw = ph * w[..., None]; G = pw.mT @ ph; c = (pw.mT @ ((Y - f) * M)[..., None])[..., 0]; S = torch.zeros(B, D, p, p); b = torch.zeros(B, D, p)
    for t in range(delay, D): S[:, t] = g * S[:, t - 1] + G[:, t - delay]; b[:, t] = g * b[:, t - 1] + c[:, t - delay]
    L = torch.linalg.cholesky(S + torch.eye(p)); d = torch.cholesky_solve(b[..., None], L); m = f + (ph @ d)[..., 0]
    if not spread: return m
    u = torch.linalg.solve_triangular(L, ph.mT, upper=False); return m, sg * torch.sqrt(1 + (u * u).sum(-2))

def score(la, lb, ok, cell, first=45):
    """la, lb, ok [station, day, slot]; only days >= first"""
    k = ok[:, first:] > 0; W = k.shape[1] // 7; f = lambda e: np.where(k, e[:, first:], 0.)[:, :W * 7].reshape(len(e), W, -1).sum(2); a, b = f(la), f(lb); r = A.ganho_pool(a, b, cell); n = k[:, :W * 7].sum(); return dict(a=round(float(a.sum() / n), 4), b=round(float(b.sum() / n), 4), **r)
def line(name, r): return f"{name:42} MAE {r['a']:.4f} -> {r['b']:.4f} gain {r['ganho']:+.2f}% [{r['ic'][0]:+.2f}; {r['ic'][1]:+.2f}] better at {100 * r['melhoram']:.0f}% of {r['estacoes']}"

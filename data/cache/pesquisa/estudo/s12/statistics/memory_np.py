"""Own numpy implementation of the forward pass and of the closed-form memory (no code of the study), run with the saved weights on the CPU.
memory on day D = days e <= D - delay, weight exp(-rate (D - delay - e)); S = sum w phi phi', b = sum w phi (y - f), w = kappa / sigma^2, d = (I + S)^-1 b, forecast f + phi'd, spread sigma sqrt(1 + phi'(I+S)^-1 phi)"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, numpy as np
def table(version):
    """dense standardised inputs of the pool, built from the row table (same constants as the study: mean and spread of every 9th training row, clip at 5)"""
    d = f"{C.DATA}/linhas_pool/{'cru_temp_p3' if version == 'raw' else 'explora_pool_temp_p3'}/"; names = json.load(open(d + 'nomes.json')); y, s, h = (np.load(d + k + '.npy') for k in ('y', 's', 'h')); X = np.load(d + 'X.npy', mmap_mode='r'); ix = [i for i, n in enumerate(names) if n not in ('lead', 'models')]; tr = h < (C.DAY2 - 7) * 24
    am = np.asarray(X[np.flatnonzero(tr)[::9]])[:, ix]; me, sd = np.nanmean(am, 0), np.nanstd(am, 0) + 1e-6; ey = float(y[tr].std()); U = np.unique(s); pos = np.full(s.max() + 1, -1); pos[U] = np.arange(len(U)); a, dd, q = pos[s], h // 24, (h % 24) // 3; Z = np.zeros((len(U), int(h.max()) // 24 + 1, 8, len(ix)), np.float32)
    for i in range(0, len(y), 400000): j = slice(i, i + 400000); Z[a[j], dd[j], q[j]] = np.nan_to_num(np.clip((np.asarray(X[j])[:, ix] - me) / sd, -5, 5))
    Y = np.zeros(Z.shape[:3], np.float32); M = np.zeros_like(Y); Y[a, dd, q] = y / ey; M[a, dd, q] = 1; return Z, Y, M, ey, U, [names[i] for i in ix]
def folds(U):
    """held-out region of every station: 8-degree cells dealt into 5 folds with the study's seed"""
    J = json.load(open(f'{C.DATA}/explora_pool/pool.json')); la, lo = np.array(J['lat'], float), np.array(J['lon'], float); c = np.floor((la + 90) / 8).astype(int) * 100 + np.floor((lo + 180) / 8).astype(int); u, i = np.unique(c, return_inverse=True); return (np.random.default_rng(20261225).permutation(len(u)) % 5)[i][U]
silu = lambda x: x / (1 + np.exp(-x)); softplus = lambda x: np.logaddexp(0, x)
def trunk(w, z):
    h = silu(z @ w['c1.weight'].T + w['c1.bias']); h = h + silu(h @ w['c2.weight'].T + w['c2.bias']); o = h @ w['sai.weight'].T + w['sai.bias']; l = z @ w['lin.weight'].T + w['lin.bias']; return o[..., 0] + l[..., 0], o[..., 2:] + l[..., 1:], softplus(o[..., 1] + .5413) + .05
def weights(f):
    import torch
    e = torch.load(C.path('s8', f), map_location='cpu', weights_only=False); return {k: v.numpy().astype(np.float64) for k, v in e['est'].items()}
def memory(f, phi, sg, Y, M, rate, kappa, delay=2, start=0, spread=False, step=1.):
    """all stations at once; returns the forecast (and the spread) for every day"""
    n, D, H, p = phi.shape; S = np.zeros((n, p, p)); b = np.zeros((n, p)); g = np.exp(-rate); out = np.array(f, np.float64); sp = np.array(sg, np.float64); I = np.eye(p); W = kappa * M * step / sg ** 2; W[:, :start] = 0
    for d in range(D):
        S *= g; b *= g; e = d - delay
        if e >= 0: P = phi[:, e].astype(np.float64); w = W[:, e]; PW = P * w[..., None]; S += np.einsum('nhi,nhj->nij', PW, P); b += np.einsum('nhi,nh->ni', PW, Y[:, e] - f[:, e])
        P = phi[:, d].astype(np.float64); A = I + S
        if spread: sol = np.linalg.solve(A, np.concatenate([b[..., None], P.transpose(0, 2, 1)], -1)); out[:, d] += np.einsum('nhi,ni->nh', P, sol[..., 0]); sp[:, d] *= np.sqrt(1 + np.einsum('nhi,nih->nh', P, sol[..., 1:]))
        else: out[:, d] += np.einsum('nhi,ni->nh', P, np.linalg.solve(A, b[..., None])[..., 0])
    return (out, sp) if spread else out

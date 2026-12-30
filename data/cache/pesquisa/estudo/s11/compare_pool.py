"""Paired comparison at held-out regions. usage: compare_pool.py var A B [A B ...]   A, B = old:<label>:<seeds> (s8) | new:<label>:<seeds> (s11) | trees:<label>:<seeds> | filter
Prints MAE with the two-way clustered interval, CRPS, and the coverage of the 80 % interval. Every line goes to the ledger."""
import glob, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); import arnes as A, numpy as np
var = sys.argv[1]; z = np.load(sorted(glob.glob(f's8/p_{var}_*.npz'))[0]); Y, M, cell, ey = z['Y'], z['M'], z['cel'], float(z['ey'])
def read(r):
    if r == 'filter': return np.zeros_like(Y), None
    kind, label, seeds = r.split(':'); S = seeds.split(',')
    if kind == 'trees': return np.mean([np.load(f's8/{label}_{var}_s{q}.npy') for q in S], 0), None
    P = [np.load(f"{'s8/p' if kind == 'old' else 's11/pool'}_{var}_{label}_s{q}.npz")['P'] * ey for q in S]; m = np.mean([p[..., 0] for p in P], 0)
    return m, np.sqrt(np.mean([p[..., 1]**2 for p in P], 0))
def crps(m, s, y):
    from scipy.special import erf
    u = (y - m) / s; return s * (u * erf(u / np.sqrt(2)) + 2 * np.exp(-u * u / 2) / np.sqrt(2 * np.pi) - 1 / np.sqrt(np.pi))
def paired(la, lb):
    ok = M & np.isfinite(la) & np.isfinite(lb); W = ok.shape[1] // 7; f = lambda e: np.where(ok, e, 0.)[:, :W * 7].reshape(len(e), W, -1).sum(2); return A.ganho_pool(f(la), f(lb), cell), la[ok].mean(), lb[ok].mean()
for a, b in zip(sys.argv[2::2], sys.argv[3::2]):
    (ma, sa), (mb, sb) = read(a), read(b); r, x, y = paired(np.abs(Y - ma), np.abs(Y - mb)); print(f"{var}: {a} -> {b}: MAE {x:.4f} -> {y:.4f} gain {r['ganho']:+.2f}% {r['ic']} p={r['p']:.2g} better at {100 * r['melhoram']:.0f}% of {r['estacoes']} stations"); A.registra(f's11_{var}_{a}_vs_{b}', metric='MAE', **r)
    if sa is not None and sb is not None:
        r, x, y = paired(crps(ma, sa, Y), crps(mb, sb, Y)); c = [100 * (np.abs(Y - m) < 1.2816 * s)[M & np.isfinite(m)].mean() for m, s in ((ma, sa), (mb, sb))]; print(f"    CRPS {x:.4f} -> {y:.4f} gain {r['ganho']:+.2f}% {r['ic']} | 80 % interval covers {c[0]:.1f} -> {c[1]:.1f} %"); A.registra(f's11_{var}_{a}_vs_{b}_crps', metric='CRPS', cover80=[float(v) for v in c], **r)

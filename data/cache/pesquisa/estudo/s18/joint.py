"""Joint check of the survivors at the 14 cities (Amendment 31). Writes s18/joint.npz with the forecasts of every arm and the errors rebuilt with the network of each block."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.argv = [sys.argv[0], 'none']; import r2_analog as R; from r2_analog import *; import numpy as np, numba as nb, torch, piscina as Q
src = open('s18/d_forms.py').read(); src = src[src.index('@nb.njit'):src.index("s, w, g, dz = pairs")].replace('cache=True', 'cache=False'); exec(src)
torch.set_num_threads(int(os.environ.get('FIOS', 2))); names = [n for n in WEATHER if 'aifs' not in n]
# likeness learned in year 1 at the far stations of the pool
R.p = pool(1); R.ns, R.D = R.p['e'].shape[:2]; far = Q.longe(list(range(14)), Q.info())[R.p['U']]; E, M = errors((1,)); X = columns(names, 1); me, sd = np.nanmean(X, (0, 1, 2)), np.nanstd(X, (0, 1, 2)); std = lambda x: np.nan_to_num(np.clip((x - me) / sd, -5, 5)).astype(np.float32); V = std(X); del X
s, w, g, dz = pairs(E[far], M[far], V[far], 4000000); x = fit(dz, w, g, 40); del dz; a2, half, r = float(np.exp(x[0])), float(np.exp(x[1])), x[2:].astype(np.float32); print(f'{far.sum()} stations, amplitude {a2:.3f}, half-life {half:.0f} d', clock(), flush=True)
# one coefficient per age of the newest error, learned at the same stations; the noise is what the squares leave
i = np.flatnonzero(far)[::3]; coef = {}; tot = float((E[i]**2)[M[i] > 0].mean()); keep = M[i] > 0; keep[:, :120] = False
for lag in (1, 2, 3): O = answers(E[i], M[i], V[i] * r, lag, half, a2, tot - a2, .38, 150, 0, 64)[..., 3]; coef[lag] = float((O[keep] * E[i][keep]).sum() / (O[keep]**2).sum())
print('coefficients at 24, 48, 72 h', coef, 'mean square', round(tot, 3), clock(), flush=True); np.savez('s18/gp.npz', names=names, a2=a2, half=half, r=r, me=me, sd=sd, coef=[coef[1], coef[2], coef[3]], tot=tot); del V, E, M
# errors of the new model rebuilt with the network of each block, three seeds averaged
C = np.load('s5/cid_cru_temp_live.npz'); have = [str(n) for n in C['nomes']]; XC, an, esc, y = C['X'], C['an'], C['esc'], C['y']; BL = A.blocos(meses=4); si = torch.nn.functional.silu; src = open('s18/t6_leads.py').read(); exec(src[src.index('@nb.njit'):src.index("C = np.load(")].replace('cache=True', 'cache=False')); FC, SP = [], []
for block, (a, b) in enumerate(BL):
    nd = b // 24; f_, v_ = np.zeros((14, b, 3), np.float32), np.zeros((14, b, 3), np.float32)
    for seed in (1, 2, 3):
        q = torch.load(f's11/lead_raw_live_s{seed}_b{block}.pt', map_location='cpu', weights_only=False); W, ey = q['state'], float(q['ey']); J = [have.index(str(n)) for n in q['names']]; gk, kap = float(np.exp(-np.exp(W['log_slow'].item()))), float(np.exp(W['log_kappa'].item())); n = [k[:-7] for k in W if k.endswith('.weight')]
        for l in range(3):
            z = torch.from_numpy(np.nan_to_num(np.clip((XC[:, :b, l][..., J] - q['me']) / q['dp'], -5, 5)).astype(np.float32)); z = torch.cat([z, torch.full_like(z[..., :1], (l + 1) / 2)], -1).reshape(-1, len(J) + 1)
            with torch.no_grad(): u = si(z @ W[n[0] + '.weight'].T + W[n[0] + '.bias']); u = u + si(u @ W[n[1] + '.weight'].T + W[n[1] + '.bias']); o = u @ W[n[2] + '.weight'].T + W[n[2] + '.bias']; k = z @ W[n[3] + '.weight'].T + W[n[3] + '.bias']
            base = (o[:, 0] + k[:, 0]).numpy().reshape(14, nd, 24); ph = (o[:, 2:] + k[:, 1:]).numpy().reshape(14, nd, 24, -1); sg = (torch.nn.functional.softplus(o[:, 1] + .5413) + .05).numpy().reshape(14, nd, 24); rr = ((y[:, :b] - an[:, :b, l]) / esc[:, :b, l] / ey).reshape(14, nd, 24) - base; ww = np.where(np.isfinite(rr), kap / 3 / sg**2, 0).astype(np.float32)
            f_[..., l] += (an[:, :b, l] + esc[:, :b, l] * ey * (base + solve(ph, np.nan_to_num(rr).astype(np.float32), ww, ph, gk, l + 2)).reshape(14, -1)) / 3; v_[..., l] += (esc[:, :b, l] * ey * sg.reshape(14, -1))**2 / 3
    FC.append(f_); SP.append(np.sqrt(v_))
print('networks rebuilt', clock(), flush=True); Vc = [std(XC[:, :, l][..., [have.index(n) for n in names]]).reshape(14, -1, 24, len(names)) for l in range(3)]; saved = np.mean([np.load(f's8/cid_raw_live_s{s}.npz')['m'] for s in (1, 2, 3)], 0); T = y.shape[1]
def second(f_, s_, a, b, shuffle=False):
    """correction of the hours a..b from the errors of forecast f_ [city, hour, lead] up to b"""
    out = np.zeros((14, b - a, 3), np.float32); lo = max(0, a // 24 - 151)
    for l in range(3):
        u = ((y[:, :b] - f_[..., l]) / s_[..., l]).reshape(14, -1, 24)[:, lo:]; m = np.isfinite(u).astype(np.float32); u = np.where(m > 0, np.clip(u, -3, 3), 0).astype(np.float32); W = Vc[l][:, lo:b // 24] * r; W = shuffled(W) if shuffle else W; o = answers(u, m, W, l + 1, half, a2, tot - a2, .38, 150, 0, 64)[..., 3] if u.shape[1] > 100 else np.zeros(u.shape); out[..., l] = coef[l + 1] * o.reshape(14, -1)[:, a - b - 0 if False else (a // 24 - lo) * 24:] * s_[:, a:b, l]
    return out
new2, new2p = np.full(saved.shape, np.nan, np.float32), np.full(saved.shape, np.nan, np.float32)
for (a, b), f_, v_ in zip(BL, FC, SP): new2[:, a:b] = f_[:, a:b] + second(f_, v_, a, b); new2p[:, a:b] = f_[:, a:b] + second(f_, v_, a, b, True)
print('second memory on the rebuilt errors', clock(), flush=True); c = cities(); v3 = np.load('base/v3_visto.npy'); t = y[..., None]
def weighted(new, v):
    """weight of v per lead from the days before each two-month block, first block half and half"""
    out = np.full(new.shape, np.nan, np.float32); W = []
    for k, (a, b) in enumerate(A.blocos()):
        for l in range(3):
            if k == 0: w_ = .5
            else: q = slice(S0, a - 7 * 24); d, e = (v - new)[:, q, l], (y[:, None] if False else y)[:, q] - new[:, q, l]; g_ = np.isfinite(d) & np.isfinite(e); w_ = float(np.clip((d[g_] * e[g_]).sum() / (d[g_]**2).sum(), 0, 1))
            out[:, a:b, l] = (1 - w_) * new[:, a:b, l] + w_ * v[:, a:b, l]; W.append(round(w_, 2))
    return out, W
half_ = (saved + v3) / 2; J0, w0 = weighted(saved, v3); J1, w1 = weighted(new2, v3); s_pair = np.full(saved.shape, np.nan, np.float32); s_pair[:, S0:] = c['sd']
J2 = J0.copy(); f_ = np.where(np.arange(T)[None, :, None] >= S0, J0, np.nan)
for a, b in A.blocos(): J2[:, a:b] = J0[:, a:b] + second(np.nan_to_num(f_[:, :b], nan=np.nan), np.nan_to_num(s_pair[:, :b], nan=1.), a, b)
J1p, _ = weighted(new2p, v3); arms = dict(v3=v3, half=half_, new=saved, J0=J0, J1=J1, J2=J2, J3=new2, J1_placebo=J1p); np.savez_compressed('s18/joint.npz', **{k: v[:, S0:].astype(np.float32) for k, v in arms.items()}); print('weights of v3, days 1/2/3 per block: J0', w0, 'J1', w1)
err = {k: abs(t - v)[:, S0:] for k, v in arms.items()}; ok = np.all([np.isfinite(e) for e in err.values()], 0); err = {k: np.where(ok, e, np.nan) for k, e in err.items()}
for k, e in err.items(): print(f'{k:12} MAE {np.nanmean(e, (0, 1)).round(4)} Brazil {np.nanmean(e[:4], (0, 1)).round(4)}')
for a, b in (('v3', 'half'), ('v3', 'J0'), ('v3', 'J1'), ('v3', 'J2'), ('v3', 'J3'), ('J0', 'J1'), ('J0', 'J1_placebo'), ('J0', 'J2'), ('J1', 'J2'), ('J3', 'J1'), ('new', 'J3')):
    q = A.ganho_t(err[a], err[b]); z = A.ganho_t(err[a], err[b], cid=BR); d = [A.ganho_t(err[a][..., l:l + 1], err[b][..., l:l + 1])['ganho'] for l in range(3)]; show(f'joint, {b} against {a}', q, f"days {d} Brazil {z['ganho']:+.2f} {z['ic']}"); note(f'joint_{b}_vs_{a}', q, days=d, brazil=[z['ganho'], *z['ic']])

"""H-T6: one station vector for the three days ahead? The frozen networks of raw_live (3 seeds, each used only in the block it was made for); only the closed-form memory changes.
now: the memory of lead l learns from the errors of lead l. all: from the errors of the three leads that are known when the forecast is issued, with the same total weight (1/3 each) or full weight each. Scored inside the average with v3. First line checks that the saved forecasts are reproduced."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
import numba as nb, torch
torch.set_num_threads(int(os.environ.get('FIOS', 2))); nb.set_num_threads(int(os.environ.get('FIOS', 2)))
@nb.njit(fastmath=True, parallel=True, cache=True)
def solve(Fs, Rs, Ws, Ft, g, delay):
    """rows of whole days <= D - delay teach day D. Fs [city, day, row, p], Ws = weights (0 = missing); returns the correction for the rows Ft [city, day, hour, p]"""
    S, D, H, p = Fs.shape; H2 = Ft.shape[2]; m = np.zeros((S, D, H2), np.float32)
    for s in nb.prange(S):
        A_ = np.zeros((p, p)); b = np.zeros(p); L = np.zeros((p, p)); c = np.zeros(p)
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
            for i in range(p - 1, -1, -1):
                z = c[i]
                for k in range(i + 1, p): z -= L[k, i] * c[k]
                c[i] = z / L[i, i]
            for h in range(H2):
                a = 0.
                for i in range(p): a += Ft[s, t, h, i] * c[i]
                m[s, t, h] = a
    return m
C = np.load('s5/cid_cru_temp_live.npz'); have = [str(n) for n in C['nomes']]; X, an, esc, y = C['X'], C['an'], C['esc'], C['y']; v3 = np.load('base/v3_visto.npy'); BL = A.blocos(meses=4); si = torch.nn.functional.silu; keys = ('now', 'all, same total weight', 'all, full weight', 'day 1 and own lead'); M = {k: np.zeros(an.shape, np.float32) for k in keys}
for seed in (1, 2, 3):
    for block, (a, b) in enumerate(BL):
        q = torch.load(f's11/lead_raw_live_s{seed}_b{block}.pt', map_location='cpu', weights_only=False); E, me, dp, ey, names = q['state'], np.asarray(q['me']), np.asarray(q['dp']), float(q['ey']), [str(n) for n in q['names']]; J = [have.index(n) for n in names]; g, kap = float(np.exp(-np.exp(E['log_slow'].item()))), float(np.exp(E['log_kappa'].item())); nd = b // 24; F, PH, SG, R = [], [], [], []
        if seed == 1 and block == 0: print({k: tuple(v.shape) for k, v in E.items()}, 'half-life', round(np.log(2) / -np.log(g)), 'd, kappa', round(kap, 2))
        for l in range(3):
            z = torch.from_numpy(np.nan_to_num(np.clip((X[:, :b, l][..., J] - me) / dp, -5, 5)).astype(np.float32)); z = torch.cat([z, torch.full_like(z[..., :1], (l + 1) / 2)], -1).reshape(-1, z.shape[-1] + 1)
            with torch.no_grad():
                n = [k[:-7] for k in E if k.endswith('.weight')]; w = si(z @ E[n[0] + '.weight'].T + E[n[0] + '.bias']); w = w + si(w @ E[n[1] + '.weight'].T + E[n[1] + '.bias']); o = w @ E[n[2] + '.weight'].T + E[n[2] + '.bias']; k = z @ E[n[3] + '.weight'].T + E[n[3] + '.bias']
            f = (o[:, 0] + k[:, 0]).numpy().reshape(14, nd, 24); F.append(f); PH.append((o[:, 2:] + k[:, 1:]).numpy().reshape(14, nd, 24, -1)); SG.append((torch.nn.functional.softplus(o[:, 1] + .5413) + .05).numpy().reshape(14, nd, 24)); R.append(((y[:, :b] - an[:, :b, l]) / esc[:, :b, l] / ey).reshape(14, nd, 24) - f)
        W = [np.where(np.isfinite(r), kap / 3 / s**2, 0).astype(np.float32) for r, s in zip(R, SG)]; R = [np.nan_to_num(r).astype(np.float32) for r in R]; cat = lambda L: np.concatenate(L, 2)
        for l in range(3):
            for k, ws in ((keys[0], [float(j == l) for j in range(3)]), (keys[1], [1 / 3] * 3), (keys[2], [1.] * 3), (keys[3], [1. if j in (0, l) else 0. for j in range(3)])):
                use = [j for j in range(3) if ws[j] > 0]; m = solve(cat([PH[j] for j in use]), cat([R[j] for j in use]), cat([W[j] * ws[j] for j in use]).astype(np.float32), PH[l], g, l + 2); M[k][:, a:b, l] += (an[:, a:b, l] + esc[:, a:b, l] * ey * (F[l] + m).reshape(14, -1)[:, a:b]) / 3
    print('seed', seed, clock(), flush=True)
saved = np.mean([np.load(f's8/cid_raw_live_s{s}.npz')['m'] for s in (1, 2, 3)], 0); print('largest difference from the saved forecasts', np.nanmax(abs(saved - M['now'])[:, S0:]).round(4)); t = y[:, S0:, None]; cut = lambda f: abs(t - (v3[:, S0:] + f[:, S0:]) / 2); base = cut(saved)
for k in keys[1:]: r = A.ganho_t(base, cut(M[k])); q = A.ganho_t(base, cut(M[k]), cid=BR); d = [A.ganho_t(base[..., l:l + 1], cut(M[k])[..., l:l + 1])['ganho'] for l in range(3)]; al = A.ganho_t(abs(t - saved[:, S0:]), abs(t - M[k][:, S0:])); show(f'H-T6 memory taught by {k}, inside the average', r, f"days {d} Brazil {q['ganho']:+.2f} {q['ic']} | alone {al['ganho']:+.2f} {al['ic']}"); note(f'H-T6_{k}', r, days=d, brazil=[q['ganho'], *q['ic']], alone=[al['ganho'], *al['ic']])

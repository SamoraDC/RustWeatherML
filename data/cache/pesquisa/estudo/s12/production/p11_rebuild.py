"""What must be stored between runs? The free API gives a short past, so a stateless job rebuilds everything from the last W days.
Pool bed, 150 held-out stations x 8 dates spread over year 2, three days scored per date. Arms (raw network, 1800 and 600 steps, and the trees on the same table):
  whole      history inputs and station memory from the whole past (what the study scores)
  stateless  inputs and memory from the last W days only; the first 14 days of the slice are not learned, as in the study
  all_days   the same, but the first 14 days are learned too
  stored     memory stored between runs (whole past), inputs rebuilt from the last W days
  features   memory from the last W days, inputs from the whole past
usage: p11_rebuild.py W [W ...]"""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
import importlib, datetime as dt
import fast
import lightgbm as lgb
P10 = importlib.import_module('p10_stress_pool'); TAIL, ND = 3, 8; PF = P10.PER_FOLD
sc = scaling(); J, U, F, cell, phase = pool_stations(); L, _, _ = P10.sample(F); rng = np.random.default_rng(5)
dates = DAY2 + 25 + (np.arange(ND)[None, None] * 42 + rng.integers(0, 42, (5, PF, ND)))  # one date in each six weeks, any day of the week
doy = np.array([(dt.date(2024, 2, 1) + dt.timedelta(days=int(k))).timetuple().tm_yday for k in range(DAYS + 5)])


def season(first):
    """the study's sun position (arnes.sol) for slices that start on day first[i]"""
    def sol(n, lat, lon):
        h = np.arange(n); s = (h[None] % 24 + lon[:, None] / 15) % 24; d = doy[first[:, None] + (h // 24)[None]]; return s, ((d + np.where(lat[:, None] < 0, 182.6, 0)) / 365.25)
    return sol


def memory(net, Z, Y, M, upto):
    """coefficients d [q, p] and Cholesky factor at day `upto` [q] from sequences [q, day, slot, k] (days <= upto - 2); three days ahead each"""
    f, ph, sg = net.tronco(Z); w = torch.exp(net.lka) * M / sg ** 2; pw = ph * w[..., None]; G, c = pw.mT @ ph, (pw.mT @ ((Y - f) * M)[..., None])[..., 0]; e = torch.arange(Z.shape[1])[None]; out = []
    for t in range(TAIL):
        age = (upto + t)[:, None] - 2 - e; g = torch.where(age >= 0, torch.exp(-torch.exp(net.ltx) * age.clamp(min=0).float()), torch.zeros(())); S = (g[..., None, None] * G).sum(1); b = (g[..., None] * c).sum(1); out.append(torch.cholesky_solve(b[..., None], torch.linalg.cholesky(S + torch.eye(S.shape[-1])))[..., 0])
    return torch.stack(out, 1)


def answer(net, Z, d):
    f, ph, _ = net.tronco(Z); return (f + (ph @ d[..., None])[..., 0]).numpy()


if __name__ == '__main__':
    nets = {n: [network(f's8/m_cru_temp_{r}_s1_k{k}.pt') for k in range(5)] for n, r in (('ma18', 'longo'), ('ma6', 'base'))}; trees = [lgb.Booster(model_file=f'{CACHE}/trees_raw_k{k}.txt') for k in range(5)]; T_ = torch.from_numpy
    beds = [Pool(U[L[k]], J, phase) for k in range(5)]; W_all = [int(w) for w in sys.argv[1:]]; E = {}; g = np.concatenate([np.repeat(cell[L[k]], ND) for k in range(5)])
    def put(key, v): E.setdefault(key, []).append(v)
    with torch.no_grad():
        for k, b in enumerate(beds):
            t0 = time.time(); q = np.load(f'{CACHE}/clean_{k}.npz'); X = q['X'].reshape(PF, DAYS, 8, 50); m = q['m'].reshape(PF, DAYS, 8); truth = b.slots(b.O[..., 0]); r = truth - m; r[:, :14] = np.nan; Mk = np.isfinite(r).astype(np.float32); Y = np.nan_to_num(r / sc[2]).astype(np.float32); Zs = scale(X, sc)
            st = np.repeat(np.arange(PF), ND); D0 = dates[k].ravel(); tail = D0[:, None] + np.arange(TAIL)[None]; now = (st[:, None], tail); tt, mt = truth[now], m[now]; e = lambda f: np.abs(tt - f); Zn = T_(Zs[now]); d_all = {}
            put('base', e(mt)); put(('trees', 'whole'), e(mt + trees[k].predict(X[now].reshape(-1, 50), num_threads=2).reshape(mt.shape)))
            for n in nets:  # whole past, in pieces of stations
                net = nets[n][k]; d = []
                for i in range(PF): j = np.flatnonzero(st == i); z, y, o = (T_(v[i:i + 1]).expand(len(j), *v.shape[1:]) for v in (Zs, Y, Mk)); d.append(memory(net, z, y, o, T_(D0[j])))
                d_all[n] = torch.cat(d); put((n, 'whole'), e(mt + answer(net, Zn, d_all[n]) * sc[2]))
            for W in W_all:
                a = D0 - W; hours = a[:, None] * 24 + np.arange((W + TAIL) * 24)[None]; Zc = {q_: v[st[:, None], hours] for q_, v in b.Z.items()}; yc = b.O[..., 0][st[:, None], hours]; h = np.arange((W + TAIL) * 24).reshape(-1, 24); rows = np.stack([h[:, p::3].ravel() for p in b.phase[st]])
                Xc, mc = fast.features(Zc, yc, b.lat[st], b.lon[st], rows, sol=season(a)); nq = len(st); Xc = Xc.reshape(nq, W + TAIL, 8, 50); mc = mc.reshape(nq, W + TAIL, 8); rc = np.stack([yc[i][rows[i]] for i in range(nq)]).reshape(mc.shape) - mc; ok = np.isfinite(rc); Yc = np.nan_to_num(rc / sc[2]).astype(np.float32); Zc = scale(Xc, sc); Zt = T_(Zc[:, W:]); late = ok.copy(); late[:, :14] = False; up = torch.full((nq,), W)
                assert np.nanmax(np.abs(mc[:, W:] - mt)) < 1e-4
                put(('trees', 'stateless', W), e(mt + trees[k].predict(Xc[:, W:].reshape(-1, 50), num_threads=2).reshape(mt.shape)))
                Zw, Yw, Mw = (v[st[:, None], a[:, None] + np.arange(W + TAIL)[None]] for v in (Zs, Y, Mk))
                for n in nets:
                    net = nets[n][k]; d0 = memory(net, T_(Zc), T_(Yc), T_(late.astype(np.float32)), up); d1 = memory(net, T_(Zc), T_(Yc), T_(ok.astype(np.float32)), up); d2 = memory(net, T_(Zw), T_(Yw), T_(Mw), up)
                    put((n, 'stateless', W), e(mt + answer(net, Zt, d0) * sc[2])); put((n, 'all_days', W), e(mt + answer(net, Zt, d1) * sc[2])); put((n, 'stored', W), e(mt + answer(net, Zt, d_all[n]) * sc[2])); put((n, 'features', W), e(mt + answer(net, Zn, d2) * sc[2]))
            print(f'fold {k} {time.time() - t0:.0f}s', flush=True)
    E = {k: np.concatenate(v) for k, v in E.items()}; keys = list(E); np.savez_compressed(f'{CACHE}/rebuild.npz', g=g, keys=np.array([str(k) for k in keys]), **{f'e{i}': E[k].astype(np.float32) for i, k in enumerate(keys)})
    u = np.unique(g); B = np.random.default_rng(0).integers(0, len(u), (3000, len(u)))
    def change(a, c):
        ok = np.isfinite(a) & np.isfinite(c); a, c = np.where(ok, a, 0).sum((1, 2)), np.where(ok, c, 0).sum((1, 2)); A_ = np.array([a[g == x].sum() for x in u]); C_ = np.array([c[g == x].sum() for x in u]); s = 100 * (C_[B].sum(1) / A_[B].sum(1) - 1); return 100 * (C_.sum() / A_.sum() - 1), np.percentile(s, [2.5, 97.5])
    print('MAE whole past:', {k if k == 'base' else k[0]: round(float(np.nanmean(E[k])), 4) for k in E if k == 'base' or k[1] == 'whole'}, 'values', int(np.isfinite(E['base']).sum()))
    for key in keys:
        if key == 'base' or key[1] == 'whole': continue
        v, (lo, hi) = change(E[(key[0], 'whole')], E[key]); w, (l2, h2) = change(E[('trees', 'stateless', key[2])], E[key]); print(f'{key[0]:6} {key[1]:10} W={key[2]:3d}: MAE {np.nanmean(E[key]):.4f}  against the whole past {v:+.2f}% [{lo:+.2f}; {hi:+.2f}]   against trees rebuilt from W days {w:+.2f}% [{l2:+.2f}; {h2:+.2f}]'); log('rebuild_pool', arm=key[0], how=key[1], window=key[2], mae=float(np.nanmean(E[key])), loss=v, ci=[lo, hi], against_trees=w, ci_trees=[l2, h2])

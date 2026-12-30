"""Pool bed. 150 held-out stations (30 per regional fold), 0-6 h forecasts. The stress begins on a random day of each station (day 60-220 of year 2); 130 days are followed.
Only the days after the start are recomputed (before it nothing changes); the station memory always carries the whole past of the station (cached sums).
Arms, absolute error against the TRUE observation [station, day since the start, slot]:
  base    mean of the available models          ma18, ma6   raw network with 1800 / 600 steps        trees   raw table, absolute error (models of s12/simpler)
  ma18_c3, ma18_c2   the same network, residuals pulled back to 3 (2) sigma before they enter the memory (candidate guard; the inputs are not guarded); sensor stresses only
Suffix +qc: the rules of the pool archive (codigo/monta_pool.py) are applied to the reports first: 18 h or more of identical values, or more than 15 C from the median of the models, are dropped.
Suffix +gfs: where the ICON fields are missing, the same fields of GFS take their place (humidity, wind, gust, pressure, cloud).
usage: p10_stress_pool.py scenario [scenario ...]"""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
import fast
import lightgbm as lgb
PER_FOLD, FOLLOW = 30, 130
MODEL = {n: i for i, n in enumerate(('ecmwf', 'gfs', 'icon', 'gem', 'jma', 'mf', 'aifs'))}
ICON_FIELDS = ('RH', 'U', 'V', 'G', 'PR')
ARMS = {'ma18': ('ma18', None), 'ma6': ('ma6', None), 'ma18_c3': ('ma18', 3.), 'ma18_c2': ('ma18', 2.)}


def sample(F):
    rng = np.random.default_rng(11); L = np.stack([np.sort(rng.choice(F[k][1], PER_FOLD, replace=False)) for k in range(5)])
    return L, DAY2 + rng.integers(60, 221, (5, PER_FOLD)), rng.choice([-1., 1.], (5, PER_FOLD))


def span(start, days):
    h = np.arange(HOURS)[None]; a = start[:, None] * 24; return (h >= a) & (h < a + (days * 24 if days else 10 ** 9))


def night(lon): return (((np.arange(HOURS)[None] % 24 + lon[:, None] / 15) % 24 + 4) % 24) < 10  # solar 20 h to 6 h


def quality(y, T):
    """the two rules of the pool archive that the live parser lacks"""
    y = y.copy(); med = np.nanmedian(T, -1); y[np.abs(y - med) > 15] = np.nan
    for i in range(len(y)):
        j = np.flatnonzero(np.isfinite(y[i])); v = y[i, j]; cut = np.flatnonzero(np.r_[True, v[1:] != v[:-1], True])
        for a, b in zip(cut[:-1], cut[1:]):
            if j[b - 1] - j[a] >= 17: y[i, j[a:b]] = np.nan
    return y


def apply(name, b, start, sign):
    """changes the arrays the live job would receive; returns Z, the reported temperature and the value the forecast is judged by"""
    name, *flag = name.split('+'); Z = dict(b.Z); y = b.O[..., 0].copy(); truth = b.O[..., 0]; part = name.split(':'); kind = part[0]; S = len(start)
    def blank(keys2, keys1, s):
        for k in keys2: Z[k] = Z[k].copy(); Z[k][..., 2][s] = Z[k][..., 1][s] if 'gfs' in flag else np.nan
        for k in keys1: Z[k] = Z[k].copy(); Z[k][s] = Z['CG'][s] if 'gfs' in flag and k == 'C' else np.nan
    if kind == 'clean': pass
    elif kind == 'miss':  # miss:model:days, 0 = for ever
        s = span(start, int(part[2])); Z['T'] = Z['T'].copy()
        for q in part[1].split('-'):
            if q == 'icon': blank(ICON_FIELDS, ('C', 'SR'), s)
            if q == 'icon' and 'gfs' in flag: t = Z['T'][..., 1]; gapless = fast_gap(t, Z['RH'][..., 2]); Z['GAP'] = np.where(s, gapless, np.nan)
            Z['T'][..., MODEL[q]][s] = np.nan
            if q == 'gfs': blank((), ('CAPE', 'CG'), s)
    elif kind == 'phys': blank(ICON_FIELDS, ('C', 'SR', 'CAPE', 'CG'), span(start, int(part[1])))
    elif kind in ('step', 'stepnight'):  # new model version: constant shift (or shift at night only), random sign, for ever
        s = span(start, 0) & (night(b.lon) if kind == 'stepnight' else True); Z['T'] = Z['T'].copy()
        for q in part[1].split('-'): Z['T'][..., MODEL[q]] += np.where(s, sign[:, None] * float(part[2]), 0).astype(np.float32)
    elif kind == 'out': y[span(start, int(part[1]))] = np.nan
    elif kind == 'stuck':
        s = span(start, int(part[1]))
        for i in range(S): v = y[i, :start[i] * 24]; v = v[np.isfinite(v)][-1]; y[i][s[i] & np.isfinite(y[i])] = v
    elif kind == 'bias': y += np.where(span(start, int(part[1])), sign[:, None] * float(part[2]), 0).astype(np.float32)
    elif kind == 'move': y += np.where(span(start, 0), sign[:, None] * float(part[1]), 0).astype(np.float32); truth = y  # station moved or recalibrated: the new readings are the truth
    elif kind == 'round': y = np.round(y)
    else: raise ValueError(name)
    if 'qc' in flag: y = quality(y, Z['T'])
    return Z, y, truth


def fast_gap(t, rh): return np.stack([fast._gap(np.asarray(t[i], np.float64), np.asarray(rh[i], np.float64)) for i in range(len(t))])


def pieces(net, Z, Y, M, clip):
    f, ph, sg = net.tronco(Z); w = torch.exp(net.lka) * M / sg ** 2; r = (Y - f) * M
    if clip is not None: r = torch.clamp(r, -clip * sg, clip * sg)
    pw = ph * w[..., None]; return f, ph, sg, pw.mT @ ph, (pw.mT @ r[..., None])[..., 0]


def before(net, Z, Y, M, start, clip):
    """sums of the days <= start - 2, aged to the day of the start"""
    out = []
    for i in range(len(Z)): n = int(start[i]) - 1; _, _, _, G, c = pieces(net, *(torch.from_numpy(v[i:i + 1, :n]) for v in (Z, Y, M)), clip); g = torch.exp(-torch.exp(net.ltx) * (n - 1 - torch.arange(n)).float()); out.append(((g[:, None, None] * G[0]).sum(0), (g[:, None] * c[0]).sum(0)))
    return torch.stack([q[0] for q in out]), torch.stack([q[1] for q in out])


def after(net, Z, Y, M, A0, a0, clip):
    """Z, Y, M of the days start - 1 .. start + FOLLOW - 1; forecasts of the last FOLLOW days"""
    f, ph, sg, G, c = pieces(net, *(torch.from_numpy(v) for v in (Z, Y, M)), clip); n = Z.shape[1]; slow = torch.exp(net.ltx); D = torch.arange(1, n)[:, None]; age = D - 2 - torch.arange(n)[None]; K = torch.where(age >= 0, torch.exp(-slow * age.clamp(min=0).float()), torch.zeros(())); g = torch.exp(-slow * torch.arange(n - 1).float()); p = ph.shape[-1]
    S = (K @ G.reshape(len(Z), n, -1)).reshape(len(Z), n - 1, p, p) + g[None, :, None, None] * A0[:, None]; b = K @ c + g[None, :, None] * a0[:, None]; L = torch.linalg.cholesky(S + torch.eye(p)); d = torch.cholesky_solve(b[..., None], L); q = ph[:, 1:]; u = torch.linalg.solve_triangular(L, q.mT, upper=False)
    return (f[:, 1:] + (q @ d)[..., 0]).numpy(), (sg[:, 1:] * torch.sqrt(1 + (u * u).sum(-2))).numpy()


if __name__ == '__main__':
    sc = scaling(); J, U, F, cell, phase = pool_stations(); L, start, sign = sample(F); nets = {n: [network(f's8/m_cru_temp_{r}_s1_k{k}.pt') for k in range(5)] for n, r in (('ma18', 'longo'), ('ma6', 'base'))}
    folds = [int(k) for k in os.environ.get('FOLDS', '0,1,2,3,4').split(',')]; trees = [lgb.Booster(model_file=f'{CACHE}/trees_raw_k{k}.txt') for k in range(5)]; beds = {k: Pool(U[L[k]], J, phase) for k in folds}; past = {}; ii = np.arange(PER_FOLD)[:, None]
    with torch.no_grad():
        for k, b in beds.items():
            f = f'{CACHE}/before_{k}.npz'; q = np.load(f'{CACHE}/clean_{k}.npz'); X, m = q['X'].reshape(PER_FOLD, DAYS, 8, 50), q['m'].reshape(PER_FOLD, DAYS, 8)
            if not os.path.exists(f):
                r = b.slots(b.O[..., 0]) - m; r[:, :14] = np.nan; Mk = np.isfinite(r).astype(np.float32); Zs = scale(X, sc); Y = np.nan_to_num(r / sc[2]).astype(np.float32); s = {}
                for n, (net, clip) in ARMS.items(): s['S_' + n], s['b_' + n] = (t.numpy() for t in before(nets[net][k], Zs, Y, Mk, start[k], clip))
                np.savez(f, **s)
            w = start[k][:, None] - 1 + np.arange(FOLLOW + 1)[None]; past[k] = (X[ii, w], m[ii, w], w, {n: torch.from_numpy(v) for n, v in np.load(f).items()})
        print('loaded', flush=True)
        for name in sys.argv[1:]:
            f = f"{CACHE}/pool_{name.replace(':', '_')}.npz"
            if name.startswith('round'): print('round changes the whole past: use p10_full.py'); continue
            if os.path.exists(f) and 'TEST' not in os.environ: print(name, 'done before'); continue
            t = time.time(); c0 = time.process_time(); arms = [a for a in ARMS if '_c' not in a or name.split(':')[0] in ('clean', 'stuck', 'bias', 'move')]; E = {k: [] for k in ['base', 'trees', 'sd18'] + arms}
            for k, b in beds.items():
                Z, y, truth = apply(name, b, start[k], sign[k]); X, m, w, S0 = past[k]; X, m = X.copy(), m.copy()
                if name != 'clean': rows = b.pick[ii, w[:, 1:]].reshape(PER_FOLD, -1); x, v = fast.features(Z, y, b.lat, b.lon, rows); X[:, 1:] = x.reshape(PER_FOLD, FOLLOW, 8, 50); m[:, 1:] = v.reshape(PER_FOLD, FOLLOW, 8)
                at = lambda v: v[ii[..., None], b.pick[ii, w]]; r = at(y) - m; Mk = np.isfinite(r).astype(np.float32); Zs = scale(X, sc); Y = np.nan_to_num(r / sc[2]).astype(np.float32); tt, mt = at(truth)[:, 1:], m[:, 1:]; e = lambda fc: np.abs(tt - fc).astype(np.float32); E['base'].append(e(mt))
                for n in arms:
                    net, clip = ARMS[n]; u, s = after(nets[net][k], Zs, Y, Mk, S0['S_' + n], S0['b_' + n], clip); E[n].append(e(mt + u * sc[2]))
                    if n == 'ma18': E['sd18'].append((s * sc[2]).astype(np.float32))
                E['trees'].append(e(mt + trees[k].predict(X[:, 1:].reshape(-1, 50), num_threads=2).reshape(mt.shape)))
            E = {k: np.concatenate(v) for k, v in E.items()}
            if 'TEST' in os.environ:
                z = np.load(f); i = np.concatenate([np.arange(PER_FOLD) + PER_FOLD * k for k in folds]); print('TEST', name, {a: float(np.nanmax(np.abs(E[a] - z[a][i]))) for a in E}, 'missing equal', all((np.isnan(E[a]) == np.isnan(z[a][i])).all() for a in E), f'cpu {time.process_time() - c0:.1f}s'); continue
            np.savez_compressed(f, start=start.ravel() - DAY2, sign=sign.ravel(), st=L.ravel(), cell=cell[L.ravel()], **E); print(f'{name:22}', {k: round(float(np.nanmean(v)), 4) for k, v in E.items()}, f'{time.time() - t:.0f}s cpu {time.process_time() - c0:.0f}s', flush=True)

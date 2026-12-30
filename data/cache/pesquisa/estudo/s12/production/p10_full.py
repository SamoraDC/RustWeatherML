"""Pool bed. 150 held-out stations (30 per regional fold), 0-6 h forecasts. The stress begins on a random day of each station (day 60-220 of year 2); 130 days are followed.
Only the days after the start are recomputed (before it nothing changes); the station memory always carries the whole past of the station.
Arms, absolute error against the TRUE observation [station, day since the start, slot]:
  base    mean of the available models          ma18, ma6   raw network with 1800 / 600 steps        trees   raw table, absolute error (models of s12/simpler)
  ma18_c3, ma18_c2   the same network, residuals pulled back to 3 (2) sigma before they enter the memory (candidate guard; the inputs are not guarded)
Suffix +qc: the rules of the pool archive (codigo/monta_pool.py) are applied to the reports first: 18 h or more of identical values, or more than 15 C from the median of the models, are dropped.
usage: p10_stress_pool.py scenario [scenario ...]"""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
import fast
import lightgbm as lgb
PER_FOLD, FOLLOW = 30, 130
MODEL = {n: i for i, n in enumerate(('ecmwf', 'gfs', 'icon', 'gem', 'jma', 'mf', 'aifs'))}
ICON_FIELDS = ('RH', 'U', 'V', 'G', 'PR')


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
    name, *flag = name.split('+qc'); Z = dict(b.Z); y = b.O[..., 0].copy(); truth = b.O[..., 0]; part = name.split(':'); kind = part[0]; S = len(start)
    def blank(keys2, keys1, s):
        for k in keys2: Z[k] = Z[k].copy(); Z[k][..., 2][s] = np.nan
        for k in keys1: Z[k] = Z[k].copy(); Z[k][s] = np.nan
    if kind == 'clean': pass
    elif kind == 'miss':  # miss:model:days, 0 = for ever
        s = span(start, int(part[2])); Z['T'] = Z['T'].copy()
        for q in part[1].split('-'):
            Z['T'][..., MODEL[q]][s] = np.nan
            if q == 'icon': blank(ICON_FIELDS, ('C', 'SR'), s)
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
    if flag: y = quality(y, Z['T'])
    return Z, y, truth


if __name__ == '__main__':
    sc = scaling(); J, U, F, cell, phase = pool_stations(); L, start, sign = sample(F); nets = {n: [network(f's8/m_cru_temp_{r}_s1_k{k}.pt') for k in range(5)] for n, r in (('ma18', 'longo'), ('ma6', 'base'))}
    trees = [lgb.Booster(model_file=f'{CACHE}/trees_raw_k{k}.txt') for k in range(5)]; beds = [Pool(U[L[k]], J, phase) for k in range(5)]; past = []; ii = np.arange(PER_FOLD)[:, None]
    for k, b in enumerate(beds):
        f = f'{CACHE}/clean_{k}.npz'
        if not os.path.exists(f): X, m = fast.features(b.Z, b.O[..., 0], b.lat, b.lon, b.pick.reshape(PER_FOLD, -1)); np.savez(f, X=X, m=m)
        q = np.load(f); past.append((q['X'].reshape(PER_FOLD, DAYS, 8, 50), q['m'].reshape(PER_FOLD, DAYS, 8)))
    print('loaded', flush=True)
    for name in sys.argv[1:]:
        f = f"{CACHE}/pool_{name.replace(':', '_')}.npz"
        if os.path.exists(f) and name != 'clean': print(name, 'done before'); continue
        t = time.time(); E = {k: [] for k in ('base', 'ma18', 'ma6', 'trees', 'ma18_c3', 'ma18_c2', 'sd18')}
        for k, b in enumerate(beds):
            Z, y, truth = apply(name, b, start[k], sign[k]); days = start[k][:, None] + np.arange(FOLLOW)[None]; X, m = (q.copy() for q in past[k])
            if name.startswith('round'): X, m = fast.features(Z, y, b.lat, b.lon, b.pick.reshape(PER_FOLD, -1)); X, m = X.reshape(PER_FOLD, DAYS, 8, 50), m.reshape(PER_FOLD, DAYS, 8)
            elif name != 'clean': rows = b.pick[ii, days].reshape(PER_FOLD, -1); x, v = fast.features(Z, y, b.lat, b.lon, rows); X[ii, days] = x.reshape(PER_FOLD, FOLLOW, 8, 50); m[ii, days] = v.reshape(PER_FOLD, FOLLOW, 8)
            at = lambda v: b.slots(v); r = at(y) - m; r[:, :14] = np.nan; Mk = np.isfinite(r).astype(np.float32); Zs = scale(X, sc); Y = np.nan_to_num(r / sc[2]).astype(np.float32); tt = at(truth)[ii, days]; mt = m[ii, days]; e = lambda fc: np.abs(tt - fc).astype(np.float32); E['base'].append(e(mt))
            for n, net, clip in (('ma18', 'ma18', None), ('ma6', 'ma6', None), ('ma18_c3', 'ma18', 3.), ('ma18_c2', 'ma18', 2.)):
                u, s = forward_days(nets[net][k], Zs, Y, Mk, days, clip=clip); E[n].append(e(mt + u * sc[2]))
                if n == 'ma18': E['sd18'].append((s * sc[2]).astype(np.float32))
            E['trees'].append(e(mt + trees[k].predict(X[ii, days].reshape(-1, 50), num_threads=2).reshape(mt.shape)))
        E = {k: np.concatenate(v) for k, v in E.items()}
        np.savez_compressed(f, start=start.ravel() - DAY2, sign=sign.ravel(), st=L.ravel(), cell=cell[L.ravel()], **E); print(f'{name:22}', {k: round(float(np.nanmean(v)), 4) for k, v in E.items()}, f'{time.time() - t:.0f}s', flush=True)

"""C1-C3 continued: whole-degree reports treated as intervals, worst station-days removed, CRPS, independence of the clusters (spatial and weekly correlation of the gains), leave-one-region-out."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, numpy as np
m = C.meta(); ok, cell = m['ok'], m['cell']; L = C.load; mean = lambda *n: np.mean([L(x) for x in n], 0); obs = m['obs']; n_st, n_d, n_h = ok.shape
T3, M3 = mean('treel1_s1', 'treel1_s2', 'treel1_s3'), mean('ma_s1', 'ma_s2', 'ma_s3')
CL = {'C1 trees x3 -> MA filter x3': (T3, M3), 'C1r trees s1 -> RAW s1': (L('treel1_s1'), L('raw_s1')), 'C1R trees s1 -> RAW 1800': (L('treel1_s1'), L('raw_long_s1')), 'C2 no memory -> MA s1': (L('nomem_s1'), L('ma_s1')), 'C3 two-stage -> MA s1': (L('abl_duas'), L('ma_s1'))}
out = {k: {} for k in CL}
def line(name, f):
    row = []
    for k, (a, b) in CL.items(): r = f(a, b); out[k][name] = {q: v for q, v in r.items() if q not in ('gi', 'keep')}; row.append(C.show(r))
    print(f"{name:58}" + ' '.join(f'{x:24}' for x in row), flush=True)
print(' ' * 58 + ' '.join(f'{k.split()[0]:24}' for k in CL))
# ---- whole-degree reports: a value counts as rounded when it is whole AND more than half of the values of that station at that hour of day are whole
whole = np.isfinite(obs) & (np.abs(obs - np.round(obs)) < .02); share = np.where(ok, whole, 0).sum(1) / np.maximum(ok.sum(1), 1); rnd = ok & whole & (share[:, None, :] > .5); print(f'rounded observations: {100 * rnd.sum() / ok.sum():.1f} % of all, {100 * rnd[m["net"] == "metar"].sum() / ok[m["net"] == "metar"].sum():.1f} % at airports, {100 * rnd[m["net"] == "inmet"].sum() / ok[m["net"] == "inmet"].sum():.2f} % at INMET')
def P(loss, mask=None):
    k = ok if mask is None else ok & mask
    def f(a, b): A, B = (C.weekly(np.where(k, loss(e), 0.)) for e in (a, b)); return C.two_way(A, B, cell, np.arange(52))
    return f
zone = lambda e: np.where(rnd, np.maximum(np.abs(e) - .5, 0), np.abs(e)); unif = lambda e: np.where(rnd & (np.abs(e) < .5), e ** 2 + .25, np.abs(e)); rf = lambda e: np.where(rnd, np.abs(np.round(e)), np.abs(e)); air = np.broadcast_to((m['net'] == 'metar')[:, None, None], ok.shape)
print('-- whole-degree reports'); line('MAE, rounded rows only', P(np.abs, rnd)); line('MAE, airports, rows in tenths only', P(np.abs, air & ~rnd)); line('airports: distance to the interval obs +- 0.5', P(zone, air)); line('airports: expected error, truth uniform in obs +- 0.5', P(unif, air)); line('airports: forecast rounded too', P(rf, air)); line('all rows, distance to the interval', P(zone)); line('all rows, expected error', P(unif))
# ---- worst station-days
print('-- worst 5 % of station-days removed')
for t, pick in (('worst by the mean of both arms (neutral)', lambda x, y: x + y), ('worst for arm A removed (hurts B)', lambda x, y: x), ('worst for arm B removed (helps B)', lambda x, y: y)):
    def f(a, b):
        da, db = (np.where(ok, np.abs(e), 0).sum(2) / np.maximum(ok.sum(2), 1) for e in (a, b)); v = pick(da, db); has = ok.any(2); keep = v <= np.quantile(v[has], .95); return P(np.abs, np.broadcast_to(keep[..., None], ok.shape))(a, b)
    line(t, f)
def only(a, b): da, db = (np.where(ok, np.abs(e), 0).sum(2) / np.maximum(ok.sum(2), 1) for e in (a, b)); v = da + db; has = ok.any(2); return P(np.abs, np.broadcast_to((v > np.quantile(v[has], .95))[..., None], ok.shape))(a, b)
line('ONLY the worst 5 % (mean of both arms)', only)
def nost(a, b): r = P(np.abs)(a, b); gi = np.full(n_st, np.nan); gi[r['keep']] = r['gi']; k = gi < np.nanquantile(gi, .95); return P(np.abs, np.broadcast_to(k[:, None, None], ok.shape))(a, b)
line('5 % of stations with the largest gain removed', nost)
print('-- one region left out at a time (range of the gains)')
for r in np.unique(m['region']): line('without ' + r, P(np.abs, np.broadcast_to((m['region'] != r)[:, None, None], ok.shape)))
# ---- are the clusters independent?
print('-- correlation of the station gains with distance (pairs of stations), and of the weekly effects with lag')
lat, lon = m['lat'], m['lon']; D = C.km(lat[:, None], lon[:, None], lat[None], lon[None]); iu = np.triu_indices(n_st, 1); bins = [0, 150, 300, 600, 900, 1500, 2500, 4000, 20000]
for k, (a, b) in CL.items():
    r = P(np.abs)(a, b); z = (r['gi'] - r['gi'].mean()) / r['gi'].std(); pr = (z[:, None] * z[None])[iu]; d = D[iu]; cs = [pr[(d >= x) & (d < y)].mean() for x, y in zip(bins[:-1], bins[1:])]
    A, B = (C.weekly(np.where(ok, np.abs(e), 0.)) for e in (a, b)); R = B.sum(1) / A.sum(1); u = (-100 * (B - R[:, None] * A) / A.sum(1, keepdims=True)).mean(0); u = u - u.mean(); ac = [float((u[q:] * u[:-q]).sum() / (u ** 2).sum()) for q in (1, 2, 3, 4)]; out[k]['spatial correlation'] = dict(bins=bins, r=cs); out[k]['weekly autocorrelation'] = ac
    print(f"{k:30} by distance " + ' '.join(f'{x}-{y} km {c:+.2f};' for x, y, c in zip(bins[:-1], bins[1:], cs)) + ' | weekly lags 1-4 ' + ' '.join(f'{x:+.2f}' for x in ac))
# ---- CRPS where a spread exists; for the trees, one common causal recipe for both arms
S = lambda n: np.load(f'{C.CACHE}/sd_{n}.npy')
def crps_pair(ea, sa, eb, sb, mask=None):
    k = ok if mask is None else ok & mask; A, B = (C.weekly(np.where(k, C.crps_normal(np.where(k, e, 0), np.where(k, s, 1)), 0.)) for e, s in ((ea, sa), (eb, sb))); r = C.two_way(A, B, cell, np.arange(52)); return r, A.sum() / k[:, :364].sum(), B.sum() / k[:, :364].sum()
print('-- CRPS')
for t, a, sa, b, sb in (('C2 no memory -> MA', 'nomem_s1', 'nomem_s1', 'ma_s1', 'ma_s1'), ('C3 two-stage -> MA', 'abl_duas', 'abl_duas', 'ma_s1', 'ma_s1'), ('wide global -> MA', 'abl_grande', 'abl_grande', 'ma_s1', 'ma_s1'), ('RAW s1 -> MA filter s1', 'raw_s1', 'raw_s1', 'ma_s1', 'ma_s1')):
    r, x, y = crps_pair(L(a), S(sa), L(b), S(sb)); out.setdefault('CRPS', {})[t] = {q: v for q, v in r.items() if q not in ('gi', 'keep')}; print(f'{t:30} {x:.4f} -> {y:.4f}  {C.show(r)}')
def trail(e, half=30.):
    """causal spread: exponentially weighted mean absolute error of the arm itself at the same station, days <= D-2, x sqrt(pi/2); starts at the all-station mean"""
    a = np.where(ok, np.abs(e), 0).sum(2); n = ok.sum(2).astype(float); g = .5 ** (1 / half); s = np.zeros(n_st); c = np.zeros(n_st); o = np.zeros((n_st, n_d)); p0 = np.nanmean(np.abs(e[:, :30][ok[:, :30]]))
    for d in range(n_d):
        if d >= 2: s = g * s + a[:, d - 2]; c = g * c + n[:, d - 2]
        o[:, d] = (s + 40 * p0) / (c + 40)
    return np.broadcast_to(o[..., None] * np.sqrt(np.pi / 2), ok.shape)
warm = np.zeros(ok.shape, bool); warm[:, 28:] = True
for t, a, b in (('C1 trees x3 -> MA filter x3, same simple spread', T3, M3), ('C1r trees -> RAW s1, same simple spread', L('treel1_s1'), L('raw_s1')), ('C1R trees -> RAW 1800, same simple spread', L('treel1_s1'), L('raw_long_s1'))):
    r, x, y = crps_pair(a, trail(a), b, trail(b), warm); out['CRPS'][t] = {q: v for q, v in r.items() if q not in ('gi', 'keep')}; print(f'{t:50} {x:.4f} -> {y:.4f}  {C.show(r)}')
r, x, y = crps_pair(T3, trail(T3), M3, np.sqrt(np.mean([S(f'ma_s{k}') ** 2 for k in (1, 2, 3)], 0)), warm); print(f"{'C1 trees (simple spread) -> MA filter x3 (own spread)':50} {x:.4f} -> {y:.4f}  {C.show(r)}"); out['CRPS']['C1 own spread'] = {q: v for q, v in r.items() if q not in ('gi', 'keep')}
for n in ('ma_s1', 'raw_s1', 'raw_long_s1', 'nomem_s1', 'abl_duas'): e, s = L(n), S(n); print(f"coverage of the 80 % interval {n:12} {100 * (np.abs(e) < 1.2816 * s)[ok].mean():.1f} %  95 % interval {100 * (np.abs(e) < 1.96 * s)[ok].mean():.1f} %")
C.record('stress_pool2', out)

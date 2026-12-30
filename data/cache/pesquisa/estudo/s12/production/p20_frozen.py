"""Network frozen for 4, 8, 12 months. (1) Pool, saved forecasts: gain of the raw network and of the trees by month since training. (2) Cities, days 1-3: the network trained up to Jan 2025 against the ones refitted in May and September 2025, same hours.
Also: single against double precision, the reproduction of the saved city forecasts, and one more day of delay in the observations (Oslo's feed is one day late)."""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
import datetime as dt
t0 = time.time()
# ---------- (1) pool, by month
z = np.load('s8/p_cru_temp_longo_s1.npz'); zb = np.load('s8/p_cru_temp_base_s1.npz'); zf = np.load('s8/p_temp_base_s1.npz'); tr = np.load('s8/arvl1_temp_s1.npy')
eb = np.abs(z['Y']); e18 = np.abs(z['Y'] - z['P'][..., 0] * z['ey']); e6 = np.abs(zb['Y'] - zb['P'][..., 0] * zb['ey']); et = np.abs(zf['Y'] - tr); ok = z['M'] & zf['M'] & np.isfinite(et) & np.isfinite(e18); cel = z['cel']
mon = np.array([(dt.date(2025, 2, 1) + dt.timedelta(days=i)).month for i in range(365)]); order = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1]
def two(a, b, days): W = max(1, days.sum() // 7); k = np.flatnonzero(days)[:W * 7]; f = lambda e: np.where(ok, e, 0.)[:, k].reshape(len(e), W, -1).sum(2); return A.ganho_pool(f(a), f(b), cel)
print('pool, month since training | MAE base, trees on the filter, raw 600 steps, raw 1800 steps | gain % raw 1800 over base, over trees')
for i, m in enumerate(order):
    d = mon == m; q = ok[:, d]; g1, g2 = two(eb, e18, d), two(et, e18, d); print(f'  {i + 1:2d} (month {m:2d})', *[f'{e[:, d][q].mean():.4f}' for e in (eb, et, e6, e18)], f"| {g1['ganho']:+.2f} {g1['ic']} | {g2['ganho']:+.2f} {g2['ic']}")
    log('frozen_pool_month', month=i + 1, base=float(eb[:, d][q].mean()), trees=float(et[:, d][q].mean()), ma18=float(e18[:, d][q].mean()), gain_over_trees=g2['ganho'], ci=g2['ic'])
x = np.arange(12) - 5.5; gs = [two(et, e18, mon == m)['ganho'] for m in order]; print('  slope of the gain over the trees per month of age', np.round((x * np.array(gs)).sum() / (x * x).sum(), 3))
for n, sel in (('months 1-4', order[:4]), ('5-8', order[4:8]), ('9-12', order[8:])): d = np.isin(mon, sel); g = two(et, e18, d); g1 = two(eb, e18, d); print(f'  {n:10} over trees {g["ganho"]:+.2f} {g["ic"]} | over base {g1["ganho"]:+.2f} {g1["ic"]}'); log('frozen_pool_block', block=n, over_trees=g['ganho'], ci=g['ic'], over_base=g1['ganho'], ci_base=g1['ic'])
# ---------- (2) cities
C = np.load('s5/cid_cru_temp.npz'); X, an, y = C['X'], C['an'], C['y']; sc = scaling(); assert list(C['nomes']) == NAMES; Xs = scale(X, sc); r = (y[..., None] - an) / sc[2]; T = X.shape[1]; nd = T // 24
def city(net, dtype=torch.float32, extra=0, leads=(0, 1, 2)):
    P = np.full((14, T, 3), np.nan)
    for l in leads:
        q = r[..., l].reshape(14, nd, 24); ok_ = np.isfinite(q); u, s = forward(net, Xs[:, :, l].reshape(14, nd, 24, -1), np.nan_to_num(q), ok_.astype(float), delay=l + 2 + extra, weight=1 / 3, dtype=dtype, batch=7); P[:, :, l] = an[..., l] + sc[2] * u.reshape(14, T)
    return P
nets = {a: network(f's8/mc_cru_temp_base_s1_{a}.pt') for a in (8784, 11664, 14592)}; R = {a: city(n) for a, n in nets.items()}; saved = np.load('s8/cid_cru_temp_base_s1.npz')['m']; B = A.blocos(meses=4)
for (a, b) in B: print('saved forecasts reproduced, block', a, 'max diff C', np.nanmax(np.abs(R[a][:, a:b] - saved[:, a:b])).round(5))
v3 = np.load('base/v3_visto.npy'); e = lambda P, a, b: np.abs(y[:, a:b, None] - P[:, a:b])
print('cities, days 1-3: gain % of the refitted network over the frozen one (positive = refit helps)')
for a, b in B[1:]:
    for old in [k for k in R if k < a]: g = A.ganho_t(e(R[old], a, b), e(R[a], a, b)); h = A.ganho_t(e(R[old], a, b), e(R[a], a, b), cid=range(4)); print(f'  block {a}: network of hour {old} -> refitted: {g["ganho"]:+.3f} {g["ic"]} | Brazil {h["ganho"]:+.3f} {h["ic"]} | MAE {np.nanmean(e(R[old], a, b), (0, 1)).round(4)} -> {np.nanmean(e(R[a], a, b), (0, 1)).round(4)}'); log('refit_cities', block=a, trained=old, gain=g['ganho'], ci=g['ic'], brazil=h['ganho'], ci_brazil=h['ic'])
a, b = B[0][0], B[-1][1]
for n, P in (('frozen since Jan 2025', R[8784]), ('refitted every 4 months', saved)): g = A.ganho_t(e(v3, a, b), e(P, a, b)); bl = A.ganho_t(e(v3, a, b), e((P + v3) / 2, a, b)); print(f'  {n:26} against v3 {g["ganho"]:+.2f} {g["ic"]} | half-half blend against v3 {bl["ganho"]:+.2f} {bl["ic"]}'); log('frozen_vs_v3', arm=n, gain=g['ganho'], ci=g['ic'], blend=bl['ganho'], ci_blend=bl['ic'])
# ---------- precision
R64 = city(nets[14592], torch.float64); d = np.abs(R64 - R[14592])[:, 14592:]; print('single against double precision, last block: max', np.nanmax(d), 'C, mean', np.nanmean(d)); log('precision', max=float(np.nanmax(d)), mean=float(np.nanmean(d)))
# ---------- one more day of delay
L8 = city(nets[8784], extra=1); g = A.ganho_t(e(R[8784], a, b), e(L8, a, b)); print('memory one day older: gain', g['ganho'], g['ic'], '| Oslo', g['por'][8]); log('extra_delay_day_memory_only', gain=g['ganho'], ci=g['ic'], oslo=g['por'][8])
print(f'{time.time() - t0:.0f}s')

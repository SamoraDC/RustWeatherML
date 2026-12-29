"""(f) 14 cities, days 1-3: online ridge per city and lead, closed form, no training at all. Delay as in the model under attack: memory holds days <= D - l - 2 for lead index l. Rows are hourly, weight 1/3.
 A  ridge alone on (constant + 50 raw inputs), target = observation - mean of the models; settings chosen on pool stations in year 1 (s02: half-life 60 d, precisions 10 and 100)
 B  ridge on the residual of v3 (walk-forward, from Aug 2024); settings chosen on pool stations for a ridge on top of a global model (s05b: 120 d, 60 and 600)"""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib import *; import ridge as Rg
z = np.load(f'{ROOT}/s5/cid_cru_temp.npz'); q = np.load(f'{C}/meta_raw.npz'); N = [str(n) for n in q['names']]; assert N == [str(n) for n in z['nomes']]; ey = float(q['ey']); X = np.nan_to_num(np.clip((z['X'] - q['me']) / q['dp'], -5, 5)).astype(np.float32); an, y = z['an'], z['y'][..., None]; T = X.shape[1]; nd = T // 24; v3 = np.load(f'{ROOT}/base/v3_visto.npy')
def city_ridge(base, half, l0, l1, extra=None):
    """forecast base + online ridge on the residual of base, [city, hour, lead]"""
    P = np.full(an.shape, np.nan, np.float32); r = (y - base) / ey
    for l in range(3):
        F = np.concatenate([np.ones((14, nd, 24, 1), np.float32), X[:, :, l].reshape(14, nd, 24, -1)], -1); a = r[..., l].reshape(14, nd, 24); ok = np.isfinite(a); u, _ = Rg._run(F, np.nan_to_num(a).astype(np.float32), ok.astype(np.float32) / 3, np.array([[l0] + [l1] * (F.shape[-1] - 1)]), .5 ** (1 / half), l + 2, 0, False); P[..., l] = base[..., l] + u[0].reshape(14, T) * ey
    return P
h = np.arange(T); yr2 = (h >= A.hora(2025, 2, 1))[None, :, None]; ma = np.load(f'{ROOT}/s8/cid_cru_temp_lead_visto_s1.npz')['m']; tr = np.load(f'{ROOT}/s4/UP_enc.npy'); spc = np.load(f'{ROOT}/s4/SPC_s1.npy')
F = {'A ridge alone (60 d; 10, 100)': city_ridge(an, 60., 10., 100.), 'B v3 + ridge (120 d; 60, 600)': city_ridge(v3, 120., 60., 600.), 'C old trees (pool + cities, L2) + ridge': city_ridge(spc, 120., 60., 600.)}; np.savez(f'{OUT}/cities_ridge.npz', A=F['A ridge alone (60 d; 10, 100)'], B=F['B v3 + ridge (120 d; 60, 600)'])
ok = yr2 & np.isfinite(y) & np.isfinite(ma) & np.isfinite(v3) & np.isfinite(tr) & np.isfinite(spc) & np.all([np.isfinite(f) for f in F.values()], 0); e = lambda p: np.where(ok, np.abs(y - p), np.nan); d = lambda p: np.nanmean(e(p), (0, 1)).round(4)
def show(n, a, p): g, b = A.ganho_t(e(a), e(p)), A.ganho_t(e(a), e(p), cid=range(4)); print(f"{n:72s} {d(p)} all {g['ganho']:+.2f} [{g['ic'][0]:+.2f}; {g['ic'][1]:+.2f}]  Brazil {b['ganho']:+.2f} [{b['ic'][0]:+.2f}; {b['ic'][1]:+.2f}]", flush=True); log(script='s11', name=n, all=g, brazil=b)
print('v3', d(v3), 'scored', int(ok.sum()))
for n, p in F.items(): show(f'v3 -> {n}', v3, p); show(f'v3 -> half-half with v3: {n}', v3, .5 * p + .5 * v3)
show('v3 -> old trees unseen + v3', v3, .5 * tr + .5 * v3); show('v3 -> mean of v3, ridge alone, old trees seen', v3, (v3 + F['A ridge alone (60 d; 10, 100)'] + spc) / 3); show('v3 -> .5 v3 + .25 ridge alone + .25 old trees seen', v3, .5 * v3 + .25 * F['A ridge alone (60 d; 10, 100)'] + .25 * spc); show('v3 -> MA raw seen', v3, ma); show('v3 -> MA raw seen + v3  [C4]', v3, .5 * ma + .5 * v3); show('v3 -> MA raw seen, ridge alone, v3 (thirds)', v3, (ma + F['A ridge alone (60 d; 10, 100)'] + v3) / 3)
print('sensitivity (not used for any claim), ridge alone:', {(a, b, c): d(city_ridge(an, a, b, c)).tolist() for a, b, c in ((60., 10., 30.), (60., 10., 300.), (120., 10., 100.), (365., 10., 100.))})

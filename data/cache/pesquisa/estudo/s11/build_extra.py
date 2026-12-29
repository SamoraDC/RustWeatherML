"""Raw inputs at days 1-3 for the pool stations that have archived fixed-lead forecasts (H-M19). Same function as the pool and the cities (s8/crua.py).

usage: build_extra.py [plain|light]   (history columns of s11/history.py appended; the rain of these stations was not downloaded, so rain columns stay missing)
Writes s5/extra_cru_temp[_plain].npz: X[station, hour, lead, k], an, esc, y, station (index in the pool), names. GFS cape and cloud were not downloaded for these stations: missing, so they become the average value after scaling.
Issue rule: lead l uses observations up to 24(l+1) h before the target hour and forecasts of the same fixed lead only.
"""
import glob, json, os, sys, time, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, '..', 's8'), os.path.join(HERE, '..')]
import arnes as A, crua, numpy as np, vento as W
sys.path.insert(0, HERE); import history as H; kind = sys.argv[1] if len(sys.argv) > 1 else ''
warnings.simplefilter('ignore'); t0 = time.time(); src = f'{A.R}/previas'
J = json.load(open(f'{A.R}/explora_pool/pool.json')); O = np.load(f'{A.R}/explora_pool/obs.npy', mmap_mode='r'); T = O.shape[1]
have = lambda d: {os.path.basename(f).split('_')[0] for f in glob.glob(f'{src}/{d}/*.json')}
ix = [i for i, n in enumerate(J['nomes']) if J['usa'][i] and n in have('pool_t') & have('pool_f')]
F = ['dew_point_2m', 'cloud_cover', 'wind_speed_10m', 'wind_direction_10m', 'wind_gusts_10m', 'pressure_msl', 'shortwave_radiation']
temp = np.full((len(ix), T, 3, 7), np.nan, np.float32); icon = np.full((len(ix), T, 3, 7), np.nan, np.float32); used = set()
for a, i in enumerate(ix):
    for d, out in (('pool_t', temp), ('pool_f', icon)):
        for f in glob.glob(f"{src}/{d}/{J['nomes'][i]}_*.json"):
            h = json.load(open(f))['hourly']; first = np.datetime64(h['time'][0]); at = int((first - np.datetime64('2024-02-01T00')) / np.timedelta64(1, 'h')); n = len(h['time'])
            for l in range(3):
                for q in range(7):
                    key = f'temperature_2m_previous_day{l + 1}_{A.M7[q]}' if d == 'pool_t' else f'{F[q]}_previous_day{l + 1}'; used.add(key); out[a, at:at + n, l, q] = np.array(h[key], np.float32)
obs = np.asarray(O[ix]); lat, lon, elev = (np.array(J[k], float)[ix] for k in ('lat', 'lon', 'elev')); got = {}
for l in range(3):
    t = temp[:, :, l]; dew, cloud, ws, wd, gust, pres, sun = (icon[:, :, l, q] for q in range(7)); only = lambda x: np.concatenate([np.full((*x.shape, 2), np.nan, np.float32), x[..., None], np.full((*x.shape, 4), np.nan, np.float32)], -1)
    u, v = W.uv(ws, wd); e = lambda c: 17.625 * c / (243.04 + c); Z = dict(T=t, RH=only(100 * np.exp(e(dew) - e(t[..., 2]))), U=only(u), V=only(v), G=only(gust), C=cloud, PR=only(pres), SR=sun, CAPE=np.full_like(sun, np.nan), CG=np.full_like(sun, np.nan))
    X, names, base, scale, y = crua.atributos_crus('temp', Z, lat, lon, obs, 24 * (l + 1))
    if kind: X = np.concatenate([X, getattr(H, kind)(Z, np.full_like(t, np.nan), obs[..., 2].astype(np.float64), lat, lon, elev, 24 * (l + 1))], -1); names = names + getattr(H, kind.upper())
    if not got: got = dict(X=np.full((len(ix), T, 3, X.shape[2]), np.nan, np.float32), an=np.full((len(ix), T, 3), np.nan, np.float32), esc=np.full((len(ix), T, 3), np.nan, np.float32), y=y.astype(np.float32))
    base = np.where(np.isfinite(t).sum(-1) >= 4, base, np.nan)  # an hour counts only with at least four models
    got['X'][:, :, l], got['an'][:, :, l], got['esc'][:, :, l] = X, base, scale
got['an'][:, :A.hora(2024, 8, 15)] = np.nan  # the first two weeks only feed the 14-day averages
tail = f'_{kind}' if kind else ''; C = np.load(f's5/cid_cru_temp{tail}.npz'); assert names == list(C['nomes']); np.savez(f's5/extra_cru_temp{tail}.npz', station=np.array(ix), nomes=np.array(names), **got)
r = np.abs(got['y'][..., None] - got['an']); c = np.abs(C['y'][..., None] - C['an']); w = slice(A.hora(2024, 8, 15), A.hora(2025, 8, 1)); print(f"{len(ix)} stations, {np.isfinite(r).sum()} rows, plain mean of the models: MAE days 1-3 extra {np.nanmean(r, (0, 1)).round(3)}, cities in the same months {np.nanmean(c[:, w], (0, 1)).round(3)}, {time.time() - t0:.0f}s")
for k, n in enumerate(names): a, b = got['X'][:, w, 0, k], C['X'][:, w, 0, k]; print(f'  {n:14} extra {np.nanpercentile(a, [1, 50, 99]).round(2) if np.isfinite(a).any() else "missing"} cities {np.nanpercentile(b, [1, 50, 99]).round(2)}')

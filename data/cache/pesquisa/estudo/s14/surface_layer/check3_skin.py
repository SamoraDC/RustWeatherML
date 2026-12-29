"""Check 3. The weather models' own surface energy balance: skin temperature, heat fluxes, soil moisture and 850 hPa temperature at 37 points (14 cities, 7 neighbours, 16 airports).
A station whose exposure differs from the grid cell should err in proportion to (T at 2 m - T of the skin): T2 = Ts + a(z/L)(T1 - Ts), so the error is (a_station - a_model)(T1 - Ts).
Year 1, 0-6 h forecasts, network that never saw the region of the point, hourly rows (each weighs 1/3 of a training row)."""
import json, os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import common as C, numpy as np, warnings; warnings.simplefilter('ignore')
import crua, history, torch
t0 = time.time(); A, R, N1, ND = C.A, C.R, C.N1, C.ND; J = json.load(open(f'{R}/explora/pontos.json')); lat, lon, elev = (np.array(J[k], float) for k in ('lat', 'lon', 'elev')); n = len(lat); X_names = J['extras']
g = lambda k: np.asarray(np.load(f'{R}/explora/{k}.npy', mmap_mode='r')[:, :N1], np.float32); x = np.load(f'{R}/explora/Z_X.npy', mmap_mode='r'); ext = lambda k: np.asarray(x[:, :N1, X_names.index(k)], np.float32); O = g('OBS_todos'); ZC = g('Z_C')
Z = dict(T=g('Z_T'), RH=g('Z_RH'), U=g('Z_U'), V=g('Z_V'), G=g('Z_G'), C=ZC[..., 2], PR=g('Z_PR'), SR=ext('dwd_icon/direct_radiation') + ext('dwd_icon/diffuse_radiation'), CAPE=ext('ncep_gfs025/cape'), CG=ZC[..., 1]); P = g('Z_P')
X, names, base, _, y = crua.atributos_crus('temp', Z, lat, lon, O, 24); X = np.concatenate([X, history.plain(Z, P, O[..., 2].astype(np.float64), lat, lon, elev, 24)], -1)
f = f'{C.HERE}/norm_plain.npz'
if not os.path.exists(f): d = f'{R}/linhas_pool/cru_temp_plain_p3/'; h = np.load(d + 'h.npy'); tr = np.flatnonzero(h < C.LIM * 24); a = np.asarray(np.load(d + 'X.npy', mmap_mode='r')[tr[::9]]); np.savez(f, me=np.nanmean(a, 0), dp=np.nanstd(a, 0) + 1e-6, ey=np.load(d + 'y.npy')[tr].std(), names=json.load(open(d + 'nomes.json')))
q = np.load(f); assert list(q['names'][:50]) == names; ey = float(q['ey']); day = lambda a: a[:, :ND * 24].reshape(n, ND, 24, *a.shape[2:]); z = day(np.nan_to_num(np.clip((X - q['me']) / q['dp'], -5, 5)).astype(np.float32)); Y = day((y - base) / ey); M = np.isfinite(Y); M[:, :14] = False
# the network of the region that holds the nearest pool station
JP = C.Q.info(); U = np.flatnonzero(JP['usa']); F5 = C.folds(U)[0]; reg = np.zeros(len(U), int)
for k in range(5): reg[F5[k][1]] = k
near = np.array([np.argmin(C.Q.km(a, b, JP['lat'][U], JP['lon'][U])) for a, b in zip(lat, lon)]); fold = reg[near]; m, sd = np.zeros_like(Y, np.float32), np.ones_like(Y, np.float32)
for k in range(5):
    i = np.flatnonzero(fold == k); st = {a: b.numpy() for a, b in torch.load(f'{C.EST}/s11/net_cru_temp_plain_s1_k{k}.pt', map_location='cpu', weights_only=False)['state'].items()}; st['log_kappa'] = st['log_kappa'] - np.float32(np.log(3))
    if len(i): m[i], sd[i] = C.forward(st, z[i], np.nan_to_num(Y[i]).astype(np.float32), M[i].astype(np.float32))
r = np.where(M, (np.nan_to_num(Y) - m) * ey, 0).astype(np.float32); sd = sd * ey; e = np.where(M, np.nan_to_num(Y) * ey, 0); ok = M.copy(); ok[:, :28] = False; print(f'{n} points, {ok.sum()} hours; MAE mean of the models {np.abs(e)[ok].mean():.3f}, network {np.abs(r)[ok].mean():.3f}; {time.time() - t0:.0f}s', flush=True)
def series(model, var):
    """[point, hour] of year 1; 3-hourly fields joined by straight lines (both ends belong to the same run at fixed leads)"""
    p = f'{R}/series/{model}/{var}'; j = json.load(open(p + '.json')); s = j['passo'] // 3600; a = np.load(p + '.npy', mmap_mode='r'); h0 = 1706745600 // 3600; t = j['t0'] // 3600 + np.arange(a.shape[1]) * s; i = np.flatnonzero((t >= h0 - s) & (t <= h0 + N1 + s)); v = np.asarray(a[:, i], np.float32); hh = h0 + np.arange(N1); return np.stack([np.interp(hh, t[i], w, np.nan, np.nan) for w in v]).astype(np.float32)
S, night = np.nan_to_num(Z['SR']), (crua.A is not None) * (history.F.sun(N1, lat, lon) < 0); W = np.hypot(Z['U'][..., 1], Z['V'][..., 1]); sun = S / 800; col = lambda a: day(np.asarray(a, np.float32)); split = lambda a: [col(np.clip(a, 0, None)), col(np.clip(a, None, 0))]; sets = {}
Tg, Tsg, Te, Tse = series('ncep_gfs013', 'temperature_2m'), series('ncep_gfs013', 'surface_temperature'), series('ecmwf_ifs025', 'temperature_2m'), series('ecmwf_ifs025', 'surface_temperature'); xg, xe = Tg - Tsg, Te - Tse
Hs, Le = series('ncep_gfs013', 'sensible_heat_flux'), series('ncep_gfs013', 'latent_heat_flux'); mid = S > 400; print('sign and size at S > 400: H', np.nanmedian(Hs[mid]).round(0), 'LE', np.nanmedian(Le[mid]).round(0), '| at night: H', np.nanmedian(Hs[night]).round(1), '| T2 - Tskin (GFS, IFS) by day', np.nanmedian(xg[mid]).round(2), np.nanmedian(xe[mid]).round(2), 'by night', np.nanmedian(xg[night]).round(2), np.nanmedian(xe[night]).round(2), flush=True)
sets['T2 - Tskin, GFS'] = split(xg); sets['T2 - Tskin, IFS'] = split(xe); sets['T2 - Tskin, both'] = split(xg) + split(xe)
Rb = 9.81 * 10 / (Tg + 273.15) * xg / np.maximum(W, .5)**2; fR = np.where(Rb >= 0, np.exp(-10 * np.clip(Rb, 0, 5) - 25 * np.clip(Rb, 0, 5)**2), np.sqrt(1 - 16 * np.clip(Rb, -5, 0))); sets['mixing W x (T2-Tskin) x f(Rb)'] = split(W * xg * fR) + split(xg)
sets['GFS sensible and latent heat'] = [col(Hs), col(Le)]; ef = np.where(Hs + Le > 50, np.clip(Le / np.maximum(Hs + Le, 50), 0, 1.2), np.nan); sets['evaporative fraction x sun'] = [col((np.nan_to_num(ef, nan=.6) - .6) * sun)]
SMg, SMi, SMe = series('ncep_gfs013', 'soil_moisture_0_to_10cm'), series('dwd_icon', 'soil_moisture_0_to_1cm'), series('ecmwf_ifs025', 'soil_moisture_0_to_7cm'); c = lambda a: a - np.nanmean(a[:, :24 * 366], 1, keepdims=True); sets['soil moisture x sun'] = [col(c(a) * sun) for a in (SMg, SMi, SMe)]
T85 = [series('ecmwf_ifs025', 'temperature_850hPa') - Te, series('dwd_icon', 'temperature_850hPa') - series('dwd_icon', 'temperature_2m')]; sets['T850 - T2, night and day'] = [col(a * w) for a in T85 for w in (night, ~night)]
sets['light physical columns (8)'] = [col(a) for a in np.moveaxis(history.light(Z, P, O[..., 2].astype(np.float64), lat, lon, elev, 24), -1, 0)]; sets['own 59 inputs again (global)'] = [z[..., k] for k in range(59)]
cell = (np.floor((lat + 90) / 8).astype(int) * 100 + np.floor((lon + 180) / 8).astype(int)); cell[(lat < -22) & (lat > -24.5) & (lon > -48) & (lon < -42)] = 1; u, inv = np.unique(cell, return_inverse=True); F = [(np.flatnonzero(inv % 6 != k), np.flatnonzero(inv % 6 == k)) for k in range(6)]; print(f'{len(u)} separate areas', {k: f'missing {100 * np.isnan(np.stack(v)).mean():.0f} %' for k, v in sets.items() if np.isnan(np.stack(v)).any()}, flush=True)
def shuffled(cols):
    """placebo: whole days exchanged inside station and calendar month"""
    s = np.stack([a.reshape(n, -1) for a in cols], -1); s = A.permuta_dias(s, 1); return [s[..., k].reshape(n, ND, 24) for k in range(s.shape[-1])]
run = lambda name, v, **k: C.say(name, C.addon(v, r, sd, M, F, cell, kappa=.1, **k))
for k, v in sets.items(): run(k, v, station=len(v) < 30)
new = [a for k in ('T2 - Tskin, both', 'GFS sensible and latent heat', 'evaporative fraction x sun', 'soil moisture x sun', 'T850 - T2, night and day') for a in sets[k]]; run(f'all model surface fields ({len(new)})', new); run('  placebo of the same', shuffled(new)); run('  placebo T2 - Tskin, both', shuffled(sets['T2 - Tskin, both']))
np.savez(f'{C.HERE}/points37.npz', r=r, sd=sd, M=M, xg=col(xg), xe=col(xe)); print(f'total {time.time() - t0:.0f}s, processor {time.process_time():.0f}s')

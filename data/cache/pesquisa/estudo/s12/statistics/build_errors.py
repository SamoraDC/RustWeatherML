"""Aligns every saved pool forecast on one grid and stores the error (observation - forecast, C) of each arm. Also station facts: network, position, region, hour phase, whole-degree reporting, history length.
Checks that the tables, the saved Y arrays and the raw observations agree."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import numpy as np

os.makedirs(C.CACHE, exist_ok=True)
S8, S11 = C.path('s8'), C.path('s11')
z = np.load(f'{S8}/p_temp_base_s1.npz')
Yf, Mf, U, cel, eyf = z['Y'], z['M'], z['U'], z['cel'], float(z['ey'])
r = np.load(f'{S8}/p_cru_temp_base_s1.npz')
Yc, Mc, Uc, eyc = r['Y'], r['M'], r['U'], float(r['ey'])
assert (U == Uc).all()
print('stations', len(U), 'cells', len(np.unique(cel)), 'ey', eyf, eyc, 'rows filter', Mf.sum(), 'raw', Mc.sum(), 'both', (Mf & Mc).sum())

# ---- station facts
J = json.load(open(f'{C.DATA}/explora_pool/pool.json'))
net = np.array(J['rede'])[U]
lat, lon, elev = (np.array(J[k], float)[U] for k in ('lat', 'lon', 'elev'))
print('networks', dict(zip(*np.unique(net, return_counts=True))))

# ---- hour phase of each station from the table (rows are 3-hourly with a station-specific offset)
d = f'{C.DATA}/linhas_pool/explora_pool_temp_p3/'
s, h, y, an = (np.load(d + k + '.npy') for k in ('s', 'h', 'y', 'an'))
pos = np.full(s.max() + 1, -1)
pos[U] = np.arange(len(U))
i = pos[s]
phase = np.zeros(len(U), int)
phase[i] = h % 3
assert (phase[i] == h % 3).all()
nd = h.max() // 24 + 1
print('days in the table', nd, 'first hour', h.min(), 'last hour', h.max())
full = np.zeros((len(U), nd, 8), bool)
full[i, h // 24, (h % 24) // 3] = True
obs = np.full((len(U), nd, 8), np.nan, np.float32)
obs[i, h // 24, (h % 24) // 3] = y + an
Yt = np.full((len(U), nd, 8), np.nan, np.float32)
Yt[i, h // 24, (h % 24) // 3] = y
assert (full[:, C.DAY2:] == Mf).all()
print('max |table y - saved Y|', np.nanmax(np.abs(np.where(Mf, Yt[:, C.DAY2:] - Yf, 0))))

# ---- compare with the raw observations
raw = np.load(f'{C.DATA}/explora_pool/obs.npy', mmap_mode='r')
hh = (np.arange(nd)[None, :, None] * 24 + np.arange(8)[None, None] * 3 + phase[:, None, None])
Oraw = np.stack([np.asarray(raw[U[j], :, 0])[hh[j].reshape(-1)].reshape(nd, 8) for j in range(len(U))])
dif = np.where(full, obs - Oraw, 0)
print('max |table obs - raw obs|', np.nanmax(np.abs(dif)), 'raw finite but not in the table (day>=14)', int((np.isfinite(Oraw) & ~full)[:, 14:].sum()))

# ---- whole-degree reporting, measured on the raw hourly series
frac = np.zeros(len(U))
tenth = np.zeros(len(U))
for j, u in enumerate(U):
    o = np.asarray(raw[u, :, 0])
    o = o[np.isfinite(o)]
    frac[j] = np.mean(np.abs(o - np.round(o)) < 0.02)
    tenth[j] = np.mean(np.abs(o * 10 - np.round(o * 10)) < 0.02)
print('share of whole-degree values by station, quantiles', np.quantile(frac, [0, .05, .25, .5, .75, .95, 1]).round(3))
for n in np.unique(net):
    print(n, 'stations', (net == n).sum(), 'whole-degree share quantiles', np.quantile(frac[net == n], [0, .1, .25, .5, .75, .9, 1]).round(2))

# ---- arms
def put(name, e):
    np.save(os.path.join(C.CACHE, name + '.npy'), e.astype(np.float32))

put('filter', np.where(Mf, Yf, np.nan))
for k in (1, 2, 3):
    p = np.load(f'{S8}/p_temp_base_s{k}.npz')
    assert np.array_equal(p['M'], Mf) and np.array_equal(p['Y'], Yf)
    put(f'ma_s{k}', np.where(Mf, Yf - p['P'][..., 0] * eyf, np.nan))
    np.save(f'{C.CACHE}/sd_ma_s{k}.npy', (p['P'][..., 1] * eyf).astype(np.float32))
    put(f'treel1_s{k}', np.where(Mf, Yf - np.load(f'{S8}/arvl1_temp_s{k}.npy'), np.nan))
    put(f'treel2_s{k}', np.where(Mf, Yf - np.load(f'{S8}/arv_temp_s{k}.npy'), np.nan))
for name, f in (('ma_long_s1', 'p_temp_longo_s1'), ('nomem_s1', 'p_temp_sem_aprendiz_s1')):
    p = np.load(f'{S8}/{f}.npz')
    put(name, np.where(Mf, Yf - p['P'][..., 0] * eyf, np.nan))
    np.save(f'{C.CACHE}/sd_{name}.npy', (p['P'][..., 1] * eyf).astype(np.float32))
for f in ('duas', 'grande', 'linear', 'meia'):
    p = np.load(f'{S8}/abl_temp_{f}_s1.npz')
    for k in p.files:
        put('abl_' + k, np.where(Mf, Yf - p[k][..., 0] * eyf, np.nan))
        np.save(f'{C.CACHE}/sd_abl_{k}.npy', (p[k][..., 1] * eyf).astype(np.float32))
for f in ('sum', 'rates', 'mae', 'phys'):
    p = np.load(f'{S11}/pool_temp_{f}_s1.npz')
    put('new_' + f, np.where(Mf, Yf - p['P'][..., 0] * float(p['ey']), np.nan))
    np.save(f'{C.CACHE}/sd_new_{f}.npy', (p['P'][..., 1] * float(p['ey'])).astype(np.float32))
put('rawmean', np.where(Mc, Yc, np.nan))
for name, f in (('raw_s1', 'p_cru_temp_base_s1'), ('raw_long_s1', 'p_cru_temp_longo_s1')):
    p = np.load(f'{S8}/{f}.npz')
    assert np.array_equal(p['M'], Mc)
    put(name, np.where(Mc, Yc - p['P'][..., 0] * eyc, np.nan))
    np.save(f'{C.CACHE}/sd_{name}.npy', (p['P'][..., 1] * eyc).astype(np.float32))

# ---- region label from coordinates
def region(la, lo, n):
    if n == 'inmet' or (-34 < la < 6 and -74 < lo < -34 and False):
        return 'Brazil'
    if lo < -30 and la >= 13: return 'North America'
    if lo < -30: return 'Latin America'
    if la >= 35 and lo < 60: return 'Europe'
    if la < 35 and -30 <= lo < 60: return 'Africa+Middle East'
    if la >= 0 or lo < 95: return 'Asia'
    return 'Oceania'

reg = np.array([region(a, b, n) for a, b, n in zip(lat, lon, net)])
print('regions', dict(zip(*np.unique(reg, return_counts=True))))
hist = np.cumsum(full.any(2), 1)  # days with at least one valid observation up to and including day D
rows_y1 = full[:, :C.DAY2].sum((1, 2))
np.savez(f'{C.CACHE}/meta.npz', U=U, cell=cel, net=net, lat=lat, lon=lon, elev=elev, phase=phase, region=reg, whole=frac, tenth=tenth, days_before=hist[:, C.DAY2 - 2], rows_y1=rows_y1, ok=Mf & Mc, okf=Mf, okr=Mc, obs=obs[:, C.DAY2:], hist=hist.astype(np.int16), names=np.array(J['nomes'])[U])
print('valid days in the memory on the first day of year 2, quantiles', np.quantile(hist[:, C.DAY2 - 2], [0, .01, .05, .1, .25, .5, 1]))
for f in sorted(os.listdir(C.CACHE)):
    if f.startswith(('sd_', 'meta')) or not f.endswith('.npy'): continue
    e = np.load(f'{C.CACHE}/{f}')
    print(f"{f[:-4]:14} finite {np.isfinite(e).sum():8d} missing where a row exists {int((Mf & Mc & ~np.isfinite(e)).sum()):6d} MAE {np.nanmean(np.abs(e)):.4f} RMSE {np.sqrt(np.nanmean(e ** 2)):.4f} bias {np.nanmean(e):+.4f}")

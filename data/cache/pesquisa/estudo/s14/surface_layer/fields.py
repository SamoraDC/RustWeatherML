"""Hourly fields of the pool, year 1 only (hours before 2025-02-01), as [station, hour]."""
import os, sys, warnings; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, numpy as np, physics as F
warnings.simplefilter('ignore'); N1 = C.N1


def load(U, need=('T', 'S', 'N', 'P', 'u', 'v', 'RH'), where='explora_pool'):
    g = lambda k, *q: np.asarray(np.load(f'{C.R}/{where}/{k}.npy', mmap_mode='r')[:, :N1][U][(slice(None), slice(None), *q)], np.float32); J = C.Q.info(where); lat, lon, elev = (np.asarray(J[k], float)[U] for k in ('lat', 'lon', 'elev')); d = dict(lat=lat, lon=lon, elev=elev)
    mean = lambda x: np.nanmean(x, -1).astype(np.float32)
    if 'T' in need: d['Tm'] = g('Z_T'); d['T'] = mean(d['Tm'])
    if 'S' in need: d['S'] = np.nan_to_num(g('Z_SR', 0)); d['se'] = F.sun(N1, lat, lon).astype(np.float32)
    if 'N' in need: d['N'] = np.clip(np.nan_to_num(mean(np.clip(g('Z_C', [1, 2]), 0, 100)), nan=50.) / 100, 0, 1)
    if 'P' in need: d['P'] = np.nan_to_num(mean(np.clip(g('Z_P', slice(0, 6)), 0, 60)))
    if 'u' in need: d['u'], d['v'] = g('Z_U', 2), g('Z_V', 2); d['W'] = np.hypot(d['u'], d['v'])
    if 'RH' in need: d['RHm'] = np.clip(g('Z_RH', slice(0, 6)), 1, 100)
    if 'obs' in need: d['obs'] = g('obs')
    return d

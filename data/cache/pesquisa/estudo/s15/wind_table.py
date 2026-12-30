"""Inputs of the symmetry-based wind model for the pool (0-6 h forecasts), on exactly the rows of the scalar tables explora_pool_{u,v}_p3. Writes s15/wind_pool.npz.

A southern station is first seen in the mirror of the equator (v -> -v). Every vector enters as its two components along and across the mean forecast wind; everything else is a scalar. No compass direction, no place.
Issue rule: forecasts of the same lead at the target hour or earlier, observations at least 24 h old.
"""
import json, os, sys, time, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, '..')]
import arnes as A, agn, motor as M, motor2 as M2, numpy as np, vento as W
warnings.simplefilter('ignore')


def inputs(Z, O, lat, lon, L):
    """Z, O from motor2.camada or motor2.cidades. Returns X[station, hour, k], names, n (direction of the mean forecast, complex), y (error over scale in the frame of the flow, complex), mean forecast (complex, mirrored), scale"""
    flip = np.where(np.asarray(lat) < 0, -1., 1.)[:, None]; V = Z['U'] + 1j * flip[..., None] * Z['V']; S = np.abs(V); V = np.where(np.isfinite(S), V, np.nan); mean = np.nanmean(V.real, -1) + 1j * np.nanmean(V.imag, -1); speed = np.nanmean(S, -1); scale = .7 + .2 * np.nan_to_num(speed)
    a = np.abs(mean); n = np.where(a > 1e-3, mean / np.maximum(a, 1e-3), 1.); n = np.where(np.isfinite(n), n, 1.); ou, ov = W.uv(O[..., 2], O[..., 3]); calm = O[..., 2] == 0; obs = np.where(calm, 0., ou) + 1j * flip * np.where(calm, 0., ov); e = (obs - mean) / scale; N, T = a.shape; F, names = [], []
    def add(name, x): F.append(np.broadcast_to(np.asarray(x, np.float32), (N, T))); names.append(name)
    def vec(name, z): q = z * np.conj(n); add(name + '_along', q.real); add(name + '_across', q.imag)
    each = lambda x, hl: [np.stack(q) for q in zip(*[agn.memoria(x[i], L, hl)[::2] for i in range(N)])]
    add('speed', np.log1p(a)); add('speed_scaled', a / scale); add('coherence', a / np.maximum(speed, .1)); add('gust', (Z['G'][..., 2] - speed) / scale); dev = (V - mean[..., None]) / scale[..., None]
    for q in range(7): vec('d_' + A.M7[q], dev[..., q])
    r = dev * np.conj(n)[..., None]; add('std_along', np.nanstd(r.real, -1)); add('std_across', np.nanstd(r.imag, -1)); add('speed_range', (np.nanmax(S, -1) - np.nanmin(S, -1)) / scale)
    lagc = lambda k: A.atras(mean.real, k) + 1j * A.atras(mean.imag, k); vec('change_3h', (mean - lagc(3)) / scale); vec('change_24h', (mean - lagc(24)) / scale)
    usual = A.media_nan([A.atras(mean.real, 24 * j) for j in range(1, 15)], 3) + 1j * A.media_nan([A.atras(mean.imag, 24 * j) for j in range(1, 15)], 3); vec('anomaly', (mean - usual) / scale)
    for hl in (3., 12., 40.):
        (hu, au), (hv, av) = each(e.real, hl), each(e.imag, hl); vec(f'mem_h{hl:.0f}', hu + 1j * hv); vec(f'mem_all{hl:.0f}', au + 1j * av)
    add('err_size', each(np.abs(e), 20.)[0]); vec('err_day', A.media_nan([A.atras(e.real, L + j) for j in range(24)], 8) + 1j * A.media_nan([A.atras(e.imag, L + j) for j in range(24)], 8))
    so, se = A.sol(T, lat, lon); w = 2 * np.pi
    for k, x in (('hour_sin', np.sin(so * w / 24)), ('hour_cos', np.cos(so * w / 24)), ('hour_sin2', np.sin(so * w / 12)), ('hour_cos2', np.cos(so * w / 12)), ('season_sin', np.sin(se * w)), ('season_cos', np.cos(se * w)), ('solar_hour', so)): add(k, x)
    t = np.nanmean(Z['T'], -1); P = dict(gap=Z['T'][..., 2] - M.orvalho(Z['T'][..., 2], Z['RH'][..., 2]), cloud=Z['C'], rad=Z['SR'], pres=Z['PR'][..., 2]); add('temp', t); add('dt24', t - A.atras(t, 24))
    for k, x in P.items(): add(k, x); add('dev_' + k, x - A.media_nan([A.atras(x, 24 * j) for j in range(1, 15)], 3))
    add('dp24', P['pres'] - A.atras(P['pres'], 24)); add('dp3', P['pres'] - A.atras(P['pres'], 3)); add('rad_6h', A.media_nan([A.atras(P['rad'], j) for j in range(6)])); add('cape', Z['CAPE']); add('gfs_cloud', Z['CG'])
    return np.stack(F, -1), names, n.astype(np.complex64), (e * np.conj(n)).astype(np.complex64), mean.astype(np.complex64), scale.astype(np.float32)


if __name__ == '__main__':
    t0 = time.time(); J = json.load(open(f'{A.R}/explora_pool/pool.json')); lat, lon = np.array(J['lat'], float), np.array(J['lon'], float); d = f'{A.R}/linhas_pool/explora_pool_u_p3/'; s, h = np.load(d + 's.npy'), np.load(d + 'h.npy'); U = np.unique(s); D = int(h.max()) // 24 + 1; at = np.full(U.max() + 1, -1); at[U] = np.arange(len(U)); out = {}
    order = np.argsort(s, kind='stable'); start = np.searchsorted(s[order], np.arange(U.max() + 2))
    for ix in np.array_split(U, 24):
        Z, O = M2.camada('explora_pool', ix); X, names, n, y, mean, scale = inputs(Z, O, lat[ix], lon[ix], 24)
        if not out: out = {k: np.zeros((len(U), D, 8, *q), t) for k, q, t in (('X', (X.shape[-1],), np.float32), ('n', (), np.complex64), ('y', (), np.complex64), ('mean', (), np.complex64), ('scale', (), np.float32), ('M', (), bool))}
        for j, q in enumerate(ix): g = h[order[start[q]:start[q + 1]]]; g = g[np.isfinite(y[j, g])]; c = (at[q], g // 24, g % 24 // 3); out['M'][c] = True; [out[k].__setitem__(c, v[j, g]) for k, v in (('X', X), ('n', n), ('y', y), ('mean', mean), ('scale', scale))]
    np.savez(f'{HERE}/wind_pool.npz', U=U, names=np.array(names), south=lat[U] < 0, **out); m = out['M']; x = out['X'][m][::50]; print(f"{len(U)} stations, {m.sum()} of {len(s)} rows, {len(names)} inputs, {time.time() - t0:.0f}s"); print('missing %', {k: round(100 * float(np.isnan(x[:, i]).mean()), 1) for i, k in enumerate(names) if np.isnan(x[:, i]).mean() > .01})

"""Check 1. Wind as a vector in the frame of the flow: what the two separate networks for u and v (year 1, held-out regions, 1 seed) still leave.
(a) size and sign of the turning of the observed wind against the mean of the models, by hemisphere, day and night
(b) share of the hourly wind error that is gone after one hour (turbulence sampling, rounding): no forecast can remove it
(c) leftover of the networks explained by: one shared vector memory (turn, scale, channelling), finer wind sectors, the other component of the members,
    forecast hours before and after, gradients of forecast pressure and temperature between neighbouring points. Score: length of the error vector.
usage: c1_wind_vector.py [stations for a dry run]"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
few = int(sys.argv[1]) if len(sys.argv) > 1 else 0
J, lat, lon, elev, cell, fold = geography(); sg = np.where(lat < 0, -1., 1.)[:, None]; net = np.asarray(J['rede']); f = lambda k: np.asarray(np.load(f'{A.R}/explora_pool/{k}.npy', mmap_mode='r')[:, :N1])
U_, V_ = f('Z_U')[..., :6], f('Z_V')[..., :6]; W = (np.nanmean(U_, -1) + 1j * sg * np.nanmean(V_, -1)).astype(np.complex64); o = f('obs'); ws, wd = o[..., 2], np.radians(o[..., 3]); O = np.where(ws == 0, 0, -ws * np.sin(wd) - 1j * sg * ws * np.cos(wd)).astype(np.complex64); dead = np.nanmean(np.where(np.isfinite(ws), ws == 0, np.nan), 1) > .5
solar = (np.arange(N1)[None] % 24 + lon[:, None] / 15) % 24; day = (solar >= 8) & (solar < 17); night = (solar >= 20) | (solar < 5); use = np.asarray(J['usa']) & ~dead; say('fields read; usable stations with a live anemometer', use.sum())
# (a) turning
k = (ws >= 2) & (abs(W) >= 2) & np.isfinite(O); D = np.where(k, O * W.conj() / np.maximum(abs(O) * abs(W), 1e-6), 0); print('turning of the observed wind against the models, degrees, positive = to the left in the north, to the right in the south (towards low pressure)')
for hn, hm in (('north', lat >= 0), ('south', lat < 0)):
    for tn, tm in (('day', day), ('night', night)):
        n = (k & tm).sum(1); q = use & hm & (n > 100); a = np.degrees(np.angle((D * tm)[q].sum(1))); C = np.unique(cell[q]); mc = np.array([a[cell[q] == c].mean() for c in C]); scale = np.array([np.abs(O[i][k[i] & tm[i]]).mean() / np.abs(W[i][k[i] & tm[i]]).mean() for i in np.flatnonzero(q)]); far = int((abs(a) > 30).sum()); print(f'  {hn:5} {tn:5} {q.sum():3d} stations ({far} turned by more than 30, vane or valley): mean {mc.mean():+.1f} +- {mc.std(ddof=1) / np.sqrt(len(mc)):.1f} (cells), median {np.median(a):+.1f}, spread between stations {a.std():.1f}; observed/forecast speed {np.median(scale):.2f}')
# (b) part of the error without memory
gone = {}
e = (O - W) / (.7 + .2 * abs(W)); m14 = np.nanmean(np.stack([shift(e, -24 * j) for j in range(1, 15)]), 0) if not few else 0; e = np.where(np.isfinite(e) & use[:, None], e - m14, np.nan)
for nn, q in (('automatic stations', use & (net == 'inmet')), ('airports', use & (net != 'inmet'))):
    c = {j: float(np.nanmean((e[q][:, j:] * e[q][:, :N1 - j].conj()).real)) for j in (0, 1, 2, 3, 6, 24)}; rho = c[2] / c[1]; c0 = c[1] / rho; print(f'  {nn}: variance {c[0]:.3f}, covariance after 1, 2, 3, 6, 24 h: {[round(c[j] / c[0], 2) for j in (1, 2, 3, 6, 24)]}; part gone within the hour {100 * (1 - c0 / c[0]):.0f} % (from lags 1-2)'); gone[nn] = c[0] - c0
del e, m14, D; say('descriptive part done')
# leftover of the two networks
a, b = leftover('u', few), leftover('v', few); assert (a['U'] == b['U']).all() and (a['H'] == b['H']).all(); U, H, E = a['U'], a['H'], a['esc']; M = a['M'] & b['M']; s_ = sg[U][:, :, None].astype(np.float32); r = np.concatenate([a['r'], b['r'] * s_], 2); sd = np.concatenate([a['sd'], b['sd']], 2); M2 = np.concatenate([M, M], 2); r[~M2] = 0; keep = ~dead[U]
np.savez(f'{HERE}/leftover_uv{"_dry" if few else ""}.npz', r=r, sd=sd, M=M, H=H, esc=E, U=U); say('networks run; mean length of the leftover vector (scaled units)', round(float(np.hypot(r[:, 28:, :8], r[:, 28:, 8:])[M[:, 28:]].mean()), 4), 'u', round(float(np.abs(r[:, 28:, :8])[M[:, 28:]].mean()), 4), 'v', round(float(np.abs(r[:, 28:, 8:])[M[:, 28:]].mean()), 4))
for nn, q in (('automatic stations', keep & (net[U] == 'inmet')), ('airports', keep & (net[U] != 'inmet'))): x = r[q][:, 28:]; mm = M[q][:, 28:]; v2 = float((x[:, :, :8]**2 + x[:, :, 8:]**2)[mm].mean()); print(f'  {nn}: leftover variance of the networks {v2:.3f}; part gone within the hour {gone[nn]:.3f} = {100 * gone[nn] / v2:.0f} %')
g = lambda x: at(x, U, H); Vb = g(W); mod = np.maximum(abs(Vb), .1); so = g(np.broadcast_to(solar, W.shape)); c1, s1 = np.cos(so * np.pi / 12), np.sin(so * np.pi / 12); nt = g(night).astype(np.float32); su = sg[U][:, :, None]
P_ = np.nanmean(f('Z_PR')[..., :6], -1); T_ = np.nanmean(f('Z_T')[..., :6], -1) + .0065 * elev[:, None]; G, ok = planes(lat, lon); gp, gt = gradient(P_, G), gradient(T_, G); gp[~ok], gt[~ok] = 0, 0; say('stations with a gradient', ok[U].sum(), 'median |grad p| hPa/100 km', round(float(np.median(abs(gp[ok]))), 2), '|grad T| C/100 km', round(float(np.median(abs(gt[ok]))), 2))
mem = [np.nan_to_num(g(U_[..., j] + 1j * sg * V_[..., j]).astype(np.complex64) - Vb) for j in range(6)]; rad = np.maximum(np.sin((so - 6) * np.pi / 12), 0)
near = np.exp(-(Q.km(lat[:, None], lon[:, None], lat[None], lon[None]) / 200.)**2) * (Q.km(lat[:, None], lon[:, None], lat[None], lon[None]) < 400); np.fill_diagonal(near, 0); near = (near / np.maximum(near.sum(1, keepdims=True), 1e-9)).astype(np.float32); same = (sg.astype(np.float32) * sg.T.astype(np.float32)); W0 = np.nan_to_num(W); Wn = near @ W0.real + 1j * ((near * same) @ W0.imag); dn = Wn - W0; dn[near.sum(1) < .5] = 0
GR = {
 'turning, mirrored frame': [('r', 1j * Vb), ('r', 1j * Vb * nt)],
 'turning, frame not mirrored': [('r', 1j * Vb * su), ('r', 1j * Vb * nt * su)],
 'shared memory: turn+scale+channel': [('c', Vb), ('c', Vb * c1), ('c', Vb * s1), ('c', Vb.conj()), ('c', Vb.conj() * c1), ('c', Vb.conj() * s1)],
 'finer sectors': [('c', mod + 0j), ('c', Vb**2 / mod), ('c', Vb.conj()**2 / mod), ('c', Vb**3 / mod**2)],
 'members, across (new)': [('r', 1j * x) for x in mem],
 'forecast 1 and 3 h before': [('r', g(shift(W, -1)) - Vb), ('r', g(shift(W, -3)) - Vb)], 'forecast 1 and 3 h after': [('r', g(shift(W, 1)) - Vb), ('r', g(shift(W, 3)) - Vb)]}
GG = {'pressure gradient + 3 h change': [('c', 10 * g(gp)), ('c', 10 * g(gp).conj()), ('c', 10 * g(gp - shift(gp, -3)))], 'the same, 10 days earlier': [('c', 10 * g(shift(gp, -240))), ('c', 10 * g(shift(gp, -240)).conj()), ('c', 10 * g(shift(gp - shift(gp, -3), -240)))],
 'temperature gradient, x sun': [('c', g(gt)), ('c', g(gt).conj()), ('c', g(gt) * rad)], 'mean forecast of the neighbours': [('r', g(dn)), ('r', 1j * g(dn))]}
cl = cell[U]; fo = fold[U]; safe = (H % 6) <= 2; run = lambda n, c, k: line(n, addon(rows(c, E), r, sd, M2, fo, cl, True, k))
for n, c in GR.items(): run(n, c, keep)
kg = keep & ok[U]; print('only stations with a gradient:', kg.sum())
for n, c in GG.items(): run(n, c, kg)
print('only rows where the later hours belong to the same model run (no newer information):')
for n in ('forecast 1 and 3 h before', 'forecast 1 and 3 h after'): run(n, GR[n], safe & keep[:, None, None])
say('end')

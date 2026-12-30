"""Check 2. What could surface-layer and energy-balance columns still take out of the error left by the network with the nine plain history columns?
Year 1, regions never seen. Formulas and constants were written before any number was read. Every set is printed, good or bad."""
import json, os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import common as C, fields, numpy as np, agn, numba as nb
from scipy.signal import fftconvolve, lfilter
t0 = time.time(); r, sd, M, e, H, U, F, cell = C.leftovers('plain'); D = fields.load(U, ('T', 'S', 'N', 'P', 'u', 'RH', 'obs')); ix = np.arange(len(U)); A = C.A; at = lambda x: C.at(x, ix, H); n = len(U); hours = C.N1; print(f'data {time.time() - t0:.0f}s', flush=True)
T, S, N, P, W, O = (D[k] for k in ('T', 'S', 'N', 'P', 'W', 'obs')); night = (D['se'] < 0).astype(np.float32); T = np.where(np.isfinite(T), T, np.nanmean(T, 1, keepdims=True)); RH = np.nan_to_num(np.nanmean(D['RHm'], -1), nan=70.); q = np.log(RH / 100) + 17.625 * T / (243.04 + T); Td = 243.04 * q / (17.625 - q)
K = T + 273.15; vap = 6.112 * np.exp(17.625 * Td / (243.04 + Td)); Rnl = 5.67e-8 * K**4 * (1 - N) * (1 - 1.24 * (vap / K)**(1 / 7))  # W/m2
ema = lambda x, tau: lfilter([1 - np.exp(-1 / tau)], [1, -np.exp(-1 / tau)], x, axis=1).astype(np.float32); total = lambda x, tau: lfilter([1.], [1, -np.exp(-1 / tau)], x, axis=1).astype(np.float32); late = lambda x, k: np.concatenate([np.zeros_like(x[:, :k]), x[:, :-k]], 1)
j = np.arange(240); kern = (2 / np.sqrt(np.pi) * (np.sqrt(j + 1) - np.sqrt(j)))[None]; half = lambda x: fftconvolve(x, kern, axes=1)[:, :hours].astype(np.float32)  # half-order integral, unit of x times sqrt(hour)
diff = lambda x: np.diff(x, axis=1, prepend=x[:, :1]); mean24 = lambda x: lfilter(np.ones(24) / 24, [1.], x, axis=1).astype(np.float32); sets = {}
# 1 heat that the ground takes up, from the forecast's own temperature history: G = thermal inertia x half-order derivative of T [K/sqrt(h)]
g_all, g_slow = half(diff(T)), half(diff(mean24(T))); sets['ground flux (half derivative)'] = [at(g_all - g_slow), at(g_slow)]
# 2 half-order integral of the net radiation of the last ten days [W/m2 sqrt(h)]
net = .8 * S - Rnl; net = net - ema(net, 240.); hi = half(net); sets['half integral of radiation'] = [at(hi * night), at(hi * (1 - night))]
# 3 square-root law of night cooling (Brunt): mean loss since sunset x sqrt(hours since sunset)
@nb.njit(cache=True)
def since(x, on):
    a = np.zeros_like(x)
    for s in range(x.shape[0]):
        c = 0.; k = 0
        for t in range(x.shape[1]):
            if on[s, t] > 0: c += x[s, t]; k += 1; a[s, t] = c / np.sqrt(k)
            else: c = 0.; k = 0
    return a
sets['square-root night cooling'] = [at(since(Rnl.astype(np.float32), night))]
# 4 soil wetness from forecast rain (5 days, 10 mm) x sun and x night loss;  5 the same from observed minus forecast rain known a day before
wetness = lambda a: 1 - np.exp(-a / 10); Af = total(P, 120.); wf = wetness(Af); sun, loss = S / 800, night * Rnl / 60; sets['soil wetness, forecast rain'] = [at(wf * sun), at(wf * loss)]
Po = O[..., 8]; gauge = np.isfinite(Po[:, 672:]).mean(1) > .5; Po = np.where(np.isfinite(Po), np.clip(Po, 0, 60), P).astype(np.float32); Ao = total(Po, 120.); dw = lambda L: late(wetness(Ao * np.exp(-L / 120)) - wetness(Af * np.exp(-L / 120)), L)
sets['rain surprise'] = [at(dw(24) * sun), at(dw(24) * loss), at(dw(24))]
# 6 the station's own dew-point error, known a day before, same hour, half-life 3 and 12 days; 7 the same for wind speed
em = O[..., 1] - Td; ew = O[..., 2] - W; memory = lambda x, L, h: np.stack([agn.memoria(x[i], L, h)[0] for i in range(n)]); md = {(L, h): memory(em, L, h) for L, h in ((24, 3.), (24, 12.), (72, 3.), (72, 12.))}; mw = {h: memory(ew, 24, h) for h in (3., 12.)}
sets['dew-point error memory'] = [at(md[24, 3.]), at(md[24, 12.])]; sets['  x sun, x night loss'] = [at(md[24, 3.] * sun), at(md[24, 3.] * loss), at(md[24, 12.] * sun), at(md[24, 12.] * loss)]; sets['  known 72 h before'] = [at(md[72, 3.]), at(md[72, 12.])]; sets['wind error memory'] = [at(mw[3.]), at(mw[12.]), at(mw[12.] * night)]
# 8 dew floor: latent heat slows the cooling once the air reaches its corrected dew point
gap = np.clip(T - (Td + md[24, 12.]), 0, 20); sets['corrected dew-point gap'] = [at(night * np.exp(-gap / 3)), at(night * gap / 10)]
# 9 wet skin after rain: 1 mm store emptied by the sun (0.8 S / latent heat), wet share = (store)^(2/3)
@nb.njit(cache=True)
def store(p, s):
    a = np.zeros_like(p)
    for i in range(p.shape[0]):
        c = 0.
        for t in range(p.shape[1]): c = min(1., max(0., c + p[i, t] - .8 * s[i, t] * 3600 / 2.45e6)); a[i, t] = c
    return a
ws = store(P, S)**(2 / 3); sets['wet skin after rain'] = [at(ws * sun), at(ws * night)]
# 10 heat still missing in the night inversion (MJ/m2): grows with the night loss, erased by 0.3 x absorbed sun
@nb.njit(cache=True)
def deficit(up, down):
    a = np.zeros_like(up)
    for i in range(up.shape[0]):
        c = 0.
        for t in range(up.shape[1]): c = max(0., c + (up[i, t] - down[i, t]) * .0036); a[i, t] = c
    return a
Qd = deficit((Rnl * night).astype(np.float32), (.3 * .8 * S).astype(np.float32)); sets['inversion heat deficit'] = [at(Qd * night), at(Qd * (1 - night))]
# 11 fast memory of the raw error behind a weather gate (5 days), and the same erased by rain (10 mm)
def gated(g, reset=False):
    x = np.where(np.isfinite(O[..., 0] - T), O[..., 0] - T, 0); ok = np.isfinite(O[..., 0]); day = lambda y: y[:, :C.ND * 24].reshape(n, C.ND, 24).sum(2); a, b = day(g * x * ok), day(g * g * ok); keep = np.exp(-np.log(2) / 5 - (day(P) / 10 if reset else 0)) * np.ones((n, C.ND)); num, den, out = np.zeros(n), np.zeros(n), np.zeros((n, C.ND), np.float32)
    for d in range(2, C.ND): num = num * keep[:, d - 2] + a[:, d - 2]; den = den * keep[:, d - 2] + b[:, d - 2]; out[:, d] = num / (den + 1.)
    return g * np.repeat(out, 24, 1)
gs, gn = S / 600, night * (1 - N); sets['gated fast memory'] = [at(gated(gs)), at(gated(gn))]; sets['  erased by rain'] = [at(gated(gs, True)), at(gated(gn, True))]
# references: the eight physical columns already tested; a bank of plain memories (3, 9, 27, 81 h) of six fields; the network's own inputs fitted again
def rows(name, a, b): d = f'{C.R}/linhas_pool/{name}/'; h, s = np.load(d + 'h.npy'), np.load(d + 's.npy'); i = np.flatnonzero(h < hours); X = np.asarray(np.load(d + 'X.npy', mmap_mode='r')[i][:, a:b]); m = np.full(int(U.max()) + 1, -1); m[U] = ix; o = np.full((n, C.ND, 8, b - a), np.nan, np.float32); o[m[s[i]], h[i] // 24, (h[i] % 24) // 3] = X; return [o[..., k] for k in range(b - a)]
sets['light physical columns (8)'] = rows('cru_temp_light_p3', 50, 58); sets['memory bank (24)'] = [at(ema(x, tau)) for x in (S, (Rnl * night).astype(np.float32), T, W, P, RH) for tau in (3., 9., 27., 81.)]
print(f'columns ready {time.time() - t0:.0f}s, processor {time.process_time():.0f}s; {len(sets)} sets; gauge at {gauge.sum()} stations', flush=True); np.savez(f'{C.HERE}/columns2.npz', **{k.strip().replace(' ', '_').replace('/', '_'): np.stack(v, -1) for k, v in sets.items() if len(v) <= 4})
for k, v in sets.items(): C.say(k, C.addon(v, r, sd, M, F, cell))
C.say('  rain surprise, gauges only', C.addon(sets['rain surprise'], r, sd, M, F, cell, keep=gauge[:, None, None])); C.say("own 59 inputs again (global)", C.addon(rows('cru_temp_plain_p3', 0, 59), r, sd, M, F, cell, station=False))
allnew = [c for k in ('ground flux (half derivative)', 'rain surprise', 'dew-point error memory', 'wind error memory', 'wet skin after rain', 'inversion heat deficit', 'soil wetness, forecast rain') for c in sets[k]]; C.say(f'seven new sets together ({len(allnew)})', C.addon(allnew, r, sd, M, F, cell)); print(f'total {time.time() - t0:.0f}s, processor {time.process_time():.0f}s')

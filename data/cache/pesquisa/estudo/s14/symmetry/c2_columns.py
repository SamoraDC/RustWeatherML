"""Check 2. What the leftover error of the saved temperature network (check 1, year 1, held-out regions) still owes to columns the network does not see.
Two parts per group of columns, both honest in space (fitted on the other regions):
  world    one weighted linear law, columns x diurnal cycle (5 terms)
  station  the same closed-form memory as the network, on columns x (1, cos, sin), last known day = two days back, prior scale chosen on the other regions
Groups
  dewmem   the station's own past errors of humidity (observed minus ICON) on the energy scale of temperature, 2.49 K per g/kg      dewraw  the same in plain dew point
  windmem  the same for ln(observed/forecast wind)      presmem  day-to-day part of the pressure error      floor  dew point corrected by its own past above the forecast temperature
  solar    clearness index, clear-sky sun, equation of time x temperature rate      mirror  wind towards the pole, its deviation, turning of the wind with the sign of the hemisphere
  shift    centred time derivative of the model curve (same 6 h block)      dimless  free convection and radiative cooling over wind, gust factor
Controls: known (columns the network already has), shuffled (dewmem with the days mixed inside 30-day blocks)."""
import time; t0 = time.time()
from base14 import *
import agn, datetime as dt
sys.path.insert(0, f'{STUDY}/s11'); import physics as PH
small = len(sys.argv) > 1; F = np.load(f'{HERE}/resid_y1.npz'); J = Q.info(); pick = np.arange(len(F['U']))[::40] if small else np.arange(len(F['U'])); U, H, M, cell, fold, r, sd, p0 = (F[k][pick] for k in ('U', 'H', 'M', 'cell', 'fold', 'r', 'sd', 'p')); lat, lon, elev = (np.asarray(J[k], float)[U] for k in ('lat', 'lon', 'elev')); net = np.asarray(J['rede'])[U]; n = A0; nd = n // 24
es = lambda t: 6.112 * np.exp(17.625 * t / (243.04 + t)); hour = np.arange(n); doy = np.array([(dt.date(2024, 2, 1) + dt.timedelta(days=int(k))).timetuple().tm_yday for k in hour // 24]); b_ = 2 * np.pi * (doy - 81) / 364; eot = (9.87 * np.sin(2 * b_) - 7.53 * np.cos(b_) - 1.5 * np.sin(b_)) / 60  # hours
g = lambda k, ix: np.asarray(np.load(f'{A.R}/explora_pool/{k}.npy', mmap_mode='r')[ix, :n]); C = []; rng = np.random.default_rng(1); perm = np.concatenate([a + rng.permutation(min(30, nd - a)) for a in range(0, nd, 30)])
def mem(e, key):
    """five numbers per hour from past errors, known 24 h back: same hour and all hours, 3 and 40 days, and the last day"""
    a = [agn.memoria(x, 24, 3.) for x in e]; b = [agn.memoria(x, 24, 40.) for x in e]; L = [np.stack([i[0] for i in a]), np.stack([i[2] for i in a]), np.stack([i[0] for i in b]), np.stack([i[2] for i in b]), A.media_nan([A.atras(e, 24 + j) for j in range(24)], 8)]; return {f'{key}{i}': x for i, x in enumerate(L)}
for q in np.array_split(np.arange(len(U)), 1 if small else 9):
    ix = U[q]; O = g('obs', ix); T7 = g('Z_T', ix); T = np.nanmean(T7, -1); Ti = T7[..., 2]; RH = np.clip(g('Z_RH', ix)[..., 2], 1, 100); lg = np.log(RH / 100) + 17.625 * Ti / (243.04 + Ti); Td = 243.04 * lg / (17.625 - lg); u, v, G, P, cl, sun = (g(k, ix)[..., j] for k, j in (('Z_U', 2), ('Z_V', 2), ('Z_G', 2), ('Z_PR', 2), ('Z_C', 2), ('Z_SR', 0)))
    ws = np.hypot(u, v); ps = 1013.25 * np.exp(-elev[q] / 8400)[:, None]; s = np.where(lat[q] < 0, -1., 1.)[:, None]; ed = O[..., 1] - Td
    D = mem((2.49 * 622 * (es(O[..., 1]) - es(Td)) / ps).astype(np.float32), 'dq'); D |= mem(ed, 'dd'); D |= mem(np.log((O[..., 2] + .5) / (ws + .5)), 'dw'); m = mem(O[..., 5] - P, 'x'); D |= dict(dp0=m['x1'] - m['x3'], dp1=m['x4'] - m['x3'])
    md = np.stack([agn.memoria(x, 24, 12.)[0] for x in ed]); fc = np.full_like(T, np.nan); a, b, c = np.nonzero(M[q]); fc[a, H[q][a, b, c]] = p0[q][a, b, c]; gap = T + fc - (Td + md); D |= dict(fl0=np.clip(-gap, 0, 5), fl1=np.clip(2 - gap, 0, 5))
    se = PH.sun(n, lat[q], lon[q]); clear = (.75 + 2e-5 * elev[q][:, None]) * 1361 * np.clip(se, 0, None); D |= dict(so0=np.where(se > .1, np.clip(sun / np.maximum(clear, 50), 0, 1.3), np.nan), so1=clear / 1000, so2=eot[None] * (T - A.atras(T, 1)))
    u6, v6, w6 = A.atras(u, 6), A.atras(v, 6), A.atras(ws, 6); turn = s * (u6 * v - v6 * u) / np.maximum(w6 * ws, 1); vs = v * s; D |= dict(mi0=vs, mi1=vs - A.media_nan([A.atras(vs, 24 * j) for j in range(1, 15)], 3), mi2=turn, mi3=turn * np.clip(T - A.atras(T, 6), -8, 8), mi4=vs * np.clip(T - A.atras(T, 24), -8, 8))
    nxt = np.full_like(T, np.nan); nxt[:, :-1] = T[:, 1:]; same = (hour % 6 <= 4)[None]; D |= dict(sh0=np.where(same, (nxt - A.atras(T, 1)) / 2, T - A.atras(T, 1)), sh1=np.where(same, nxt - 2 * T + A.atras(T, 1), 0))
    loss = 5.67e-8 * (T + 273.15)**4 * (1 - np.clip(cl, 0, 100) / 100) * (1 - 1.24 * (es(Td) / (T + 273.15))**(1 / 7)); D |= dict(di0=np.cbrt(np.nan_to_num(sun)) / (ws + 1), di1=(se < 0) * np.cbrt(np.clip(loss, 0, None)) / (ws + 1), di2=np.clip(G / (ws + 1), 0, 6))
    D |= dict(kn0=ws, kn1=cl, kn2=sun, kn3=Ti - Td, kn4=T - A.atras(T, 24), kn5=T - A.atras(T, 3)); hh = H[q].reshape(len(q), -1); x = np.stack([np.take_along_axis(np.broadcast_to(y, T.shape), hh, 1).reshape(H[q].shape) for y in D.values()], -1).astype(np.float32); C.append(np.concatenate([x, x[:, perm][..., :5]], -1)); names = [*D, *(f'zz{i}' for i in range(5))]; print(f'{q[-1] + 1} stations {time.time() - t0:.0f}s', flush=True)
C = np.concatenate(C); ok = M & np.isfinite(r) & (sd > 0); C[~ok] = np.nan; mu, si = np.nanmean(C, (0, 1, 2)), np.nanstd(C, (0, 1, 2)) + 1e-9; miss = np.isnan(C[ok]).mean(0); C = np.nan_to_num(np.clip((C - mu) / si, -5, 5), copy=False).astype(np.float32); K = len(names)
print('missing share', {k: round(float(x), 2) for k, x in zip(names, miss) if x > .05}); w = 2 * np.pi * ((H % 24 + lon[:, None, None] / 15) % 24) / 24; B5 = np.stack([np.ones_like(w), np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)], -1).astype(np.float32); W = np.where(ok, 1 / np.maximum(sd, .1)**2, 0.).astype(np.float32); gm = .5**(1 / 160.); base = np.abs(r); full = lambda a: (C[a][..., None] * B5[a][..., None, :]).reshape(-1, K * 5)
GG, cc = np.zeros((5, K * 5, K * 5)), np.zeros((5, K * 5))
for k in range(5): a = fold == k; x = full(a); y = W[a].reshape(-1, 1) * x; GG[k] = y.T @ x; cc[k] = y.T @ r[a].reshape(-1)
print(f'equations {time.time() - t0:.0f}s', flush=True)
def world(cols):
    j = np.concatenate([np.arange(5) + 5 * c for c in cols]); out = np.zeros_like(r)
    for k in range(5):
        g_, c_ = GG.sum(0) - GG[k], cc.sum(0) - cc[k]; g_ = g_[np.ix_(j, j)]; g_[np.diag_indices(len(j))] += 1e-3 * np.trace(g_) / len(j); a = fold == k; out[a] = ((C[a][..., cols][..., None] * B5[a][..., None, :]).reshape(a.sum(), nd, 8, len(j)) @ np.linalg.solve(g_, c_[j]).astype(np.float32))
    return out
def station(cols, res):
    X = (C[..., cols][..., None] * B5[..., None, :3]).reshape(*r.shape, -1); T_ = torch.from_numpy; best = {tau: apprentice(torch.zeros(r.shape), T_(X * np.float32(tau)), T_(.3 * W), T_(res), T_(ok.astype(np.float32)), gm).numpy() for tau in (.05, .15)}; out = np.zeros_like(r)
    for k in range(5): tr = fold != k; q = min(best, key=lambda t: np.abs((res - best[t])[tr][ok[tr]]).mean()); out[fold == k] = best[q][fold == k]
    return out
groups = dict(known='kn', dewmem='dq', dewraw='dd', windmem='dw', presmem='dp', floor='fl', solar='so', mirror='mi', shift='sh', dimless='di', shuffled='zz')
for name, key in groups.items():
    cols = [i for i, k in enumerate(names) if k.startswith(key)]; a = world(cols); b = station(cols, (r - a).astype(np.float32)); la, lb = np.abs(r - a), np.abs(r - a - b); print(line(name + ': world law', score(base, la, ok, cell, 60))); print(line(name + ': world + station', score(base, lb, ok, cell, 60)), f'{time.time() - t0:.0f}s', flush=True)
    if name in ('dewmem', 'windmem', 'mirror', 'solar'): [print('     ' + line(f'{name} at {z}', score(base[y], lb[y], ok[y], cell[y], 60))) for z, y in (('inmet', net == 'inmet'), ('airports', net != 'inmet'), ('north', lat >= 0))]
cols = [i for i, k in enumerate(names) if k[:2] in ('dq', 'dw', 'dp', 'so', 'mi', 'sh', 'di', 'fl')]; a = world(cols); print(line('all new columns together: world law', score(base, np.abs(r - a), ok, cell, 60)), f'total {time.time() - t0:.0f}s')

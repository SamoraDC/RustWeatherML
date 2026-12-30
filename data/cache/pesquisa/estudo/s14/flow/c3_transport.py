"""Check 3. Temperature. Do errors travel with the wind? Do gradients between forecast points, the wind across them (advection) or the later hours of the forecast say something the raw network missed? Do they tell where the error is larger?
Part A  pool, 0-6 h forecasts, held-out regions, year 1.     Part B  71 pool stations with archived forecasts of days 1 and 2 (15 Aug 2024 to 31 Jan 2025), same networks with the true delay.
Error in transit: the air at the station now was at -k U tau a time tau ago (U = 10 m wind of the forecast averaged over tau, turned 25 degrees clockwise in the north as the wind aloft; k = 1, 2, 4 because the steering wind is stronger).
up = mean error of the stations around that point (Gaussian of 120 km, shrunk to zero where no station is near); down = the same on the opposite side: the placebo."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
few = int(sys.argv[1]) if len(sys.argv) > 1 else 0
J, lat, lon, elev, cell, fold = geography(); sg = np.where(lat < 0, -1., 1.)[:, None]; f = lambda k: np.asarray(np.load(f'{A.R}/explora_pool/{k}.npy', mmap_mode='r')[:, :N1]); T = np.nanmean(f('Z_T'), -1); W = (np.nanmean(f('Z_U')[..., :6], -1) + 1j * sg * np.nanmean(f('Z_V')[..., :6], -1)).astype(np.complex64); obs = np.asarray(np.load(f'{A.R}/explora_pool/obs.npy', mmap_mode='r')[:, :N1, 0]); e = obs - T; ok_ = np.asarray(J['usa'])
usual = lambda x: np.nanmean(np.stack([shift(x, -24 * j) for j in range(1, 15)]), 0); ed = np.where(ok_[:, None], e - usual(e), np.nan).astype(np.float32); G, ok = planes(lat, lon); gt = gradient(T + .0065 * elev[:, None], G); gt[~ok] = 0; adv = -.036 * (W.conj() * gt).real; hour = lambda x: x - usual(x); say('fields read; median |grad T| C/100 km', round(float(np.median(abs(gt[ok]))), 2), 'advection C/h, percentiles 5 50 95', np.percentile(adv[ok], [5, 50, 95]).round(2))
D = Q.km(lat[:, None], lon[:, None], lat[None], lon[None]); dx = (((lon[None] - lon[:, None] + 180) % 360 - 180) * np.cos(np.radians(lat))[:, None] * 111.19).astype(np.float32); dy = ((lat[None] - lat[:, None]) * sg * 111.19).astype(np.float32); near = [np.flatnonzero((D[i] < 900) & (D[i] > 1) & ok_)[np.argsort(D[i][(D[i] < 900) & (D[i] > 1) & ok_])[:45]] for i in range(len(lat))]; many = np.array([(D[i][n] < 500).sum() >= 5 for i, n in enumerate(near)])
cw = np.nancumsum(np.concatenate([np.zeros((len(lat), 1), np.complex64), np.nan_to_num(W)], 1), 1)


def transit(U, H, tau, ks=(1, 2, 4), L=120., w0=.3):
    """[station, day, 8, 2 + 2 len(ks)]: own error tau h ago, error around, upwind for every k, downwind for every k"""
    out = np.zeros((*H.shape, 2 + 2 * len(ks)), np.float32); n = len(ks)
    for a, i in enumerate(U):
        h = np.minimum(H[a].ravel(), N1 - 1); p = np.maximum(h - tau, 0); out[a, ..., 0] = np.nan_to_num(ed[i, p]).reshape(H[a].shape); j = near[i]
        if not len(j): continue
        x = ed[j][:, p]; g = np.isfinite(x); x = np.where(g, x, 0); U_ = (cw[i, h + 1] - cw[i, p]) / np.maximum(h + 1 - p, 1) * np.exp(-1j * np.radians(25)); S = 3.6 * tau * U_
        for c, k in enumerate((0, *ks, *[-q for q in ks])): w = np.exp(-((dx[i, j][:, None] + k * S.real[None])**2 + (dy[i, j][:, None] + k * S.imag[None])**2) / (2 * L * L)) * g; out[a, ..., 1 + c] = ((w * x).sum(0) / (w.sum(0) + w0)).reshape(H[a].shape)
    out[H < tau + 360] = 0; return out


a = leftover('temp', few); U, H, r, sd, M = (a[k] for k in ('U', 'H', 'r', 'sd', 'M')); cl, fo, my = cell[U], fold[U], many[U]; g = lambda x: at(x, U, H); target = np.nan_to_num(g(ed)); T_ok = M & np.isfinite(g(ed)) & my[:, None, None]; T_ok[:, :28] = False; say('A: networks run', len(U), 'stations,', my.sum(), 'with five neighbours in 500 km; MAE of the leftover', round(float(np.abs(r[:, 28:][M[:, 28:]]).mean()), 4))
print('error of today (own two-week habit removed) explained by errors tau hours ago, % of variance'); store = {}
for tau in (3, 6, 12, 24):
    F = transit(U, H, tau); store[tau] = F if tau == 24 else None; y = target[T_ok]; X = F[T_ok].astype(np.float64); r2 = lambda c: 100 * (1 - ((y - X[:, c] @ np.linalg.lstsq(X[:, c], y, rcond=None)[0])**2).sum() / (y**2).sum()); b = r2([0, 1]); print(f'  {tau:2d} h: own {r2([0]):.2f}, own + around {b:.2f}, and upwind k=1,2,4 {[round(r2([0, 1, c]) - b, 2) for c in (2, 3, 4)]}, and downwind {[round(r2([0, 1, c]) - b, 2) for c in (5, 6, 7)]}', flush=True)
say('transit done'); z = lambda x: np.nan_to_num((x - np.nanmean(x)) / np.nanstd(x)).astype(np.float32); st = lambda *c: np.stack([z(g(x)) for x in c], -1); F = store[24]; kg = ok[U]; night = ((np.arange(N1)[None] % 24 + lon[:, None] / 15) % 24 - 12)**2 > 36
print('A: extra columns on the leftover of the raw network'); R = lambda n, c, k, rr=r, ss=sd, mm=M, f_=fo, c_=cl: line(n, addon(c, rr, ss, mm, f_, c_, False, k)); nz = lambda x: x / x[T_ok].std(0)
R('own + around, 24 h before', nz(F[..., :2]), my); R('own + around + upwind', nz(F[..., :5]), my); R('own + around + downwind', nz(F[..., [0, 1, 5, 6, 7]]), my); adv_ = hour(adv); R('advection, and at night', st(adv_, adv_ * night), kg); R('the same, 10 days earlier', st(shift(adv_, -240), shift(adv_ * night, -240)), kg); R('gradient of T, 2 components', st(hour(gt.real), hour(gt.imag)), kg)
d = {k: hour(shift(T, k) - T) for k in (-6, -3, 3)}; safe = H % 6 <= 2; R('T 3 and 6 h before', st(d[-3], d[-6]), safe); R('T 3 h after (same run)', st(d[3]), safe); R('second difference, 3 h', st(d[3] + d[-3]), safe)
say_spread('|grad T|, |advection|', spread(st(np.abs(gt), np.abs(adv)), r, sd, M & kg[:, None, None], fo, cl)); say_spread('the same, 10 days earlier', spread(st(shift(np.abs(gt), -240), shift(np.abs(adv), -240)), r, sd, M & kg[:, None, None], fo, cl)); say_spread('|T change 3 h before|', spread(st(np.abs(d[-3])), r, sd, M & safe, fo, cl)); say_spread('|T change 3 h after|, |2nd difference|', spread(st(np.abs(d[3]), np.abs(d[3] + d[-3])), r, sd, M & safe, fo, cl)); say('A done')
C = np.load(f'{EST}/s5/extra_cru_temp.npz'); names, ix, me, dp, ey = scaling('temp'); assert list(C['nomes']) == names; S = C['station']; sel = np.arange(len(S))[::6] if few else np.arange(len(S)); S = S[sel]; an = C['an'][sel][:, :N1]; y = C['y'][sel][:, :N1]; HB = np.arange(ND)[None, :, None] * 24 + np.arange(8)[None, None] * 3 + (np.arange(len(S)) % 3)[:, None, None]; I = np.arange(len(S))[:, None, None]; X = C['X'][sel][:, :N1]; first = A.hora(2024, 8, 15) // 24; H2 = HB[:, first:]; clB, foB = cell[S], fold[S]; say('B:', len(S), 'stations')
for l in (0, 1):
    Z = np.nan_to_num(np.clip((X[I, H2, l][..., ix] - me) / dp, -5, 5)).astype(np.float32); yy = (y - an[:, :, l])[I, H2]; m = np.isfinite(yy); Y = np.nan_to_num(yy / ey).astype(np.float32); mu, ss = np.zeros_like(Y), np.ones_like(Y)
    for k in np.unique(foB): j = foB == k; mu[j], ss[j] = network('temp', k, Z[j], Y[j], m[j].astype(np.float32), l + 2)
    rr, ss = np.where(m, (Y - mu) * ey, 0).astype(np.float32), (ss * ey).astype(np.float32); say(f'day {l + 1}: mean of models {np.abs(yy[:, 28:][m[:, 28:]]).mean():.3f} network {np.abs(rr[:, 28:][m[:, 28:]]).mean():.3f} C'); F = transit(S, H2, 24 * (l + 1)); F = F / (F[m].std(0) + 1e-9); my = many[S]
    q = lambda n, c, k: R(n, c, k, rr, ss, m, foB, clB); q('own + around, last known', F[..., :2], my); q('own + around + upwind', F[..., :5], my); q('own + around + downwind', F[..., [0, 1, 5, 6, 7]], my)
    fw = {k: hour(shift(an[:, :, l + 1], k) - an[:, :, l + 1]) for k in (3, 6)}; bw = {k: hour(shift(an[:, :, l], -k) - an[:, :, l]) for k in (3, 6)}; col = lambda *c: np.stack([z(x[I, H2]) for x in c], -1); al = np.ones(len(S), bool); q('T 3 and 6 h before', col(bw[3], bw[6]), al); q('T 3 and 6 h after (run one day older)', col(fw[3], fw[6]), al); q('second difference, 3 and 6 h', col(fw[3] + bw[3], fw[6] + bw[6]), al)
    say_spread('|T change 3, 6 h before|', spread(col(np.abs(bw[3]), np.abs(bw[6])), rr, ss, m, foB, clB)); say_spread('|T change 3, 6 h after|, |2nd diff.|', spread(col(np.abs(fw[3]), np.abs(fw[6]), np.abs(fw[3] + bw[3])), rr, ss, m, foB, clB))
say('end')

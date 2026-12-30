"""Check 4. Is the zero of check 2 a real zero, and does the gain of check 1 survive on top of three seeds? Year 1, held-out regions, saved networks.
1 positive control: the columns already known to improve the retrained network (light +0.30 %, plain sums +0.41 % in year 2) go through the same leftover test
2 trees (absolute loss) on the leftover of one held-out region: inputs of the network alone, plus the 27 columns of check 2, plus the nine plain sums
3 the physical link itself: correlation of the temperature leftover with the humidity and wind errors of the same hour (not usable), 3 h and 24 h before (usable);
  then hours 3 and 6 after the last reading: own last errors alone against own last errors plus the station's other instruments, and plus a timing error (slope of the
  last 12 hourly errors on the rate of change of the forecast, times the rate at the target hour)
4 four compass frames averaged on top of the mean of three seeds (version on the filter, every second station): what symmetry adds to an ordinary ensemble
(the leftover test for gust with the memory of wind-speed errors ran on all stations in the trial run, c4_small.log)"""
import time; src = open(f'{HERE_}/c2_columns.py').read().split("C = np.concatenate(C); ok")[0]; exec(src.split('"""', 2)[2])  # columns of check 2: C (list), names, U, H, M, r, sd, fold, cell
import lightgbm as lgb
say = lambda *a: print(*a, f'| {time.time() - t0:.0f}s', flush=True); C = np.concatenate(C); ok = M & np.isfinite(r) & (sd > 0); gm = .5**(1 / 160.)
def basis(H, lon): w = 2 * np.pi * ((H % 24 + lon[:, None, None] / 15) % 24) / 24; return np.stack([np.ones_like(w), np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)], -1).astype(np.float32)
def clean(X, ok): X = np.where(ok[..., None], X, np.nan); m, s = np.nanmean(X, (0, 1, 2)), np.nanstd(X, (0, 1, 2)) + 1e-9; return np.nan_to_num(np.clip((X - m) / s, -5, 5)).astype(np.float32)
def test(name, X, r, sd, ok, B5, cell, fold, parts=()):
    """world law and station memory on the columns X [station, day, slot, column]; same rules as check 2"""
    X = clean(X, ok); W = np.where(ok, 1 / np.maximum(sd, .1)**2, 0.).astype(np.float32); n = X.shape[-1]; x5 = lambda a: (X[a][..., None] * B5[a][..., None, :]).reshape(a.sum(), *X.shape[1:3], n * 5); G, c = np.zeros((5, n * 5, n * 5)), np.zeros((5, n * 5)); a_ = np.zeros_like(r)
    for k in range(5): x = x5(fold == k).reshape(-1, n * 5); y = W[fold == k].reshape(-1, 1) * x; G[k] = y.T @ x; c[k] = y.T @ r[fold == k].reshape(-1)
    for k in range(5): g_ = G.sum(0) - G[k]; g_[np.diag_indices(n * 5)] += 1e-3 * np.trace(g_) / (n * 5); a_[fold == k] = x5(fold == k) @ np.linalg.solve(g_, c.sum(0) - c[k]).astype(np.float32)
    res = (r - a_).astype(np.float32); T_ = torch.from_numpy; X3 = (X[..., None] * B5[..., None, :3]).reshape(*r.shape, -1); best = {t: apprentice(torch.zeros(r.shape), T_(X3 * np.float32(t)), T_(.3 * W), T_(res), T_(ok.astype(np.float32)), gm).numpy() for t in (.05, .15)}; b_ = np.zeros_like(r)
    for k in range(5): tr = fold != k; q = min(best, key=lambda t: np.abs((res - best[t])[tr][ok[tr]]).mean()); b_[fold == k] = best[q][fold == k]
    base, la, lb = np.abs(r), np.abs(r - a_), np.abs(r - a_ - b_); print(line(name + ': world law', score(base, la, ok, cell, 60))); print(line(name + ': world + station', score(base, lb, ok, cell, 60)), f'| {time.time() - t0:.0f}s', flush=True)
    for z, y in parts:
        if (ok[y].sum((1, 2)) > 0).sum() > 9: print('    ' + line(f'{name}, {z}', score(base[y], lb[y], ok[y], cell[y], 60)))
B5 = basis(H, lon); pos = np.full(int(U.max()) + 1, -1); pos[U] = np.arange(len(U)); s, h = (np.load(f'{A.R}/linhas_pool/cru_temp_p3/{k}.npy') for k in ('s', 'h')); k_ = (h < A0) & (s <= U.max()); k_ &= pos[np.minimum(s, U.max())] >= 0; at = (pos[s[k_]], h[k_] // 24, (h[k_] % 24) // 3)
def extra(kind): x = np.load(f'{A.R}/linhas_pool/cru_temp_{kind}_p3/X.npy', mmap_mode='r'); y = np.full((*M.shape, x.shape[1] - 50), np.nan, np.float32); y[at] = np.asarray(x[k_])[:, 50:]; return y
light, plain = extra('light'), extra('plain'); say('columns ready', C.shape)
test('control, light physical columns', light, r, sd, ok, B5, cell, fold); test('control, plain sums', plain, r, sd, ok, B5, cell, fold)
# 3 the physical link
err = {k: np.full((len(U), n), np.nan, np.float32) for k in ('humidity', 'wind', 'pressure')}
for q in np.array_split(np.arange(len(U)), 6):
    O = g('obs', U[q]); T7 = g('Z_T', U[q])[..., 2]; R_ = np.clip(g('Z_RH', U[q])[..., 2], 1, 100); l_ = np.log(R_ / 100) + 17.625 * T7 / (243.04 + T7); d_ = 243.04 * l_ / (17.625 - l_)
    e = dict(humidity=2.49 * 622 * (es(O[..., 1]) - es(d_)) / (1013.25 * np.exp(-elev[q] / 8400)[:, None]), wind=np.log((O[..., 2] + .5) / (np.hypot(g('Z_U', U[q])[..., 2], g('Z_V', U[q])[..., 2]) + .5)), pressure=O[..., 5] - g('Z_PR', U[q])[..., 2])
    for k, x in e.items(): x = np.asarray(x, np.float32); err[k][q] = x - A.media_nan([A.atras(x, 24 * j) for j in range(1, 15)], 3)  # today against the last 14 days at the same hour
hh = H.reshape(len(U), -1); lagged = lambda k, L: np.take_along_axis(A.atras(err[k], L), hh, 1).reshape(H.shape); solar_ = (H % 24 + lon[:, None, None] / 15) % 24; z = r / np.maximum(sd, .1)
for nm, y in (('day 10-16 h', (solar_ >= 10) & (solar_ < 16)), ('night 0-6 h', solar_ < 6)):
    f = lambda a: (lambda k: round(float(np.corrcoef(z[k], np.clip(a[k], -15, 15))[0, 1]), 3))(ok & y & np.isfinite(a)); print(f'  {nm}: correlation of the temperature leftover with the station\'s other errors at the same hour, 3 h, 24 h before:', {k: [f(lagged(k, L)) for L in (0, 3, 24)] for k in err})
raw_ = np.full((len(U), n), np.nan, np.float32); rate_ = np.full((len(U), n), np.nan, np.float32)
for q in np.array_split(np.arange(len(U)), 6): f_ = np.nanmean(g('Z_T', U[q]), -1).astype(np.float32); x = g('obs', U[q])[..., 0] - f_; raw_[q] = x - A.media_nan([A.atras(x, 24 * j) for j in range(1, 15)], 3); rate_[q] = f_ - A.atras(f_, 1)
both = np.isfinite(raw_) & np.isfinite(rate_); run = lambda x: (lambda c: c - A.atras(c, 12))(np.cumsum(np.where(both, x, 0), 1)); lagT = run(raw_ * rate_) / (run(rate_**2) + 2.); timing = lambda L: np.take_along_axis(A.atras(lagT.astype(np.float32), L) * rate_, hh, 1).reshape(H.shape)
def law(X):  # world law only, returns the forecast of the leftover at regions not used in the fit
    X = clean(X, ok); m = X.shape[-1]; W = np.where(ok, 1 / np.maximum(sd, .1)**2, 0.).astype(np.float32); G, c, X5, out = [], [], [], np.zeros_like(r)
    for k in range(5): x = (X[fold == k][..., None] * B5[fold == k][..., None, :]).reshape(-1, m * 5); y = W[fold == k].reshape(-1, 1) * x; G.append(y.T @ x); c.append(y.T @ r[fold == k].reshape(-1)); X5.append(x)
    for k in range(5): g_ = (sum(G) - G[k]).astype(np.float64); g_[np.diag_indices(m * 5)] += 1e-3 * np.trace(g_) / (m * 5); out[fold == k] = (X5[k] @ np.linalg.solve(g_, sum(c) - c[k]).astype(np.float32)).reshape(out[fold == k].shape)
    return out
rn = np.where(ok, r, np.nan).reshape(len(U), -1); back = lambda k: A.atras(rn, k).reshape(r.shape)
for L, own in ((3, [back(1), back(2)]), (6, [back(2), back(3)])):
    a_ = law(np.stack(own, -1)); b_ = law(np.stack(own + [lagged(k, L) for k in err], -1)); c_ = law(np.stack(own + [lagged('humidity', L)], -1)); d_ = law(np.stack(own + [lagged('wind', L)], -1)); t_ = law(np.stack(own + [timing(L)], -1)); say(line(f'{L} h after the reading: own last errors', score(np.abs(r), np.abs(r - a_), ok, cell, 60)))
    for nm, p_ in (('humidity', c_), ('wind', d_), ('humidity, wind, pressure', b_), ('timing error', t_)): print(line(f'{L} h: own errors -> + {nm}', score(np.abs(r - a_), np.abs(r - p_), ok, cell, 60)), flush=True)
# 2 trees on the leftover
Z = np.zeros((*M.shape, 50), np.float32); Z[at] = np.asarray(np.load(f'{A.R}/linhas_pool/cru_temp_p3/X.npy', mmap_mode='r')[k_]); mine = [i for i, n_ in enumerate(names) if n_[:2] in ('dq', 'dw', 'dp', 'fl', 'so', 'mi', 'sh', 'di')]; te = fold == 0; days = np.arange(M.shape[1]); tr = ok & ~te[:, None, None] & (days >= 45)[None, :, None] & (days % 4 == 0)[None, :, None]; ts = ok & te[:, None, None] & (days >= 60)[None, :, None]; P = dict(objective='regression_l1', learning_rate=.06, num_leaves=31, min_data_in_leaf=1000, lambda_l2=10., feature_fraction=.6, num_threads=2, verbosity=-1, seed=7)
for nm, X in () if small else (('inputs of the network', Z), ('+ columns of check 2', np.concatenate([Z, C[..., mine]], -1)), ('+ plain sums', np.concatenate([Z, plain], -1))):
    m_ = lgb.train(P, lgb.Dataset(X[tr], r[tr], free_raw_data=True), 60); p_ = np.zeros_like(r); p_[ts] = m_.predict(X[ts], num_threads=2); print(line('trees on the leftover, ' + nm, score(np.abs(r[te]), np.abs(r - p_)[te], ts[te], cell[te], 60)), f'| {tr.sum()} rows {time.time() - t0:.0f}s', flush=True); del X
del Z, C, light, plain
# 4 frames on top of seeds
Zv, Yv, Mv, Hv, Uv, ey, N, me, dp = table('explora_pool_temp_p3'); fv, cv, _ = folds(Uv); pick = np.arange(0, len(Uv), 40 if small else 2); Zv, Yv, Mv, fv, cv = Zv[pick], Yv[pick], Mv[pick], fv[pick], cv[pick]; wind = [N.index(k) for k in ('u', 'v', 'dev_u', 'dev_v')]; m_, d_ = me[wind], dp[wind]
def frame(z, c, s_): z = z.copy(); x = z[..., wind] * d_ + m_; y = np.stack([c * x[..., 0] - s_ * x[..., 1], s_ * x[..., 0] + c * x[..., 1], c * x[..., 2] - s_ * x[..., 3], s_ * x[..., 2] + c * x[..., 3]], -1); z[..., wind] = np.clip((y - m_) / d_, -5, 5); return z
P4 = np.zeros((3, 4, *Yv.shape), np.float32)
for k in range(5):
    i = np.flatnonzero(fv == k)
    if len(i):
        for j, (c, s_) in enumerate(((1, 0), (0, 1), (-1, 0), (0, -1))):
            zz = torch.from_numpy(frame(Zv[i], c, s_).astype(np.float32))
            for e in range(3): P4[e, j][i] = Net(f'{STUDY}/s8/m_temp_base_s{e + 1}_k{k}.pt')(zz, torch.from_numpy(Yv[i]), torch.from_numpy(Mv[i])).numpy()
la = lambda p: np.abs(Yv - p) * ey; one, turn1, three, all_ = P4[0, 0], P4[0].mean(0), P4[:, 0].mean(0), P4.mean((0, 1)); say('frames and seeds done')
for nm, a_, b_ in (('1 seed -> 1 seed x 4 frames', one, turn1), ('1 seed -> 3 seeds', one, three), ('3 seeds -> 3 seeds x 4 frames', three, all_), ('1 seed x 4 frames -> 3 seeds', turn1, three)): print(line(nm, score(la(a_), la(b_), Mv, cv, 45)))
far = np.abs(np.asarray(J['lat'], float)[Uv[pick]]) > 23.5; print(line('3 seeds -> x 4 frames, beyond 23.5 degrees', score(la(three)[far], la(all_)[far], Mv[far], cv[far], 45)), f'total {time.time() - t0:.0f}s')

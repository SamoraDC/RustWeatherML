"""H-D1: daily maximum and minimum at the 14 cities with the daily trees of the current system, fed with the hourly v3 forecast or with its average with the new model.
usage: daily_extremes.py label seeds          columns ported one by one from src/features/daily.rs; local calendar days with daylight saving time"""
import datetime as dt, os, sys, warnings; from zoneinfo import ZoneInfo
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); import arnes as A, lightgbm as lgb, numpy as np
warnings.simplefilter('ignore'); label, seeds = sys.argv[1], sys.argv[2].split(','); threads = int(os.environ.get('FIOS', 2))
ZONES = ['America/Sao_Paulo'] * 4 + ['America/New_York', 'America/Los_Angeles', 'Europe/London', 'Europe/Berlin', 'Europe/Oslo', 'Asia/Tokyo'] + ['Asia/Shanghai'] * 3 + ['Asia/Dubai']
D = A.carrega('explora_ms', chaves=['T', 'obs', 'I_dew', 'I_cloud', 'I_ws', 'I_wd', 'I_gust', 'I_pres', 'I_rad']); T, y = D['T'], D['obs'][..., 0]; n = T.shape[1]; v3 = np.load('base/v3_visto.npy'); new = np.mean([np.load(f's8/cid_{label}_s{s}.npz')['m'] for s in seeds], 0); blend = np.where(np.isfinite(new), (v3 + new) / 2, v3); plain = np.nanmean(T, -1); season = A.sol(n, A.LAT, A.LON)[1]
utc = [dt.datetime(2024, 2, 1, tzinfo=dt.timezone.utc) + dt.timedelta(hours=i) for i in range(n)]; first = dt.date(2024, 1, 31); days = n // 24 + 2; slot = np.full((14, days, 25), -1); clock = np.zeros((14, n), int)
for c, z in enumerate(ZONES):
    zone = ZoneInfo(z); used = np.zeros(days, int)
    for i, t in enumerate(utc): q = t.astimezone(zone); d = (q.date() - first).days; slot[c, d, used[d]] = i; used[d] += 1; clock[c, i] = q.hour
have = slot >= 0; at = np.maximum(slot, 0); light = np.take_along_axis(clock, at.reshape(14, -1), 1).reshape(at.shape); light = have & (light >= 9) & (light <= 17); dark = have & ~light
def day(x): return np.where(have, np.take_along_axis(x, at.reshape(14, -1), 1).reshape(at.shape), np.nan)          # [city, hour] -> [city, day, 25]
def mean(x, where=None, least=1): ok = np.isfinite(x) & (True if where is None else where); k = ok.sum(-1); return np.where(k >= least, np.where(ok, x, 0).sum(-1) / np.maximum(k, 1), np.nan)
def edge(x, side, least): k = np.isfinite(x).sum(-1); return np.where(k >= least, side * np.nanmax(side * np.where(np.isfinite(x), x, -side * 1e9), -1), np.nan)
def shift(x, k): z = np.full_like(x, np.nan); z[:, k:] = x[:, :-k]; return z
reports = np.isfinite(day(y)).sum(-1); truth = {s: edge(day(y), s, 17) for s in (1, -1)}; wind = lambda l: (D['I_ws'][:, :, l, 0], np.radians(D['I_wd'][:, :, l, 0]))
def table(hourly, side):
    """x [city, day, lead, 35] and base [city, day, lead]"""
    X, B = [], []; first_guess = edge(day(hourly[:, :, 0]), side, 20); miss = truth[side] - first_guess
    for l in range(3):
        g = lambda k: D[k][:, :, l, 0]; H = day(hourly[:, :, l]); base, top, bottom = edge(H, side, 20), edge(H, 1, 20), edge(H, -1, 20); spread = day(np.nanstd(T[:, :, l], -1, ddof=1)); ws, wd = wind(l); gap = T[:, :, l, 2] - g('I_dew'); rad, cloud, W, G = day(g('I_rad')), day(g('I_cloud')), day(ws), day(gap)
        past = lambda x, k: np.stack([shift(x, l + 1 + j) for j in range(k)], -1); s = day(season)[..., 0]
        own = [np.full(base.shape, l + 1.), np.broadcast_to(np.arange(14.)[:, None], base.shape), base, top - bottom, mean(spread, light), mean(spread, dark), mean(cloud, light), mean(cloud, dark), mean(rad) * have.sum(-1), edge(rad, 1, 1), mean(W, light), mean(W, dark), mean(day(-ws * np.sin(wd)), light), mean(day(-ws * np.cos(wd)), light), mean(G, light), mean(G, dark), mean(day(g('I_pres') - shift(g('I_pres'), 24))), edge(day(g('I_gust')), 1, 1), np.sin(2 * np.pi * s), np.cos(2 * np.pi * s), np.broadcast_to(A.LAT[:, None], base.shape), np.broadcast_to(A.ELEV[:, None], base.shape), mean(past(miss, 3), least=2), mean(past(miss, 7), least=2), mean(past(miss, 28), least=7), past(truth[side], 1)[..., 0] - base, mean(past(truth[side], 28), least=7) - base, mean(H) - base]
        X.append(np.stack(own + [edge(day(T[:, :, l, m]), side, 20) - base for m in range(7)], -1)); B.append(base)
    return np.stack(X, 2).astype(np.float32), np.stack(B, 2)
par = dict(objective='l2', learning_rate=.03, num_leaves=15, min_data_in_leaf=80, lambda_l2=20., bagging_fraction=.7, bagging_freq=1, feature_fraction=.6, num_threads=threads, verbose=-1, seed=1); index = np.broadcast_to(np.arange(days)[None, :, None], (14, days, 3)); date = lambda *d: (dt.date(*d) - first).days; edges = [date(2025, 6, 1), date(2025, 8, 1), date(2025, 10, 1), date(2025, 12, 1), date(2026, 2, 1)]; loss = {}
for side, name in ((1, 'maximum'), (-1, 'minimum')):
    t = truth[side][..., None]; score = (reports >= (17 if side == 1 else 22))[..., None]; arms = {'plain mean of the 7 models': np.stack([edge(day(plain[:, :, l]), side, 20) for l in range(3)], 2)}
    for who, hourly in (('v3', v3), ('average', blend)):
        X, base = table(hourly, side); P = np.full(base.shape, np.nan); r = t - base; ok = np.isfinite(r) & (index >= date(2025, 2, 2))
        for a, b in zip(edges, edges[1:]): m = ok & (index < a - 7); s = (index >= a) & (index < b) & np.isfinite(base); P[s] = base[s] + lgb.train(par, lgb.Dataset(X[m], r[m]), 400).predict(X[s])
        arms[f'{who}: extreme of the hours'], arms[f'{who}: with daily trees'] = base, P
    keep = np.isfinite(t) & score & (index >= edges[0]) & (index < edges[-1])
    for p in arms.values(): keep = keep & np.isfinite(p)
    for k, p in arms.items(): e = np.where(keep, p - t, np.nan); loss[name, k] = abs(e); print(f"{name} {k:30} MAE {np.nanmean(abs(e), (0, 1)).round(3)} Brazil {np.nanmean(abs(e[:4]), (0, 1)).round(3)} bias {np.nanmean(e, (0, 1)).round(2)} within 1 C {[round(100 * float(np.nanmean(np.where(np.isfinite(e[..., l]), abs(e[..., l]) <= 1, np.nan)))) for l in range(3)]}")
    print(name, 'scored days', int(keep.sum()), 'per city, day 1', keep[..., 0].sum(1).tolist())
def test(what, a, b, cities=None): r = A.ganho_t(a, b, cid=cities, w=7); print(f"{what:52} {r['ganho']:+.2f}% {r['ic']} p={r['p']:.2g}"); A.registra(f'H-D1_{label}_{what}', **r)
both = lambda k: np.concatenate([loss['maximum', k], loss['minimum', k]], 2); now, then = 'v3: with daily trees', 'average: with daily trees'; test('both, average against v3', both(now), both(then)); test('both, Brazil', both(now), both(then), range(4))
for name in ('maximum', 'minimum'): test(f'{name}, average against v3', loss[name, now], loss[name, then]); test(f'{name}, trees against extreme of the average', loss[name, 'average: extreme of the hours'], loss[name, then])

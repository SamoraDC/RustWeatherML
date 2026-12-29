"""Raw + plain inputs of one lead, with the past read as it is known when the forecast is issued (H-M20). Written from scratch in English; replaces s8/crua.py and history.plain for the final recipe.

inputs(Z, P, y, lat, lon, l, view)
  Z      list with one dictionary per lead (0, 1, 2) of arrays [station, hour, ...] in the format of motor2.cidades
  P      list with the rain of every model per lead [station, hour, 7]
  y      station temperature [station, hour]
  view   'issue': a value k hours before the target hour comes from lead max(0, l - k // 24); station errors come from day-1 forecasts
         'live':  the weather as in 'issue', but station errors come from forecasts of lead l, like the memory (H-M24)
         'same':  every value comes from lead l (the tables studied until Amendment 21), used only to check this code
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..'), os.path.join(HERE, '..', 's8')]
import agn, arnes as A, history as H, motor as M, numpy as np


def inputs(Z, P, y, lat, lon, l, view='issue'):
    n = y.shape[1]; known = 24 * (l + 1); age = (lambda k: l) if view == 'same' else (lambda k: max(0, l - k // 24)); of_errors = 0 if view == 'issue' else l
    def weather(z, p):
        t = z['T']; u, v = z['U'][..., 2], z['V'][..., 2]; f = H.fields(z, p, None)
        return dict(gap=t[..., 2] - M.orvalho(t[..., 2], z['RH'][..., 2]), cloud=z['C'], rad=z['SR'], pres=z['PR'][..., 2], ws=np.hypot(u, v), u=u, v=v, gust=z['G'][..., 2], b=np.nanmean(np.asarray(t, np.float32), -1)), f
    seen = {}
    def at(lead):
        if lead not in seen: seen[lead] = weather(Z[lead], P[lead])
        return seen[lead]
    now = at(l)[0]; base = now['b']; past = lambda k, name: A.atras(at(age(k))[0][name], k); T = np.asarray(Z[l]['T'], np.float32); out, names = [], []
    def add(name, x): out.append(np.broadcast_to(np.asarray(x, np.float32), y.shape)); names.append(name)
    for m in range(7): add('d_' + A.M7[m], T[..., m] - base)
    add('std', np.nanstd(T, -1)); add('range', np.nanmax(T, -1) - np.nanmin(T, -1)); error = y - at(of_errors)[0]['b']; stations = range(len(y))
    for tag, half in (('3', 3.), ('12', 12.), ('40', 40.)): z = [agn.memoria(error[i], known, half) for i in stations]; add('mem_h' + tag, np.stack([q[0] for q in z])); add('mem_all' + tag, np.stack([q[2] for q in z]))
    add('err_size', np.stack([agn.memoria(np.abs(error[i]), known, 20.)[0] for i in stations])); add('err_day', A.media_nan([A.atras(error, known + j) for j in range(24)], 8))
    solar, season = A.sol(n, lat, lon); h, s = solar * 2 * np.pi / 24, season * 2 * np.pi
    for name, x in (('hour_sin', np.sin(h)), ('hour_cos', np.cos(h)), ('hour_sin2', np.sin(2 * h)), ('hour_cos2', np.cos(2 * h)), ('season_sin', np.sin(s)), ('season_cos', np.cos(s)), ('solar_hour', solar)): add(name, x)
    add('base', base); add('db24', base - past(24, 'b')); add('db3', base - past(3, 'b')); add('temp', base); add('dt24', base - past(24, 'b')); kinds = ['gap', 'cloud', 'rad', 'pres', 'ws', 'u', 'v', 'gust']
    for name in kinds: add(name, now[name])
    for name in kinds + ['b']: add('dev_' + name, now[name] - A.media_nan([past(24 * j, name) for j in range(1, 15)], 3))
    add('dp24', now['pres'] - past(24, 'pres')); add('rad_6h', A.media_nan([past(j, 'rad') for j in range(6)])); add('cape', Z[l]['CAPE']); add('gfs_cloud', Z[l]['CG'])
    F = H.F; f = at(l)[1]; day = lambda x: F._window(x, 24, 12); highest = lambda x: F._highest(x, 24)
    parts = [A.atras(F._window(np.where(np.isfinite(r := at(age(24 * d))[1]['rain']), r, 0.0), 24) * 24, 24 * d) if n > 24 * d else None for d in range(3)]; counts = [A.atras(F._window(np.isfinite(at(age(24 * d))[1]['rain']).astype(float), 24) * 24, 24 * d) for d in range(3)]
    size = np.minimum(np.arange(n) + 1, 24)[None]; fix = lambda x, d: np.nan_to_num(x) * np.nan_to_num(A.atras(np.broadcast_to(size, y.shape).astype(float), 24 * d)) / 24  # _window averages over the hours that exist; back to sums at the start of the archive
    total, count = sum(fix(x, d) for d, x in enumerate(parts)), sum(fix(x, d) for d, x in enumerate(counts))
    for name, x in zip(H.PLAIN, (day(f['T']), highest(f['T']), -highest(-f['T']), day(f['S']), day(f['cloud']), day(f['U']), day(f['RH']), day(f['rain']) * 24, np.where(count >= 36, total / np.maximum(count, 1), np.nan) * 72)): add(name, x)
    return np.stack(out, -1), names, base


if __name__ == '__main__':
    import warnings, motor2 as M2; warnings.simplefilter('ignore'); view = (sys.argv[1:] or ['issue'])[0]; C = dict(np.load('s5/cid_cru_temp_plain.npz')); L = [M2.cidades(l) for l in range(3)]; Z = [q[0] for q in L]; y = np.asarray(M2.alvo('temp', L[0][1]), np.float32); rain = np.load(f'{A.R}/explora_ms/P.npy', mmap_mode='r'); P = [np.asarray(rain[:, :, l]) for l in range(3)]; X = np.full_like(C['X'], np.nan)
    for l in range(3):
        got, names, base = inputs(Z, P, y, A.LAT, A.LON, l, 'same'); assert names == list(C['nomes']); old = C['X'][:, :, l]; gap = np.where(np.isnan(got) & np.isnan(old), 0, np.abs(got - old)); wrong = [(names[k], float(np.nanmax(gap[..., k])), int((np.isnan(got[..., k]) != np.isnan(old[..., k])).sum())) for k in range(len(names)) if not (np.nanmax(gap[..., k]) < 2e-3 and (np.isnan(got[..., k]) == np.isnan(old[..., k])).all())]; print(f'lead {l}: old rule against the studied table, columns that differ:', wrong)
        X[:, :, l], _, _ = inputs(Z, P, y, A.LAT, A.LON, l, view); change = np.nanmean(np.abs(X[:, 720:, l] - old[:, 720:]), (0, 1)) / np.nanstd(old[:, 720:], (0, 1)); print(f'lead {l}: mean change with the new rule, in standard deviations:', {names[k]: round(float(change[k]), 2) for k in np.argsort(-change)[:14]})
    np.savez(f's5/cid_cru_temp_{view}.npz', **(C | dict(X=X)))

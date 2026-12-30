"""Stress of the production candidate at the 14 cities, days 1-3, against the v3-like trees and the half-half blend (models frozen at the end of January 2025).
Finite stresses hit every city four times (starts 35-60 days into year 2 and every 82 days after that, own date per city), 56 days are followed; `:0` lasts from the first start to the end of the year.
usage: p15_stress_cities.py scenario [...]"""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cities import *
rng = np.random.default_rng(23); START = DAY2 + 35 + 82 * np.arange(4)[None] + rng.integers(0, 26, (14, 4)); SIGN = rng.choice([-1., 1.], (14, 4)); FOLLOW = 56
BLOCK = [(0, 2), (2, 7), (7, 14), (14, 30), (30, 56)]; LONG = [(0, 7), (7, 30), (30, 90), (90, 300)]
ICON = ('I_dew', 'I_cloud', 'I_ws', 'I_wd', 'I_gust', 'I_pres', 'I_rad')


def apply(name, D0, S):
    D = dict(D0); part = name.split(':'); kind = part[0]; n = int(part[-1]) if part[-1].isdigit() else 0; touched = set()
    def own(k):
        if k not in touched: D[k] = D[k].copy(); touched.add(k)
        return D[k]
    for c in range(14):
        for j in range(4 if n else 1):
            a = START[c, j] * 24; b = min(a + n * 24, HOURS) if n else HOURS; g = SIGN[c, j]; s = slice(a, b)
            if kind == 'miss':
                for q in part[1].split('-'):
                    own('T')[c, s, :, MODEL[q]] = np.nan; own('P')[c, s, :, MODEL[q]] = np.nan
                    for k in ICON if q == 'icon' else ('G_cape', 'G_cloud') if q == 'gfs' else (): own(k)[c, s] = np.nan
            elif kind == 'phys':
                for k in ICON + ('G_cape', 'G_cloud'): own(k)[c, s] = np.nan
            elif kind == 'step': own('T')[c, s, :, MODEL[part[1]]] += g * float(part[2])  # step:model:size:days
            elif kind == 'stale':  # the model stops updating: every lead is served by the run one day older (temperature; other fields of day 3 stay)
                q = MODEL[part[1]]; T = own('T'); T[c, s, 2, q] = S.TL[c, s, 0, q]; T[c, s, 1, q] = D0['T'][c, s, 2, q]; T[c, s, 0, q] = D0['T'][c, s, 1, q]
                if part[1] == 'icon':
                    for k in ICON: own(k)[c, s, :2] = D0[k][c, s, 1:3]
            elif kind == 'out': own('y')[c, s] = np.nan
            elif kind == 'stuck': v = D0['y'][c, :a]; v = v[np.isfinite(v)][-1]; o = own('y'); o[c, s] = np.where(np.isfinite(o[c, s]), v, np.nan)
            elif kind == 'bias': own('y')[c, s] += g * float(part[1])  # bias:size:days
            elif kind != 'kmh': raise ValueError(name)
    if kind == 'kmh': D['I_ws'], D['I_gust'] = D['I_ws'] * 3.6, D['I_gust'] * 3.6
    return D, n


def report(name, n, truth, clean, stress, extra=()):
    day = np.repeat(np.arange(DAY2, DAYS), 24)[None]; since = np.full((14, truth.shape[1]), -1)
    for c in range(14):
        for j in range(4 if n else 1): d = day[0] - START[c, j]; q = (d >= 0) & (d < (FOLLOW if n else 1000)); since[c, q] = d[q]
    if name == 'kmh': since[:] = 100
    bins = BLOCK if n else LONG; arms = ['base', 'v3', 'new', 'blend', *extra]; ok = np.isfinite(truth)[..., None]; L = lambda q, a: np.where(ok, np.abs(truth[..., None] - q[a.split('_')[0] if a not in q else a]), 0).sum(-1); E0 = {a: L(clean, a) for a in arms}; E1 = {a: L(stress, a) for a in arms}; R = np.random.default_rng(1).integers(0, 14, (2000, 14))
    print(f'\n{name}\n  days since the start ' + ''.join(f'{f"{a}-{b}":>9}' for a, b in bins) + '      all'); out = {}
    for a in arms:
        by = [(np.where(m, E0[a], 0).sum(1), np.where(m, E1[a], 0).sum(1)) for m in [(since >= lo) & (since < hi) for lo, hi in bins] + [since >= 0]]; v = [100 * (y.sum() / x.sum() - 1) if x.sum() else np.nan for x, y in by]; x, y = by[-1]; q = np.percentile(100 * (y[R].sum(1) / x[R].sum(1) - 1), [2.5, 97.5]); print(f'  {a:8} excess %    ' + ''.join(f'{t:+9.2f}' for t in v) + f'   [{q[0]:+.2f}; {q[1]:+.2f}]'); out[a] = v
    for lab, E in (('clean', E0), ('stress', E1)):
        v = []
        for lo, hi in bins + [(0, 10 ** 6)]: m = (since >= lo) & (since < hi); x, y = (np.where(m, E[a], 0).sum() for a in ('v3', 'blend')); v.append(100 * (1 - y / x) if x else np.nan)
        print(f'  blend below v3, {lab:6}' + ''.join(f'{t:+9.2f}' for t in v)); out['gain_' + lab] = v
    log('city_stress', scenario=name, bins=bins, **out)


if __name__ == '__main__':
    t0 = time.time(); D = load(); S = Models(); S.TL = np.load(f'{A.R}/explora_ms/TL.npy', mmap_mode='r'); z = np.load(f'{CACHE}/city_clean.npz'); truth = z['y']; clean = {k: z[k] for k in ('base', 'v3', 'new', 'blend', 'sd')}
    for name in sys.argv[1:]:
        t = time.time(); c0 = time.process_time(); D1, n = apply(name, D, S); first = DAY2 if name == 'kmh' else int(START.min())
        if name == 'kmh': S.clean = {}; first = None
        elif not S.clean:
            for l in range(3): S.clean[l] = S.inputs(D, l)
        R = S.run(D1, first=first); extra = []
        if name.split(':')[0] in ('stuck', 'bias'): q = S.run(D1, first=first, clip=3.); R['new_c3'], R['blend_c3'] = q['new'], (q['new'] + R['v3']) / 2; extra = ['new_c3', 'blend_c3']
        if name == 'kmh': S.clean = {}
        report(name, n, truth, clean, R, extra); print(f'  {time.time() - t:.0f}s cpu {time.process_time() - c0:.0f}s', flush=True)

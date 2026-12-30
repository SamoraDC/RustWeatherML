"""Four more attempts to make the gains disappear. (1) 'Regions never seen': gain by distance to the nearest training station. (2) A trivial station memory (shrunk running mean of the arm's own past errors, station x 3-h slot, days <= D-2) added to the comparators: how much of C1 and C2 does it recover? Half-life and shrinkage are the best in hindsight, so this is an upper bound for the trivial method. (3) Why registered control (c) failed: a forecast that uses only COMPLETE PAST MONTHS cannot see the shuffle at all. (4) The version with the nine plain columns (the recipe that goes to confirmation)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, numpy as np
m = C.meta(); ok, cell, lat, lon, net, reg = (m[k] for k in ('ok', 'cell', 'lat', 'lon', 'net', 'region')); L = C.load; S = C.show; out = {}; T = np.load(C.CACHE + '/trunk_filter.npz'); fold = T['fold']; mean = lambda *n: np.mean([L(x) for x in n], 0)
z = np.load(C.path('s11', 'pool_cru_temp_plain_s1.npz')); plain = L('rawmean') - z['P'][..., 0] * float(z['ey']); tr3, ma3 = mean('treel1_s1', 'treel1_s2', 'treel1_s3'), mean('ma_s1', 'ma_s2', 'ma_s3')
P = {'C1 trees x3 -> MA x3': (tr3, ma3), 'RAW 600 (trees s1)': (L('treel1_s1'), L('raw_s1')), 'RAW 1800 (trees s1)': (L('treel1_s1'), L('raw_long_s1')), 'RAW + plain 600 (trees s1)': (L('treel1_s1'), plain), 'C2 no memory -> memory': (L('nomem_s1'), L('ma_s1')), 'C3 two-stage -> one': (L('abl_duas'), L('ma_s1'))}
def rec(n, r): out[n] = {k: r[k] for k in ('gain', 'lo', 'hi', 'p', 'units')}; return r
print('(4) all stations:'); [print(f'   {n:30} {S(rec("all " + n, C.paired_pool(a, b, ok, cell)))}') for n, (a, b) in P.items()]
print('   RAW + plain by region:', '  '.join(f"{g} ({int((reg == g).sum())}) {S(rec(f'plain {g}', C.paired_pool(L('treel1_s1'), plain, ok & (reg == g)[:, None, None], cell)))}" for g in np.unique(reg)))
km = C.km(lat[:, None], lon[:, None], lat[None], lon[None]); full = km.copy()
near = np.zeros(541)
for k in range(5): out_ = fold == k; buffer = (full[:, out_] < 150).any(1); train = ~out_ & ~buffer; near[out_] = full[np.ix_(out_, train)].min(1)  # the study drops training stations within 150 km of any held-out one
print(f'\n(1) distance to the nearest training station: median {np.median(near):.0f} km, 10-90 % {np.quantile(near, .1):.0f}-{np.quantile(near, .9):.0f} km, below 100 km {100 * (near < 100).mean():.0f} %')
for a, b in ((150, 300), (300, 600), (600, 1000), (1000, 1e9)): k = (near >= a) & (near < b); print(f'   {a:>4}-{b if b < 1e9 else "":>4} km, {k.sum():3} stations  ' + '  '.join(f'{n.split(" (")[0].split(" trees")[0].split(" no ")[0].split(" two")[0]} {S(rec(f"near {a} {n}", C.paired_pool(x, y, ok & k[:, None, None], cell)))}' for n, (x, y) in P.items()))
def running(e, half, n0, delay=2):
    g = .5 ** (1 / half); s = np.zeros((541, 8)); n = np.zeros((541, 8)); o = np.array(e, np.float64); f = np.where(ok, e, 0.)
    for d in range(365):
        if d >= delay: s = g * s + f[:, d - delay]; n = g * n + ok[:, d - delay]
        o[:, d] -= s / (n + n0)
    return o
late = ok.copy(); late[:, :90] = False; print('\n(2) trivial memory on top, scored from 2 May 2025 (90 days of warm-up); setting = best of 12 in hindsight')
for t, base, target in (('trees x3', tr3, ('MA x3', ma3)), ('trees s1', L('treel1_s1'), ('RAW 1800', L('raw_long_s1'))), ('trees s1', L('treel1_s1'), ('RAW 600', L('raw_s1'))), ('no memory', L('nomem_s1'), ('MA s1', L('ma_s1'))), ('two-stage', L('abl_duas'), ('MA s1', L('ma_s1'))), ('MA x3', ma3, ('MA x3', ma3)), ('RAW 1800', L('raw_long_s1'), ('RAW 1800', L('raw_long_s1')))):
    c = [((h, n), running(base, h, n)) for h in (10, 20, 40, 80) for n in (5, 15, 40)]; k, e = min(c, key=lambda q: np.abs(q[1][late]).mean()); a = rec(f'trivial {t}', C.paired_pool(base, e, late, cell)); line = f'   {t} -> {t} + trivial memory {k}: {S(a)}'
    if t.split()[0] != target[0].split()[0]: b, d = rec(f'{t} late -> {target[0]}', C.paired_pool(base, target[1], late, cell)), rec(f'{t}+trivial -> {target[0]}', C.paired_pool(e, target[1], late, cell)); line += f' | {target[0]} against {t}: {S(b)}; against {t} + trivial memory: {S(d)}'
    print(line, flush=True)
print('\n(3) registered control (c), target shuffled between days of the same station and month'); q = np.load(C.path('s8', 'controles_temp_s1.npz')); Ye, Me = q['Ye'], q['Me'] > 0; Y, M = T['Y'].astype(float), T['M'] > 0; import datetime as dt; mon = np.arange(731) // 30  # the shuffle works inside blocks of 30 days counted from day 0
nm = mon.max() + 1
sy = np.stack([np.where(M[:, mon == k], Y[:, mon == k], 0).sum(1) for k in range(nm)], 1); ny = np.stack([M[:, mon == k].sum(1) for k in range(nm)], 1).astype(float); m2 = mon[366:]; se = np.stack([np.where(Me[:, m2 == k], Ye[:, m2 == k], 0).sum(1) for k in range(13, nm)], 1); print(f'   the shuffle keeps every 30-day sum: largest difference {np.abs(se - sy[:, 13:]).max():.1e} (sums up to {np.abs(se).max():.0f})')
best = None; first_full = int(np.ceil(366 / 30))
for half in (1., 2., 4., 8., 100.):
    for n0 in (10, 30, 90):
        p = np.zeros(Ye.shape)
        for k in range(12, nm): w = .5 ** ((k - 1 - np.arange(k)) / half); d = m2 == k; first = np.flatnonzero(d)[0]; p[:, d] = ((w[None, :, None] * sy[:, :k]).sum(1) / ((w[None, :, None] * ny[:, :k]).sum(1) + n0))[:, None]; p[:, first] = ((w[None, :-1, None] * sy[:, :k - 1]).sum(1) / ((w[None, :-1, None] * ny[:, :k - 1]).sum(1) + n0))  # day 1 of a month: the month before is not complete at D-2
        r = C.paired_pool(Ye, Ye - p, Me, cell); r2 = C.paired_pool(Y[:, 366:], Y[:, 366:] - p, Me, cell)
        if best is None or r['gain'] > best[0]['gain']: best = (r, r2, half, n0)
r, r2, half, n0 = best; rec('c complete past months', r); rec('c complete past months, real target', r2); print(f'   forecast from complete past 30-day blocks only (half-life {half} blocks, shrinkage {n0} days): shuffled target {S(r)}, real target {S(r2)}; the network on the shuffled target {S(C.paired_pool(Ye, Ye - q["embaralha"], Me, cell))}')
C.record('simple_memory', out)
